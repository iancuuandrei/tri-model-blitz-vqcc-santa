# SPDX-License-Identifier: Apache-2.0
"""Wave-2 / Wave-3 zero-extra-qubit (Q <= 889) algebraic complexity kernels for DQI.

Original DQI decoder by Syed Asad Ali; QV2 m4 compiler by Matt Liston and contributors;
Astra #10 312.345B stack base. New kernels and polarized GF(16) synthesis by Arena Neon:
  1. xform3_polarized        : Polarized GF(16) R=5 (mc_qu=4, mc_qg=4, 16-AND u-setup over
                               all 16 points of GF(16) c GF(2^12)), 95*m + 240 vs 126*m T
                               for 3 simultaneous fwalk xform calls (-1,056 T, 0 ancillas).
  2. outer2x2_gf12_154       : Wave-2 11-T GF(4) 2x2 outer-product leaf lifted over 14 GF(4)
                               places in centre_fused (-224 T, 0 ancillas).
  3. hoist_block4_opt        : Live-T retention across Step 4 (-84 T) + degree-2 HMR linear
                               elimination of m'_inf = (1/6)(m'_2 + 2 m'_1 + 3 m'_0) (-84 T)
                               in confluent_ext.hoist_block4 (-168 T, peak 888 Q).
  4. pair24_conj_and_chart154: Wave-2 154-T (X*Y, conj(X)*Y) GF(2^24) kernel at a=16 forward,
                               commuting aligned.update(16, False) past cswap(f, W1, carry)
                               into divide_two._adjoint_consume (-44 T, peak 889 Q).
  5. endnode_fused_sg_ui     : Fuse sg and Ui=sg reciprocal in SeqEnd.reverse (-35 T) +
                               inverse19.fresh19 in norm_division.dependent (-1 T) (-36 T).
Total unconditional saving at Q = 889: -1,528 T before local_lower post-passes.
"""
from functools import cache
from collections import Counter
import inspect
import textwrap
import kickmix as km

F12 = km.GF2Field(12)
counts = Counter()


# ==============================================================================
# HELPER: GF(2) LINEAR ALGEBRA & ZERO-ANCILLA CNOT-FANOUT EMITTERS
# ==============================================================================

def _bits(m):
    while m:
        lsb = m & -m
        yield lsb.bit_length() - 1
        m ^= lsb


def _mul16(a, b):
    """GF(16) multiplication modulo x^4 + x + 1 (0x13)."""
    r = 0
    for i in range(4):
        if (b >> i) & 1:
            r ^= a << i
    for i in range(6, 3, -1):
        if (r >> i) & 1:
            r ^= 0x13 << (i - 4)
    return r


def _pow16(a, e):
    r = 1
    for _ in range(e):
        r = _mul16(r, a)
    return r


def _mul4(a, b):
    r = 0
    for i in range(2):
        if (b >> i) & 1:
            r ^= a << i
    return r ^ 7 if r & 4 else r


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
    """Put two linearly independent forms u_mask, v_mask on distinct wires of reg."""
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
    """Emit target_regs[k] ^= ((u_mask.src) & (v_mask.src)) * out_masks[k] in 1 CCX, 0 ancillas."""
    # Collect all (reg, bit_idx) targets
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
    """Emit out_reg ^= sum (u.left & v.right) * w with 0 ancillas (left, right, out disjoint)."""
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
# STRIKE 1: POLARIZED GF(16) R=5 XFORM3 (-1,056 T, 0 ANCILLAS, Q <= 865)
# ==============================================================================

# Verified 5-AND polarized GF(16) multiplication witness (x^4 + x + 1 = 0x13):
# Each tuple (a, b, c, d, w) represents ((a.u ^ b.g) & (c.u ^ d.g)) * w,
# with exact mc(Qu) = 4, mc(Qg) = 4, and exact 16-AND rank-1 basis for Qu(a + p*b) over all p in GF(16).
CROSS_GF16_5 = (
    (15, 11, 11, 15, 13),
    (3, 3, 9, 10, 3),
    (1, 13, 12, 12, 11),
    (5, 5, 2, 7, 2),
    (8, 6, 14, 14, 7),
)


@cache
def gf16_subfield_embedding():
    """Find GF(16) c GF(2^12) with generator g satisfying g^4 + g + 1 = 0."""
    g = next(
        x for x in range(2, 4096)
        if (F12.mul(F12.mul(x, x), F12.mul(x, x)) ^ x ^ 1) == 0
    )
    gp = [1, g, F12.mul(g, g), F12.mul(F12.mul(g, g), g)]
    phi = []
    for p in range(16):
        val = 0
        for b in range(4):
            if (p >> b) & 1:
                val ^= gp[b]
        phi.append(val)
    phi = tuple(phi)
    # Verify ring homomorphism GF(16) -> GF(2^12)
    for a in range(16):
        for b in range(16):
            assert F12.mul(phi[a], phi[b]) == phi[_mul16(a, b)]
    # Evaluation points: indices 0..14 are GF(16)* (p=1..15), index 15 is 0 (p=0), 16+ are extra distinct points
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
    """Derive and exhaustively self-verify exact GF(16) polarized leaf tables:
      - CROSS_GF16_5 (5 cross ANDs)
      - 4 rank-1 Qg cancel ANDs + linear lg (verified 16/16)
      - 16 rank-1 Qu(a + p*b) cancel ANDs + per-p weights + linear lu[p] (verified 4096/4096)
    """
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

    # 1) Exact 4-AND rank-1 decomposition of Qg(g)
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
    qg_chosen = []
    b2 = []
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
    assert len(qg_chosen) == 4
    # Solve 6-row system for weights gw[0..3] (4-bit outputs)
    row_m = [sum((((qg_chosen[s][2] >> p) & 1) << s) for s in range(4)) for p in range(6)]
    rhs_v = [sum((((qg_vecs[k] >> p) & 1) << k) for k in range(4)) for p in range(6)]
    gw = _solve_gf2_system(row_m, rhs_v, 4)
    # Adjust lg for diagonal (u_i & v_i) linear contributions of (u.g)(v.g)!
    lg_adj = list(lg)
    for (u, v, _), w in zip(qg_chosen, gw):
        for i in range(4):
            if ((u >> i) & 1) and ((v >> i) & 1):
                lg_adj[i] ^= w
    qg_terms = tuple((u, v, w) for (u, v, _), w in zip(qg_chosen, gw))
    for g in range(16):
        got = 0
        for u, v, w in qg_terms:
            if ((u & g).bit_count() & 1) and ((v & g).bit_count() & 1):
                got ^= w
        for i in range(4):
            if (g >> i) & 1:
                got ^= lg_adj[i]
        assert got == Qg[g]

    # 2) Exact 16-AND rank-1 decomposition of Qu(a + p*b) over ALL 16 points p in GF(16)
    pairs8 = [(i, j) for i in range(8) for j in range(i + 1, 8)]
    q8_by_p = []
    lu_raw = []
    for p in range(16):
        fn = lambda x, p=p: Qu[(x & 15) ^ _mul16(p, x >> 4)]
        f0 = fn(0)
        assert f0 == 0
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
    qu_chosen = []
    b2 = []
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
    assert len(qu_chosen) == 16
    row_m8 = [sum((((qu_chosen[s][2] >> idx) & 1) << s) for s in range(16)) for idx in range(28)]
    qu_weights_by_p = []
    lu_adj_by_p = []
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
        # Exhaustively verify all 256 (a, b) pairs for this p!
        for x in range(256):
            got = 0
            for (u, v, _), w in zip(qu_chosen, uw):
                if ((u & x).bit_count() & 1) and ((v & x).bit_count() & 1):
                    got ^= w
            for i in range(8):
                if (x >> i) & 1:
                    got ^= la[i]
            assert got == Qu[(x & 15) ^ _mul16(p, x >> 4)]
    qu_pairs = tuple((u, v) for u, v, _ in qu_chosen)
    return CROSS_GF16_5, qg_terms, tuple(lg_adj), qu_pairs, tuple(qu_weights_by_p), tuple(lu_adj_by_p)


@cache
def gf16_polarized_lift_data():
    """Lift the 5-AND polarized GF(16) multiplier across 5 P^1(GF(16)) places of GF(2^12)."""
    g, phi, pts, p_labels = gf16_subfield_embedding()
    cross5, qg4, lg4, qu16_pairs, qu_w_p, lu_p = _gf16_leaf_tables()

    # Build basis [1, g, g^2, g^3, t, gt, ..., g^3 t^2] for GF(2^12) / GF(16)
    for cand in range(2, 4096):
        bcols = []
        tp = 1
        for k in range(3):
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

    # 5 places of P^1(GF(16)): r = 0, 1, 2, 3, None (infinity -> c2)
    places5 = (0, 1, 2, 3, None)
    ev_forms = []
    for r in places5:
        fs = [0, 0, 0, 0]
        for bit in range(12):
            c0, c1, c2 = to_gf16_poly(1 << bit)
            if r is None:
                val = c2
            else:
                val = c0 ^ _mul16(c1, r) ^ _mul16(c2, _mul16(r, r))
            for k in range(4):
                if (val >> k) & 1:
                    fs[k] |= 1 << bit
        ev_forms.append(tuple(fs))

    # Verify GF(16)-linearity of every place!
    for pidx, fs in enumerate(ev_forms):
        for p in range(16):
            for bit in range(12):
                x = 1 << bit
                px = F12.mul(phi[p], x)
                ev_x = sum((((fs[k] & x).bit_count() & 1) << k) for k in range(4))
                ev_px = sum((((fs[k] & px).bit_count() & 1) << k) for k in range(4))
                assert ev_px == _mul16(p, ev_x)

    # Solve 144 x 20 reconstruction matrix W[0..19]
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

    # 1) 25 lifted cross terms on 24-bit [u(12), g(12)] -> 12-bit dst
    cross_terms = []
    for pidx, fs in enumerate(ev_forms):
        for av, bv, cv, dv, wv in cross5:
            U = _lift_form(av, fs) | (_lift_form(bv, fs) << 12)
            V = _lift_form(cv, fs) | (_lift_form(dv, fs) << 12)
            O = _lift_out(wv, pidx)
            assert U and V and U != V
            if O:
                cross_terms.append((U, V, O))
    assert len(cross_terms) <= 25

    # 2) 20 lifted g-cancel terms on 12-bit g -> 12-bit dst, plus 12 linear columns g -> dst
    g_cancel = []
    g_lin_cols = [0] * 12
    for pidx, fs in enumerate(ev_forms):
        for u4, v4, w4 in qg4:
            U = _lift_form(u4, fs)
            V = _lift_form(v4, fs)
            O = _lift_out(w4, pidx)
            assert U and V and U != V
            if O:
                g_cancel.append((U, V, O))
        for k in range(4):
            O = _lift_out(lg4[k], pidx)
            if O:
                for b in _bits(fs[k]):
                    g_lin_cols[b] ^= O
    assert len(g_cancel) <= 20

    # 3) 80 lifted u-cancel terms on 24-bit [u0(12), u1(12)] -> 16 outputs (one per p in GF(16)),
    #    plus per-p 24 linear columns u01(24) -> dst(12)
    u_cancel = []
    u_lin_cols_by_p = [[0] * 24 for _ in range(16)]
    for pidx, fs in enumerate(ev_forms):
        fs8 = (*fs, *(f << 12 for f in fs))
        for s_idx, (u8, v8) in enumerate(qu16_pairs):
            U = 0
            V = 0
            for k in range(8):
                if (u8 >> k) & 1:
                    U ^= fs8[k]
                if (v8 >> k) & 1:
                    V ^= fs8[k]
            outs_p = tuple(_lift_out(qu_w_p[p][s_idx], pidx) for p in range(16))
            assert U and V and U != V
            if any(outs_p):
                u_cancel.append((U, V, outs_p))
        for p in range(16):
            for k in range(8):
                O = _lift_out(lu_p[p][k], pidx)
                if O:
                    for b in _bits(fs8[k]):
                        u_lin_cols_by_p[p][b] ^= O
    assert len(u_cancel) <= 80

    # Exhaustive sanity check of the FULL lifted GF(2^12) formula on 64 random triples across all 16 p!
    import random
    rng = random.Random(20261225)
    for _ in range(64):
        u0 = rng.randrange(4096)
        u1 = rng.randrange(4096)
        gv = rng.randrange(4096)
        u01 = u0 | (u1 << 12)
        g_part = 0
        for b in _bits(gv):
            g_part ^= g_lin_cols[b]
        for U, V, O in g_cancel:
            if ((U & gv).bit_count() & 1) and ((V & gv).bit_count() & 1):
                g_part ^= O
        for p in range(16):
            uv = u0 ^ F12.mul(phi[p], u1)
            ug = uv | (gv << 12)
            got = g_part
            for U, V, O in cross_terms:
                if ((U & ug).bit_count() & 1) and ((V & ug).bit_count() & 1):
                    got ^= O
            for b in _bits(u01):
                got ^= u_lin_cols_by_p[p][b]
            for U, V, outs_p in u_cancel:
                if ((U & u01).bit_count() & 1) and ((V & u01).bit_count() & 1):
                    got ^= outs_p[p]
            assert got == F12.mul(uv, gv)

    return dict(
        cross_terms=tuple(cross_terms),
        g_cancel=tuple(g_cancel),
        g_lin_cols=tuple(g_lin_cols),
        u_cancel=tuple(u_cancel),
        u_lin_cols_by_p=tuple(tuple(c) for c in u_lin_cols_by_p),
        pts=pts,
        p_labels=p_labels,
    )


def xform3_polarized(b, dests, units, other, delta, reverse, f_scope):
    """Simultaneously apply xform(b, dests[k], units[k], other, delta, reverse) for k=0,1,2
    using polarized GF(16) R=5 multiplication at m <= 16 GF(16) points!
    Cost: 95*m + 240 CCX vs 126*m CCX (0 ancilla qubits, peak Q unchanged!).
    """
    from quantum_reciprocal import xor_linear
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

    # Step 1: Pure u-only linear + 80 cancel CCX per unit (240 CCX total, fanned across all m targets!)
    for k in range(3):
        u01 = km.array([*units[k][0], *units[k][1]])
        dest = dests[k]
        for i in range(m):
            xor_linear(b, u01, dest[i], ld['u_lin_cols_by_p'][plabs[i]])
        for U, V, outs_p in ld['u_cancel']:
            out_masks = [outs_p[plabs[i]] for i in range(m)]
            _emit_same_reg_fanout(b, u01, U, V, dest, out_masks)

    # Step 2: Point loop i = 0..m-1 (20 g-cancel + 75 cross = 95 CCX per point!)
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
        # Pure g-only linear + 20 cancel CCX shared across all 3 targets!
        for tgt in t_i:
            xor_linear(b, x, tgt, ld['g_lin_cols'])
        for U, V, O in ld['g_cancel']:
            _emit_same_reg_fanout(b, x, U, V, t_i, (O, O, O))

        # Cross terms: 25 CCX per polynomial (75 CCX total)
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
    counts[f'xform3_m{m}'] += 1
    counts['xform3_saved'] += 31 * m - 240


# ==============================================================================
# STRIKE 2: WAVE-2 154-T OUTER 2x2 IN CENTRE_FUSED (-224 T, 0 ANCILLAS)
# ==============================================================================

OUTER2X2_GF4_11 = (
    (0xC, 0x4, 0x71), (0x7, 0x1, 0x38), (0x4, 0x8, 0x88), (0xA, 0xE, 0x16),
    (0x8, 0xC, 0xD6), (0x5, 0x9, 0x08), (0x9, 0x2, 0x06), (0xF, 0x7, 0x31),
    (0xE, 0x3, 0x11), (0x2, 0xD, 0x1A), (0x3, 0x6, 0x35),
)


@cache
def outer2x2_gf12_terms():
    for a in range(4):
        for b in range(4):
            for x in range(4):
                for y in range(4):
                    ab = a | (b << 2)
                    xy = x | (y << 2)
                    got = 0
                    for lu, rv, wt in OUTER2X2_GF4_11:
                        if ((lu & ab).bit_count() & 1) and ((rv & xy).bit_count() & 1):
                            got ^= wt
                    exp = _mul4(a, x) | (_mul4(a, y) << 2) | (_mul4(b, x) << 4) | (_mul4(b, y) << 6)
                    assert got == exp
    # Self-contained 14-place GF(4) lift of GF(2^12): 5 P^1(GF(4)) + 3 irreducible quadratics x 3 Karatsuba
    def _pow4(a, e):
        r = 1
        for _ in range(e):
            r = _mul4(r, a)
        return r
    w4 = next(x for x in range(2, 4096) if (F12.mul(x, x) ^ x ^ 1) == 0)
    for cand in range(2, 4096):
        bcols = []
        tp = 1
        for _ in range(6):
            bcols.extend([tp, F12.mul(w4, tp)])
            tp = F12.mul(tp, cand)
        try:
            to_poly = _invert_gf2_cols(bcols, 12)
            break
        except ValueError:
            continue

    def to_gf4_poly(x):
        coord = sum((((to_poly[k] & x).bit_count() & 1) << k) for k in range(12))
        return [(coord >> (2 * j)) & 3 for j in range(6)]

    def mod_quad(p, q0, q1):
        r = list(p)
        for deg_i in range(len(r) - 1, 1, -1):
            c = r[deg_i]
            if c:
                r[deg_i - 1] ^= _mul4(c, q1)
                r[deg_i - 2] ^= _mul4(c, q0)
                r[deg_i] = 0
        return r[0], r[1]

    quads3 = [
        (q0, q1) for q1 in range(4) for q0 in range(1, 4)
        if not any((_mul4(r, r) ^ _mul4(q1, r) ^ q0) == 0 for r in range(4))
    ][:3]
    ev_forms = []
    for p in (0, 1, 2, 3, None):
        f0 = f1 = 0
        for bit in range(12):
            c = to_gf4_poly(1 << bit)
            if p is None:
                val = c[5]
            else:
                val = 0
                for j in range(6):
                    val ^= _mul4(c[j], _pow4(p, j))
            if val & 1:
                f0 |= 1 << bit
            if val >> 1:
                f1 |= 1 << bit
        ev_forms.append((f0, f1))
    for q0, q1 in quads3:
        for mode in (0, 1, 2):
            f0 = f1 = 0
            for bit in range(12):
                r0, r1 = mod_quad(to_gf4_poly(1 << bit), q0, q1)
                val = r0 if mode == 0 else (r1 if mode == 1 else r0 ^ r1)
                if val & 1:
                    f0 |= 1 << bit
                if val >> 1:
                    f1 |= 1 << bit
            ev_forms.append((f0, f1))
    rows, rhs = [], []
    for i in range(12):
        for j in range(12):
            rv = 0
            for pidx, (f0, f1) in enumerate(ev_forms):
                ap = ((f0 >> i) & 1) | (((f1 >> i) & 1) << 1)
                bp = ((f0 >> j) & 1) | (((f1 >> j) & 1) << 1)
                ab = _mul4(ap, bp)
                if ab & 1:
                    rv |= 1 << (2 * pidx)
                if ab >> 1:
                    rv |= 1 << (2 * pidx + 1)
            rows.append(rv)
            rhs.append(F12.mul(1 << i, 1 << j))
    W = _solve_gf2_system(rows, rhs, 28)
    terms = []
    for pidx, (f0, f1) in enumerate(ev_forms):
        w0, w1 = W[2 * pidx], W[2 * pidx + 1]
        in_rows = (f0, f1, f0 << 12, f1 << 12)
        out_imgs = (w0, w1, w0 << 12, w1 << 12, w0 << 24, w1 << 24, w0 << 36, w1 << 36)
        for lu, rv, wt in OUTER2X2_GF4_11:
            U = V = O = 0
            for k in range(4):
                if (lu >> k) & 1:
                    U ^= in_rows[k]
                if (rv >> k) & 1:
                    V ^= in_rows[k]
            for k in range(8):
                if (wt >> k) & 1:
                    O ^= out_imgs[k]
            if U and V and O:
                terms.append((U, V, O))
    assert len(terms) == 154
    return tuple(terms)


def outer2x2_gf12_154(builder, a, b, x, y, t_ax, t_ay, t_bx, t_by):
    """Dirty-target zero-ancilla 2x2 GF(2^12) outer product in 154 CCX (-14 T vs 168 CCX)."""
    left = km.array([*a, *b])
    right = km.array([*x, *y])
    out = km.array([*t_ax, *t_ay, *t_bx, *t_by])
    _emit_bipartite_ccx(builder, left, right, out, outer2x2_gf12_terms())


# ==============================================================================
# STRIKE 4: WAVE-2 154-T (X*Y, conj(X)*Y) GF(2^24) KERNEL AT a=16 (-44 T)
# ==============================================================================

# Verified 154-term GF(2^24) (delta=2048) witness for (X*Y, X*conj(Y)) -> swap (u,v) gives (X*Y, conj(X)*Y).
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
    """Build and exhaustively self-verify (576/576 basis pairs) the 154-term kernel computing:
      out[0..23]  ^= L_{a_node}(W1 * carry)     [exact aligned_native.update(..., a_node, False)]
      out[24..47] ^= conj(W1) * carry           [exact O._adjoint_consume(W1, carry, 2048)]
    """
    import aligned_native as al
    from aligned_wronskian import F, plus, cj, sc
    # Verify raw (v, u, w) computes (X*Y, conj(X)*Y) on all 576/576 basis pairs!
    def un(v): return v & 4095, v >> 12
    def pk(t): return t[0] | (t[1] << 12)
    swapped = [(v, u, w) for u, v, w in _GF24_CONJ_154_RAW]
    for i in range(24):
        for j in range(24):
            got = 0
            for u, v, w in swapped:
                if ((u >> i) & 1) and ((v >> j) & 1):
                    got ^= w
            p1 = pk(F.kmul(un(1 << i), un(1 << j)))
            p2 = pk(F.kmul(cj(un(1 << i)), un(1 << j)))
            assert got == (p1 | (p2 << 24)), (i, j)
    # Apply linear map res(v) = c['c']*ksqrt(v) + c['d']*conj(ksqrt(v)) to low 24 bits of w!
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
    # Re-verify fused output on all 576/576 basis pairs!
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


def divide_two_fused_chart16(Original, builder, source, t1, t2, delta=2048):
    """Fused aligned.update(16, False) + divide_two(W1, carry, W2):
    t2 ^= L_16(source * t1) AND t1 <- conj(source) * t1 in 154 CCX (vs 99 + 99 = 198 CCX, -44 T!).
    Then continues divide_two identically. Peak Q = entry + 24 = 889!
    """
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
    counts['fused_chart16_conj154'] += 1
    R = Original.DivisionRecord
    return (
        R(id(builder), tuple(source), tuple(t1), o1, a1, m, delta),
        R(id(builder), tuple(source), tuple(t2), o2, a2, None, delta),
    )


# ==============================================================================
# STRIKE 3: HOIST_BLOCK4 LIVE-T + DEG-2 HMR ELIMINATION (-168 T, PEAK 888 Q)
# ==============================================================================

def hoist_block4_opt(self, words, carry, reverse):
    """Exact drop-in replacement for confluent_ext.Ext.hoist_block4:
      - Keeps T = m'_0 live across Step 4 (-42 T/dir = -84 T).
      - Erases V3 via HMR + degree-2 identity m'_inf = (1/6)(m'_2 + 2 m'_1 + 3 m'_0)
        using zero-T phase_product while m'_0, m'_2, m'_1 are already live (-42 T/dir = -84 T).
    Total saving: -168 unconditional T across forward + reverse, peak Q = 888 <= 889!
    """
    from tower_inverse import rows_from_columns, phase_product, kernel
    import confluent_ext as ce
    F = ce.F
    _kappa, _sqrt = ce._kappa, ce._sqrt
    HOIST_NODES = ce.HOIST_NODES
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

    # Degree-2 identity coefficients: for any deg-2 f(z) over GF(2^12),
    # f(2) ^ 2*f(1) ^ 3*f(0) == 6 * f_inf, where 6 = 2^2 ^ 2!
    inv6 = F.invert(6)
    c_m0 = F.mul(3, inv6)
    c_m1 = F.mul(2, inv6)
    c_m2 = inv6
    k12 = kernel(12)

    def pay_m3(coeff):
        self.lin(b, T, scale_rows(coeff))
        phase_product(b, T, p1w, m3, k12)
        self.lin(b, T, scale_rows(F.invert(coeff)))

    # Step 0: workspace (live 864 -> 888)
    b.x(carry[0])
    V = {1: carry[:12], 2: carry[12:]}
    Wk = b.alloc_qubits(24); V3, T = Wk[:12], Wk[12:]
    # Step 1: values at p = 1, 2 (2 x 84 T)
    for p in (1, 2):
        viewB(p, True); viewA(p)
        make_T(p); shareB(p)
        lin_V(p, V[p])
        viewP(p); self.xp(b, T, p0w, V[p]); viewP(p)
        drop_T(p)
        viewA(p); viewB(p, False)
    # Step 2: leading coefficient V3 = Nm_inf (84 T)
    make_Tinf(); lin_Vinf(V3); self.xp(b, T, p1w, V3); drop_Tinf()
    # Step 3: p = 0 IN PLACE in p1w (84 T) — KEEP T = m'_0 AND viewB(0) LIVE ACROSS STEP 4!
    viewB(0, True); make_T(0); shareB(0); inplace0(True)
    # PA contributions of slots 0,1,2. One product here replaces three later.
    c_pa, R_pa_c, R_pa_ci = self._pa_coeff
    _s66, _s67 = self._pa_raw
    self.add_scaled(b, T, _s67, c_pa)
    self.lin(b, _s66, R_pa_c)
    self.xp(b, p1w, _s66, _s67)
    self.lin(b, _s66, R_pa_ci)
    counts['hoist_pa_x0'] += 1
    # Step 4: one K product per hoisted node (15 x 99 T); T and words[1..2] untouched!
    for a in HOIST_NODES:
        Y, e = words[2 * a - 1], words[2 * a]; c = cf[a]
        self.lin(b, carry, mix_rows(c[1], c[2], False))
        for src, cc in ((p1w, c[0]), (V3, c['inf'])):
            self.add_scaled(b, src, carry[:12], cc & 4095); self.add_scaled(b, src, carry[12:], cc >> 12)
        self.A.product(b, carry, Y, e)
        for src, cc in ((p1w, c[0]), (V3, c['inf'])):
            self.add_scaled(b, src, carry[:12], cc & 4095); self.add_scaled(b, src, carry[12:], cc >> 12)
        self.lin(b, carry, mix_rows(c[1], c[2], True))
    # Step 5: undo p = 0 using STILL-LIVE T = m'_0 (ONLY 42 T! Saved -42 T!)
    inplace0(False)
    # Step 6: erase V3 via HMR + deg-2 identity (0 T for m'_inf! Saved another -42 T!)
    # Note: viewB(0) is currently ON, so b1w ALREADY holds sqrt(b1)!
    b.cx(b1w, V3)
    self.sqrt12(p1w); b.cx(p1w, V3); self.sq12(p1w)
    m3 = b.alloc_bits(12); b.hmr(V3, m3)
    pay_m3(c_m0)
    drop_T(0); viewB(0, False)
    # Erase V2 and V1 (2 x 42 T) and pay m'_2, m'_1 parts of m3 at 0 T while T is live!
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


# ==============================================================================
# RUNTIME INSTALLER FOR STRIKES 1, 2, 3, 4 (CALLED FROM stack_config / gap_kernels)
# ==============================================================================

def install_converter_hooks(f):
    """Install Strike 1 (GF(16) ev(n) + xform3_polarized) and Strike 2 (outer2x2_gf12_154 in centre_fused)."""
    M = f['M']
    _, _, pts, _ = gf16_subfield_embedding()

    def _mpow(x, j):
        if j == 0:
            return 1
        return 0 if x == 0 else M.EXP[(M.LOG[x] * j) % 4095]

    @cache
    def ev_gf16(n):
        return tuple(tuple(_mpow(pts[i], j) for j in range(n)) for i in range(n))

    # Replace ev, clear dependent chart/ext_evaluate caches, and patch xform to use pts[i]!
    f['ev'] = ev_gf16
    f['chart'].cache_clear()
    f['ext_evaluate'].cache_clear()

    def xform_gf16(b, dest, unit, other, delta, reverse):
        for i, t in enumerate(dest):
            point = pts[i]
            den = M.mul(point, point) ^ point ^ delta
            f['scaleview'](b, t, den if reverse else M.inv(den))
            co = f['ext_evaluate'](len(other), delta, i)
            j = next(jj for jj, v in enumerate(co) if v)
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
    f['xform3_polarized'] = lambda b, dests, units, other, delta, rev: xform3_polarized(
        b, dests, units, other, delta, rev, f
    )

    from fused_cell import restore_divide_fused0, reverse_pair_fused0
    import converter as conv_mod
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
                xform3_polarized(b, [*low, e], [*h, q], c, d, False, f)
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
                xform3_polarized(b, [*low, e], [*h, q], c, d, True, f)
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

    # Strike 2: Replace centre_fused with Wave-2 154-T outer2x2_gf12_154!
    def centre_outer154(b, B, Y, frames, reverse, prior):
        ds = [row[0] for row in Y]
        depth = 8

        def sigma(j, q, p, s, phase=False):
            if len(frames) - j <= depth:
                (b.cz if phase else b.cx)(p[1], s)
            else:
                f['qi_component'](b, q, p, s, phase)

        def tau_pair(j, q, hs):
            if len(frames) - j <= depth and len(hs) == 2 and len(ds) == 2:
                outer2x2_gf12_154(b, q[0], q[1], ds[0], ds[1], hs[0][0], hs[1][0], hs[0][1], hs[1][1])
                counts['outer2x2_centre'] += 1
            else:
                for p, t in zip(hs, ds):
                    if len(frames) - j <= depth:
                        for k in range(2):
                            f['xor_product'](b, q[k], t, p[k])
                    else:
                        b.cx(t, p[0])

        if reverse:
            sig = [b.alloc_qubits(12) for _ in ds]
            for j, (r, q, hs, d) in enumerate(frames):
                for p, s in zip(hs, sig):
                    sigma(j, q, p, s)
            for j, (r, q, hs, d) in enumerate(frames):
                for p, s, t in zip(hs, sig, ds):
                    f['xor_product'](b, r[1], s, t)
                    sigma(j, q, p, s)
                tau_pair(j, q, hs)
            for s in sig:
                b.free(s)
            f['scalar_div'](b, B[0], ds, True, prior)
            return None
        debt = f['scalar_div'](b, B[0], ds)
        sig = [b.alloc_qubits(12) for _ in ds]
        for j in reversed(range(len(frames))):
            r, q, hs, d = frames[j]
            tau_pair(j, q, hs)
            for p, s, t in zip(hs, sig, ds):
                sigma(j, q, p, s)
                f['xor_product'](b, r[1], s, t)
        masks = [b.alloc_bits(12) for _ in ds]
        for s, m in zip(sig, masks):
            b.hmr(s, m)
            b.free(s)
        for j, (r, q, hs, d) in enumerate(frames):
            for p, m in zip(hs, masks):
                sigma(j, q, p, m, True)
        for m in masks:
            b.free(m)
        return debt

    f['centre_fused'] = centre_outer154
    print("polarized_gf16_kernels: converter hooks installed (Strike 1 xform3_polarized + Strike 2 outer2x2_154)", flush=True)


def patch_prefix_source(src):
    """Strike 4: Fuse aligned.update(16, False) + divide_two at a=16 forward (peak 889 Q).
    Supports both ALIGNED = (6..16) and optimal ALIGNED = (7..16).
    """
    upd_line = None
    upd_repl = None
    for cand, repl in (
        ("if a in (7, 8, 9, 10, 11, 12, 13, 14, 15, 16):aligned.update(self,W1,W2,carry,a,False)",
         "if a in (7, 8, 9, 10, 11, 12, 13, 14, 15):aligned.update(self,W1,W2,carry,a,False)"),
        ("if a in (6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16):aligned.update(self,W1,W2,carry,a,False)",
         "if a in (6, 7, 8, 9, 10, 11, 12, 13, 14, 15):aligned.update(self,W1,W2,carry,a,False)"),
    ):
        if src.count(cand) == 1:
            upd_line, upd_repl = cand, repl
            break
    assert upd_line is not None, "Missing aligned.update anchor in prefix"
    div_expr = "(flip_payment.forward if a<=15 else divide_two)(self.Original, b, W1, carry, W2)"
    assert src.count(div_expr) == 1, f"Missing divide_two anchor in prefix (count={src.count(div_expr)})"
    src = src.replace(upd_line, upd_repl)
    src = src.replace(
        div_expr,
        "(flip_payment.forward if a<=15 else _divide_two_fused16)(self.Original, b, W1, carry, W2)",
    )
    return src


# ==============================================================================
# STRIKE 9 (V2): CLEAN-ROOM RATIONAL-MAP TWISTED KARATSUBA JB_186 (3 x 62 = 186 T!)
# ==============================================================================

@cache
def _mc62_x2_terms_local():
    """Load clean-from-source 62-T (x*y, x^2*y) terms from minorcircuit_22187.json."""
    import json
    from pathlib import Path
    p = Path(__file__).resolve().parent / "stack/fixed_input/runs/20261119T020200Z-return-payments/minorcircuit_22187.json"
    raw = json.loads(p.read_text())["terms"]
    terms = tuple((b, a, w) for a, b, w in raw)
    assert len(terms) == 62
    return terms


@cache
def jb186_terms_for_pair(c_val: int, g0_sc: int):
    """100% clean-from-source 186-term (3 x 62) bilinear tensor for confluent_ext.Ext.joint_half('B', b, a):
    Derived purely from the 2-to-1 degree-2 rational map f(r + theta) = (r + theta) + c/(r + theta)
    on P^1(GF(2^12)) + clean 62-T minorcircuit_22187.json. Factor-order-aware via (c_val, g0_sc)!
    Credit: rational-map Karatsuba theorem (Arena DQI #14), clean self-contained implementation here.
    """
    DELTA = 2048
    sq12 = lambda x: F12.mul(x, x)
    inv12 = lambda x: F12.invert(x) if x else 0
    sqrt12 = lambda x: F12.pow(x, 2048) if x else 0

    def mul24(a, b):
        a0, a1 = a & 4095, a >> 12
        b0, b1 = b & 4095, b >> 12
        aa, bb = F12.mul(a0, b0), F12.mul(a1, b1)
        return (aa ^ F12.mul(DELTA, bb)) | ((F12.mul(a0 ^ a1, b0 ^ b1) ^ aa) << 12)

    def inv24(a):
        a0, a1 = a & 4095, a >> 12
        n = sq12(a0) ^ F12.mul(a0, a1) ^ F12.mul(DELTA, sq12(a1))
        ni = inv12(n)
        return F12.mul(a0 ^ a1, ni) | (F12.mul(a1, ni) << 12)

    def head_to_Z(h):
        c0, c1 = h & 4095, h >> 12
        sc0, sc1 = sqrt12(c0), sqrt12(c1)
        return (sc0 ^ F12.mul(g0_sc, sc1)) | (sc1 << 12)

    Z_of_head_cols = [head_to_Z(1 << i) for i in range(24)]
    seen = {}
    g0 = g1 = eta0 = eta1 = 0
    for r in range(4096):
        g = r | (1 << 12)
        eta = (sq12(r) ^ DELTA ^ c_val) | (1 << 12)
        q = mul24(eta, inv24(g))
        q0, q1 = q & 4095, q >> 12
        pr = None if q1 == 0 else F12.mul(q0, inv12(q1))
        if pr in seen:
            r0 = seen[pr]
            g0 = r0 | (1 << 12)
            g1 = g
            eta0 = (sq12(r0) ^ DELTA ^ c_val) | (1 << 12)
            eta1 = eta
            break
        seen[pr] = r
    assert g0 and g1

    rg = mul24(g1, inv24(g0))
    rg2 = mul24(rg, rg)
    lam = mul24(mul24(eta1, inv24(eta0)), inv24(rg)) & 4095
    lami = inv12(lam)
    lam2 = sq12(lam)

    Z_cols = [mul24(1 << j, g0) for j in range(12)] + [mul24(1 << j, g1) for j in range(12)]
    u_from_Z = _invert_gf2_cols(Z_cols, 24)
    u_of_head = [
        sum((((u_from_Z[k] & Z_of_head_cols[i]).bit_count() & 1) << k) for k in range(24))
        for i in range(24)
    ]

    n_cols = [1 << j for j in range(12)] + [mul24(1 << j, rg) for j in range(12)]
    m_from_n = _invert_gf2_cols(n_cols, 24)
    m_of_n = [sum((((m_from_n[k] >> i) & 1) << k) for k in range(24)) for i in range(24)]

    pull = lambda m, cols: sum((((cols[i] & m).bit_count() & 1) << i) for i in range(24))
    slots = (
        ([x & 4095 for x in u_of_head], [x & 4095 for x in m_of_n],
         mul24(eta0, 1 ^ mul24(lami, rg)), mul24(g0, 1 ^ mul24(lami, rg))),
        ([x >> 12 for x in u_of_head], [x >> 12 for x in m_of_n],
         mul24(eta0, mul24(lam2, rg) ^ mul24(lam, rg2)), mul24(g0, mul24(lam, rg) ^ rg2)),
        ([(x & 4095) ^ F12.mul(lam, x >> 12) for x in u_of_head],
         [(x & 4095) ^ F12.mul(lam, x >> 12) for x in m_of_n],
         mul24(eta0, mul24(lami, rg)), mul24(g0, mul24(lami, rg))),
    )
    mc_x2 = _mc62_x2_terms_local()
    terms = []
    for xcols, ycols, cd, ce_c in slots:
        for am, bm, w in mc_x2:
            um = pull(am, xcols)
            vm = pull(bm, ycols)
            wp = w & 4095
            wq = w >> 12
            terms.append((um, vm, mul24(wq, cd) | (mul24(wp, ce_c) << 24)))
    assert len(terms) == 186
    return tuple(terms)


def install_extractor_hooks(ce):
    """Install Strike 3 (hoist_block4_opt), Strike 4 (fused_chart16_conj154), and Strike 9 (JB_186)."""
    from hoist5 import hoist_block5
    ce.Ext.hoist_block4 = hoist_block5
    ce._divide_two_fused16 = divide_two_fused_chart16
    orig_joint_half = ce.Ext.joint_half
    from field_tensor import accumulate_product as _acc_prod

    def _joint_half_jb186(self, kind, head, n, d, e, b, a, reverse=False):
        if kind == "B" and a not in ce.ALIGNED:
            kp = ce._kappa(b) ^ ce._kappa(a)
            if reverse:
                self.b.swap(n, d)
                self.RQ.public_scale(self.b, d, kp)
            terms = jb186_terms_for_pair(kp, self.g0(a, b))
            _acc_prod(self.b, head, n, km.array([*d, *e]), terms)
            if not reverse:
                self.RQ.public_scale(self.b, d, ce.F.invert(kp))
                self.b.swap(n, d)
            counts["jb186_clean"] += 1
            return
        return orig_joint_half(self, kind, head, n, d, e, b, a, reverse=reverse)

    ce.Ext.joint_half = _joint_half_jb186
    print("polarized_gf16_kernels: extractor hooks installed (hoist_block5 + fused_chart16_conj154 + jb186_clean)", flush=True)


# ==============================================================================
# STRIKE 6 (V2): WIDE a=0 ZONE (DEFERRED CARRY -> LIVE=840, PEAK 888, -59 MEAN T!)
# ==============================================================================

def inverse_twelve_deferred_57(builder, source):
    """In-place GF(2^12) deferred inverse in 15 + 17 + 25 = 57 T and 24 peak helpers.
    Self-contained clean-source using local neon_kernels + inverse19.fresh19.
    """
    from tower_inverse import quadratic_basis, apply_inplace_linear, norm_columns, erase_norm
    from quantum_reciprocal import xor_linear
    from neon_kernels import gf64_lift_data, emit_mixed_terms
    from inverse17 import fresh17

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

    child_inv = fresh17(builder, child)                        # 17 T (+13 -> peak 6+5+13 = 24!)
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


def gf24_inverse_deferred_169(A, builder, source, delta=2048):
    """Wide a=0 zone in-place GF(2^24) deferred inverse: 42 + 57 + 70 = 169 T (-21 T vs 192 T!).
    Peak helpers: 12 (norm) + 12 (t_lo) + 24 (inv12_59) = 48 -> 840 + 48 = 888 <= 889!
    """
    from tower_inverse import apply_inplace_linear, norm_columns, erase_norm
    from quantum_reciprocal import xor_linear
    from neon_kernels import gf4096_lift_data, emit_mixed_terms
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

    norm_masks = inverse_twelve_deferred_57(builder, norm)     # 57 T (peak 840+24+24 = 888!)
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
    counts['wide_deferred_169'] += 1
    return A.InverseRecord(id(builder), tuple(source), (m0, m1))


def gf24_inverse_closed_231(A, builder, source, delta=2048):
    """Wide a=0 zone locally closed GF(2^24) inverse: 42 + 57 + 70 + 62 = 231 mean T (-38 mean T vs 271 T!).
    Peak helpers: 48 -> 840 + 48 = 888 <= 889!
    """
    from tower_inverse import apply_inplace_linear, norm_columns, erase_norm
    from quantum_reciprocal import xor_linear
    from neon_kernels import gf4096_lift_data, emit_mixed_terms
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

    norm_masks = inverse_twelve_deferred_57(builder, norm)     # 57 T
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
    counts['wide_closed_231'] += 1


# ==============================================================================
# STRIKE 7 (V2): REORDERED NORM-RETAINING norm_division.divide + w3-RETAINED dependent (-20.8 MEAN T!)
# ==============================================================================

def _repay_inv6_with_w3(builder, norm6, w3, inv_mask6):
    """Pay (-1)^{inv_mask6 . norm6^{-1}} using still-live w3 = N_3(norm6)^{-1} (0 T),
    then restore w3 -> N_3(norm6) (3 T) and erase w3 against norm6 (0 T)!
    Uses inverse19.geometry()'s exact (to, fr, k) tower basis!
    """
    from tower_inverse import apply_inplace_linear, phase_product, erase_norm, kernel
    from inverse19 import geometry
    import nested_norm_inverse as nni
    to, fr, _, _, _, _, _, _, k = geometry()
    apply_inplace_linear(builder, norm6, to)
    cl, cr = norm6[:3], norm6[3:]
    builder.cx(cr, cl)
    phase_product(builder, cl, w3, inv_mask6[:3], kernel(3))
    builder.cx(cr, cl)
    phase_product(builder, cr, w3, inv_mask6[3:], kernel(3))
    nni.inverse_three(builder, w3)               # 3 T: w3 = N_3(norm6)^{-1} -> N_3(norm6)!
    erase_norm(builder, cl, cr, w3, k)           # 0 T!
    builder.free(w3)
    apply_inplace_linear(builder, norm6, fr)


def divide_opt_retained(builder, words, beta):
    """Exact drop-in replacement for norm_division.divide(builder, words, beta):
    Reorders 12-bit conj_6(beta)*word BEFORE allocating norm6 + inv6 + w3 so BOTH
    norm6 (6 q) and w3 = N_3(norm6)^{-1} (3 q) stay live across all 6-bit quarter multiplications!
    Peak helpers: max(12, 6+13, 6+6+3+6) = 21 -> 866 + 21 = 887 <= 889!
    Cost for k=2: 84 + 15 + 19 + 60 + 3 = 181 T (vs 197 static / 195.9 mean => -14.9 mean T, -16 static!).
    """
    from tower_inverse import (quadratic_basis, apply_inplace_linear, init_norm, erase_norm,
                               xor_product, phase_product, kernel)
    from projective_carry import power_rows
    from inverse19 import geometry
    from inverse17 import fresh17
    assert len(beta) == 12
    info = quadratic_basis(12)
    to6, _, _, _, _, _, _, _, _ = geometry()

    # Step 1: 12-bit conj_6(beta) scaling on all words (peak +12 helpers -> 878 <= 889!)
    old_masks = []
    temp12 = builder.alloc_qubits(12)
    apply_inplace_linear(builder, beta, power_rows(64))
    for word in words:
        xor_product(builder, word, beta, temp12)
        builder.swap(word, temp12)
        om = builder.alloc_bits(12)
        builder.hmr(temp12, om)
        old_masks.append(om)
    apply_inplace_linear(builder, beta, power_rows(64))
    builder.free(temp12)

    # Step 2: norm6 = N_6(beta) (15 T) + inv6, w3 = fresh19(norm6, keep_w=True) (19 T, peak +19 -> 885 <= 889!)
    apply_inplace_linear(builder, beta, info['to_tower'])
    norm6 = init_norm(builder, beta[:6], beta[6:], info['delta'])
    apply_inplace_linear(builder, beta, info['from_tower'])
    inv6, w3 = fresh17(builder, norm6, keep_w=True)  # live +15 (norm6:6 + inv6:6 + w3:3)

    # Step 3: 6-bit quarter scaling by inv6 (peak +15+6 = 21 -> 887 <= 889!)
    small = builder.alloc_qubits(6)
    q_records = []
    for word, om in zip(words, old_masks):
        apply_inplace_linear(builder, word, info['to_tower'])
        qms = []
        for half in (word[:6], word[6:]):
            xor_product(builder, half, inv6, small)
            builder.swap(half, small)
            m = builder.alloc_bits(6)
            builder.hmr(small, m)
            qms.append(m)
        apply_inplace_linear(builder, word, info['from_tower'])
        phase_product(builder, word, beta, om, kernel(12))
        builder.free(om)
        q_records.append((word, qms))
    builder.free(small)

    # Step 4: HMR inv6 (in inverse19's exact tower basis!), repay quarters & inv_mask via still-live norm6 & w3!
    apply_inplace_linear(builder, inv6, to6)
    inv_mask = builder.alloc_bits(6)
    builder.hmr(inv6, inv_mask)
    builder.free(inv6)
    for word, qms in q_records:
        apply_inplace_linear(builder, word, info['to_tower'])
        for half, m in zip((word[:6], word[6:]), qms):
            phase_product(builder, half, norm6, m, kernel(6))
            builder.free(m)
        apply_inplace_linear(builder, word, info['from_tower'])
    _repay_inv6_with_w3(builder, norm6, w3, inv_mask)  # 3 T!
    builder.free(inv_mask)
    apply_inplace_linear(builder, beta, info['to_tower'])
    erase_norm(builder, beta[:6], beta[6:], norm6, info['delta'])
    builder.free(norm6)
    apply_inplace_linear(builder, beta, info['from_tower'])
    counts['divide_opt_retained'] += 1


def dependent_opt_w3(builder, alpha, high, beta, neighbor):
    """Exact drop-in replacement for norm_division.dependent retaining w3 = N_3(norm6)^{-1} across temp12!
    Peak helpers: 6 (inv6) + 3 (w3) + 12 (temp12) = 21 -> 866 + 21 = 887 <= 889!
    Saves phase_inverse_six (6 -> 3 T => -2.9 mean T, -3 static T)!
    """
    from tower_inverse import (quadratic_basis, apply_inplace_linear, init_norm, erase_norm,
                               xor_product, phase_product, kernel)
    from projective_carry import power_rows
    from inverse19 import geometry
    from inverse17 import fresh17
    assert all(len(w) == 12 for w in (alpha, high, beta, neighbor))
    info = quadratic_basis(12)
    to6, _, _, _, _, _, _, _, _ = geometry()

    apply_inplace_linear(builder, beta, info['to_tower'])
    norm = init_norm(builder, beta[:6], beta[6:], info['delta'])
    inv6, w3 = fresh17(builder, norm, keep_w=True)
    erase_norm(builder, beta[:6], beta[6:], norm, info['delta'])
    builder.free(norm)
    apply_inplace_linear(builder, beta, info['from_tower'])

    targets = []
    def _quot(word):
        temp12 = builder.alloc_qubits(12)
        apply_inplace_linear(builder, beta, power_rows(64))
        xor_product(builder, word, beta, temp12)
        apply_inplace_linear(builder, beta, power_rows(64))
        builder.swap(word, temp12)
        old = builder.alloc_bits(12)
        builder.hmr(temp12, old)
        builder.free(temp12)
        apply_inplace_linear(builder, word, info['to_tower'])
        small = builder.alloc_qubits(6)
        qms = []
        for half in (word[:6], word[6:]):
            xor_product(builder, half, inv6, small)
            builder.swap(half, small)
            m = builder.alloc_bits(6)
            builder.hmr(small, m)
            qms.append(m)
        builder.free(small)
        apply_inplace_linear(builder, word, info['from_tower'])
        phase_product(builder, word, beta, old, kernel(12))
        builder.free(old)
        targets.append((word, qms))

    _quot(alpha)
    xor_product(builder, neighbor, alpha, high)
    _quot(high)

    apply_inplace_linear(builder, inv6, to6)
    inv_mask = builder.alloc_bits(6)
    builder.hmr(inv6, inv_mask)
    builder.free(inv6)
    apply_inplace_linear(builder, beta, info['to_tower'])
    norm = init_norm(builder, beta[:6], beta[6:], info['delta'])
    apply_inplace_linear(builder, beta, info['from_tower'])
    for word, qms in targets:
        apply_inplace_linear(builder, word, info['to_tower'])
        for half, m in zip((word[:6], word[6:]), qms):
            phase_product(builder, half, norm, m, kernel(6))
            builder.free(m)
        apply_inplace_linear(builder, word, info['from_tower'])
    _repay_inv6_with_w3(builder, norm, w3, inv_mask)  # 3 T!
    builder.free(inv_mask)
    apply_inplace_linear(builder, beta, info['to_tower'])
    erase_norm(builder, beta[:6], beta[6:], norm, info['delta'])
    builder.free(norm)
    apply_inplace_linear(builder, beta, info['from_tower'])
    counts['dependent_opt_w3'] += 1


def install_hoist_block4_opt_and_pa(V7, CE, inst, counts):
    """Fuse hoist_block4_opt (live-T + deg-2 HMR m'_inf, -168 T) with hoist_pa (PA x=0 k=0,1,2, -168 T)."""
    import endnode as EN, hoist_pa
    from tower_inverse import rows_from_columns
    c_pa = hoist_pa.compute_c_pa(CE.SLOT_NODE)
    R_pa_c = rows_from_columns([F12.mul(c_pa, 1 << j) for j in range(12)])
    R_pa_ci = rows_from_columns([F12.mul(F12.invert(c_pa), 1 << j) for j in range(12)])

    # 1. Patch SeqEnd.PA to skip k = 0, 1, 2 e-terms
    def pa_forward(self, b, heads, n, d, e):
        skip = 4 if self.at_zero else 0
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
        skip = 4 if self.at_zero else 0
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
    ext._pa_coeff = c_pa, R_pa_c, R_pa_ci

    orig_prefix = V7.emit_key_prefix
    orig_closing = V7.emit_key_closing

    def wrapped_prefix(builder, syndromes, *args, **kwargs):
        ext._pa_raw = (syndromes[66], syndromes[67])
        try:
            return orig_prefix(builder, syndromes, *args, **kwargs)
        finally:
            ext._pa_raw = None
    ext._pa_coeff = c_pa, R_pa_c, R_pa_ci

    def wrapped_closing(builder, record, *args, **kwargs):
        syn = record['syndromes']
        ext._pa_raw = (syn[66], syn[67])
        try:
            return orig_closing(builder, record, *args, **kwargs)
        finally:
            ext._pa_raw = None
    ext._pa_coeff = c_pa, R_pa_c, R_pa_ci

    V7.emit_key_prefix = wrapped_prefix
    V7.emit_key_closing = wrapped_closing


def install(v, ce, inst, out):
    """Install Strikes 1, 2, 3, 4 on top of Astra #10 stack."""
    emit_fn = v.emit
    for _ in range(8):
        nl = inspect.getclosurevars(emit_fn).nonlocals
        if 'run' in nl:
            break
        if 'native' in nl:
            emit_fn = nl['native']
        else:
            raise RuntimeError(f"Could not locate converter globals from v.emit (keys={list(nl)})")
    f = inspect.getclosurevars(emit_fn).nonlocals['run'].__globals__
    assert 'fwalk' in f and 'centre_fused' in f, sorted(k for k in f if 'walk' in k or 'centre' in k)
    install_converter_hooks(f)
    install_extractor_hooks(ce)
    install_hoist_block4_opt_and_pa(v, ce, inst, counts)
