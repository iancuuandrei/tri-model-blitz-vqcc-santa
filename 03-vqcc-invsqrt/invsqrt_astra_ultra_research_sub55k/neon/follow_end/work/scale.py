# SPDX-License-Identifier: Apache-2.0
# Modified for the December 2026 VQCC inverse square root research release.
"""A two-bit reversible code on the top four scale classes, parked before DIV2."""

from rare import *

CODE = (0, 1, 2)

# Pre-DIV2 1-product witness fi = L0 ^ (A & B) (separates k==8 from k==9 on x=1..63, 153/102 split
# across x=1..255), paired with a 6-T split tree (w1 = aux_i) where Half 0 has a zero leaf + rank-1
# quadratic (3 T -> [k==9]) and Half 1 has an affine leaf + rank-1 quadratic (3 T -> [k==8]),
# cutting FOLD_K to 13.0 T (-3.0 T vs #44, -1.0 T vs [Neon #4]) with only 2 clean temps!
PRE_FI = (62387338, 51757129, 4259736)
PRE_STUMP_H0 = (8978335, 19674862)            # (w2_0, La_0): zero leaf on w2_0==0, rank-1 Q on 57 rows
PRE_STUMP_H1 = (56611432, 66233041, 27154634) # (L0_base, w2_1, La_1): affine leaf on w2_1==0, rank-1 Q on 56 rows

# Astra #69. Same (1,3) rank and endpoint, retargeted to the tail-5 word.
POST_Q1 = (906192070, 2115152606, 270732088)
POST_Q2_L = (403655140, 132476022, 1387501435)
# Exact 3.5-T Stump-CCZ Q2 on POST_Q1's 128 survivors:
# q2(x) = L0_base(x) ^ (w2(x) & (L0(x) ^ (La(x) & Lb(x)))), with (w2, La, Lb) linearly independent.
POST_Q2_STUMP = (1832556271, 1933901273, 920518416, 1197534199, 496780098)


def _solve_post_q2(bits, q1_terms, target, L_masks):
    """Solve rank-3 quadratic Q2 on the surviving rows where Q1 == 1 so Q1 & Q2 == target."""
    q1_v = projection(bits, ([], q1_terms))
    assert np.all(q1_v[target == 1] == 1)
    rows = np.flatnonzero(q1_v == 1)
    n = len(bits)
    sub = [c[rows] for c in bits]
    one = (1 << len(rows)) - 1
    b_pk = [_pack(c) for c in sub]
    y_pk = _pack(target[rows])
    Ls = []
    for m in L_masks:
        v0 = one if (m & 1) else 0
        for i in range(n):
            if (m >> (i + 1)) & 1:
                v0 ^= b_pk[i]
        Ls.append(v0)
    from prefix import solve
    sol = solve([one] + b_pk + [L & c for L in Ls for c in b_pk], y_pk)
    assert sol is not None, "POST Q2 infeasible"
    out = set()
    if sol & 1:
        out ^= {()}
    for i in range(n):
        if (sol >> (1 + i)) & 1:
            out ^= {(i,)}
    idx = 1 + n
    for m in L_masks:
        l_terms = ([()] if (m & 1) else []) + [(i,) for i in range(n) if (m >> (i + 1)) & 1]
        for j in range(n):
            if (sol >> idx) & 1:
                for lt in l_terms:
                    if not lt:
                        out ^= {(j,)}
                    else:
                        a0 = lt[0]
                        out ^= {(a0,)} if a0 == j else {(min(a0, j), max(a0, j))}
            idx += 1
    terms = sorted(out)
    assert len(factors(terms)[1]) <= len(L_masks)
    q2_v = projection(bits, ([], terms))
    assert np.array_equal(q1_v & q2_v, target)
    return [], terms


def _pack(v):
    return int.from_bytes(np.packbits(v.astype(np.uint8), bitorder='little'), 'little')


def _mask_eval(X_mat, mask):
    out = np.zeros(X_mat.shape[0], dtype=np.int64)
    for j in range(X_mat.shape[1]):
        if (mask >> j) & 1:
            out ^= X_mat[:, j]
    return out


def _solve_affine(X_mat, y):
    from prefix import solve
    if len(y) == 0 or not np.any(y):
        return 0
    if np.all(y):
        return 1
    cols_pk = [_pack(X_mat[:, j]) for j in range(X_mat.shape[1])]
    ans = solve(cols_pk, _pack(y))
    assert ans is not None, "affine leaf infeasible"
    return ans


def _fi_from_masks(n, masks):
    """Build exact rank-1 ANF [[], sorted_terms] for L0 ^ (A & B) on n variables."""
    L0, A, B = masks
    out = set()
    if L0 & 1:
        out ^= {()}
    for i in range(n):
        if (L0 >> (i + 1)) & 1:
            out ^= {(i,)}
    a_idx = [()] if (A & 1) else []
    a_idx += [(i,) for i in range(n) if (A >> (i + 1)) & 1]
    b_idx = [()] if (B & 1) else []
    b_idx += [(i,) for i in range(n) if (B >> (i + 1)) & 1]
    for u in a_idx:
        for v in b_idx:
            out ^= {tuple(sorted(set(u) | set(v)))}
    assert len(factors(out)[1]) == 1
    return [], sorted(out)


def _solve_rank1_quad(X_mat, y, L_a):
    """Solve L0 ^ (L_a & L_b) == y over GF(2) for given linear mask L_a."""
    from prefix import solve
    n = X_mat.shape[1] - 1
    La_v = _mask_eval(X_mat, L_a)
    cols_pk = [_pack(X_mat[:, j]) for j in range(n + 1)] + [
        _pack(La_v & X_mat[:, j]) for j in range(1, n + 1)
    ]
    sol = solve(cols_pk, _pack(y))
    assert sol is not None, "rank-1 quadratic leaf infeasible"
    L0 = sol & ((1 << (n + 1)) - 1)
    Lb = (sol >> (n + 1)) << 1
    pred = _mask_eval(X_mat, L0) ^ (La_v & _mask_eval(X_mat, Lb))
    assert np.array_equal(pred, y)
    return L0, L_a, Lb


def build_split_tree(bits, hi, target, stump_h0, stump_h1):
    """Build 6-T split tree routed on aux_i: Half 0 (zero leaf + rank-1, 3 T), Half 1 (affine leaf + rank-1, 3 T)."""
    X_mat = np.column_stack([np.ones(len(target), dtype=np.int64)] + bits)
    # Half 0 (hi == 0 -> [k == 9]): w2_0 == 0 is identically 0, w2_0 == 1 is rank-1 quadratic!
    w2_0, La_0 = stump_h0
    Xh0, yh0 = X_mat[hi == 0], target[hi == 0]
    m0 = _mask_eval(Xh0, w2_0)
    assert not np.any(yh0[m0 == 0]), "Half 0 zero leaf must be identically 0"
    q0 = _solve_rank1_quad(Xh0[m0 == 1], yh0[m0 == 1], La_0)
    half0 = (w2_0, q0)
    # Half 1 (hi == 1 -> [k == 8]): w2_1 == 0 is affine L0_base, w2_1 == 1 is L0_base ^ rank-1 quadratic!
    L0_base, w2_1, La_1 = stump_h1
    Xh1, yh1 = X_mat[hi == 1], target[hi == 1]
    l0_h1 = _mask_eval(Xh1, L0_base)
    m1 = _mask_eval(Xh1, w2_1)
    assert np.array_equal(l0_h1[m1 == 0], yh1[m1 == 0]), "Half 1 affine leaf mismatch"
    q1 = _solve_rank1_quad(Xh1[m1 == 1], yh1[m1 == 1] ^ l0_h1[m1 == 1], La_1)
    half1 = (L0_base, w2_1, q1)

    def eval_q(X, q):
        L0, La, Lb = q
        return _mask_eval(X, L0) ^ (_mask_eval(X, La) & _mask_eval(X, Lb))

    pred0 = _mask_eval(X_mat, w2_0) & eval_q(X_mat, q0)
    pred1 = _mask_eval(X_mat, L0_base) ^ (_mask_eval(X_mat, w2_1) & eval_q(X_mat, q1))
    assert np.array_equal((1 - hi) & pred0, target & (1 - hi))
    assert np.array_equal(hi & pred1, target & hi)
    return half0, half1


def _xor_mask(c, xs, mask, tgt):
    if mask & 1:
        c.x(tgt)
    for k, w in enumerate(xs):
        if (mask >> (k + 1)) & 1:
            c.cx(w, tgt)


def _and_affine_pair(c, xs, mask_a, mask_b, tgt):
    """Compute (L_a & L_b) onto clean wire tgt using 1 and_compute (or 0 if degenerate)."""
    ca, cb = mask_a & 1, mask_b & 1
    va = {k for k in range(len(xs)) if (mask_a >> (k + 1)) & 1}
    vb = {k for k in range(len(xs)) if (mask_b >> (k + 1)) & 1}
    if not va:
        if ca:
            _xor_mask(c, xs, mask_b, tgt)
        return
    if not vb:
        if cb:
            _xor_mask(c, xs, mask_a, tgt)
        return
    if va == vb:
        if ca == cb:
            _xor_mask(c, xs, mask_a, tgt)
        return
    if not (va - vb):
        va, vb, ca, cb = vb, va, cb, ca
    ia = min(va - vb)
    ib = min(vb)
    A, B = xs[ia], xs[ib]
    seq = [(xs[k], A) for k in sorted(va - {ia})] + [(xs[k], B) for k in sorted(vb - {ib})]
    for x, y in seq:
        c.cx(x, y)
    if ca:
        c.x(A)
    if cb:
        c.x(B)
    c.and_compute(A, B, tgt)
    if cb:
        c.x(B)
    if ca:
        c.x(A)
    for x, y in reversed(seq):
        c.cx(x, y)


def _and_wire_affine(c, xs, w_ctrl, mask, tgt):
    """Compute w_ctrl & L(xs) onto clean wire tgt using 1 and_compute (w_ctrl disjoint from xs)."""
    cm = mask & 1
    vs = sorted(k for k in range(len(xs)) if (mask >> (k + 1)) & 1)
    if not vs:
        if cm:
            c.cx(w_ctrl, tgt)
        return
    p = xs[vs[0]]
    rest = [xs[k] for k in vs[1:]]
    for u in rest:
        c.cx(u, p)
    if cm:
        c.x(p)
    c.and_compute(w_ctrl, p, tgt)
    if cm:
        c.x(p)
    for u in reversed(rest):
        c.cx(u, p)


def _z_mask(c, xs, mask, bit):
    """Apply (-1)^(bit * L(xs)) using 0 ancillas and 0 Toffolis."""
    if mask & 1:
        c.neg(bit)
    for k, w in enumerate(xs):
        if (mask >> (k + 1)) & 1:
            c.z(w, bit)


def _cz_affine_pair(c, xs, mask_a, mask_b, bit):
    """Apply (-1)^(bit * L_a(xs) * L_b(xs)) using 0 ancillas and 0 Toffolis."""
    ca, cb = mask_a & 1, mask_b & 1
    va = {k for k in range(len(xs)) if (mask_a >> (k + 1)) & 1}
    vb = {k for k in range(len(xs)) if (mask_b >> (k + 1)) & 1}
    if not va:
        if ca:
            _z_mask(c, xs, mask_b, bit)
        return
    if not vb:
        if cb:
            _z_mask(c, xs, mask_a, bit)
        return
    if va == vb:
        if ca == cb:
            _z_mask(c, xs, mask_a, bit)
        return
    if not (va - vb):
        va, vb, ca, cb = vb, va, cb, ca
    ia = min(va - vb)
    ib = min(vb)
    A, B = xs[ia], xs[ib]
    seq = [(xs[k], A) for k in sorted(va - {ia})] + [(xs[k], B) for k in sorted(vb - {ib})]
    for x, y in seq:
        c.cx(x, y)
    if ca:
        c.x(A)
    if cb:
        c.x(B)
    c.cz(A, B, bit)
    if cb:
        c.x(B)
    if ca:
        c.x(A)
    for x, y in reversed(seq):
        c.cx(x, y)


def _ccz_affine_triple(c, xs, mask0, mask1, mask2, bit):
    """Apply (-1)^(bit * L0(xs) * L1(xs) * L2(xs)) for 3 linearly independent affine forms
    using 0 ancillas and 1 conditioned CCZ (0.5 T expected)."""
    c0, c1, c2 = mask0 & 1, mask1 & 1, mask2 & 1
    f = [mask0 >> 1, mask1 >> 1, mask2 >> 1]
    pivs = []
    seq = []
    for idx in range(3):
        rem = f[idx]
        for p in pivs:
            rem &= ~(1 << p)
        assert rem != 0, "Linearly dependent triple in _ccz_affine_triple"
        p = (rem & -rem).bit_length() - 1
        pivs.append(p)
        others = f[idx] & ~(1 << p)
        for k in range(len(xs)):
            if (others >> k) & 1:
                c.cx(xs[k], xs[p])
                seq.append((xs[k], xs[p]))
                for m_i in range(3):
                    if (f[m_i] >> p) & 1:
                        f[m_i] ^= (1 << k)
        assert f[idx] == (1 << p)
    p0, p1, p2 = xs[pivs[0]], xs[pivs[1]], xs[pivs[2]]
    if c0:
        c.x(p0)
    if c1:
        c.x(p1)
    if c2:
        c.x(p2)
    c.ccz(p0, p1, p2, cond=bit)
    if c2:
        c.x(p2)
    if c1:
        c.x(p1)
    if c0:
        c.x(p0)
    for x, y in reversed(seq):
        c.cx(x, y)


def eval_split_tree_into(c, xs, aux_i, e, g, i_r, tree):
    """Compute [k==9] onto g (3 T) and [k==8] onto i_r (3 T), then g ^= i_r -> g=[k>=8]. Total 7 T!"""
    (w2_0, (L0_0, La_0, Lb_0)), (L0_base, w2_1, (L0_1, La_1, Lb_1)) = tree
    e1 = c.and_compute(e, aux_i)
    c.cx(e1, e)  # e holds e0 = e & ~aux_i, e1 holds e & aux_i

    # Half 0 (e0 -> g = [k == 9], 3 T: zero leaf on w2_0 == 0, rank-1 Q on w2_0 == 1)
    i_h0 = len(c.ops)
    t1, h = c.alloc(2)
    _and_affine_pair(c, xs, La_0, Lb_0, t1)
    _xor_mask(c, xs, L0_0, t1)
    _and_wire_affine(c, xs, t1, w2_0, h)
    undo_h0 = c.mirror(c.ops[i_h0:])
    c.ccx(e, h, g)
    c.ops.extend(undo_h0)
    c.free_([t1, h])

    # Half 1 (e1 -> i_r = [k == 8], 3 T: affine leaf L0_base on w2_1 == 0, rank-1 Q on w2_1 == 1!)
    i_h1 = len(c.ops)
    t1, h = c.alloc(2)
    _and_affine_pair(c, xs, La_1, Lb_1, t1)
    _xor_mask(c, xs, L0_1, t1)
    _and_wire_affine(c, xs, t1, w2_1, h)
    _xor_mask(c, xs, L0_base, h)
    undo_h1 = c.mirror(c.ops[i_h1:])
    c.ccx(e1, h, i_r)
    c.ops.extend(undo_h1)
    c.free_([t1, h])

    # g ^= i_r so g = [k >= 8] and i_r = [k == 8] with zero ccx(g, aux_i, i_r)!
    c.cx(i_r, g)
    c.cx(e1, e)
    c.and_erase(e, aux_i, e1)


@lru_cache(None)
def specs(variant='root'):
    from exception import adjust_pre_div2
    from folded import correction
    from numeric import main
    x = np.arange(1, 256, dtype=np.int64)
    k_route, q_in, P, D_in, k_orig = adjust_pre_div2(x)
    h_cor = correction()
    u = 2 * P + h_cor[(P >> 7) + 2048]
    from idle import adjusted
    y, r = adjusted(q_in, u, k_route)
    v = q_in - 128
    pre = cols(D_in & ((1 << 18) - 1), 18) + cols(v, 7)
    post = cols(y, 25) + cols(v, 3) + cols(r, 2)
    from class_opt import one_product
    fi = _fi_from_masks(len(pre), PRE_FI)
    p9 = one_product([w[:63] for w in post], (k_route[:63] != 9).astype(int))
    hi = projection(pre, fi)
    assert np.array_equal(hi[:63], (k_orig[:63] != 9).astype(int))
    tree = build_split_tree(pre, hi, (k_orig >= 8).astype(int), PRE_STUMP_H0, PRE_STUMP_H1)
    q1 = _fi_from_masks(len(post), POST_Q1)
    q2 = _solve_post_q2(post, q1[1], (k_orig >= 8).astype(int), POST_Q2_L)
    X_post = np.column_stack([np.ones(len(x), dtype=np.int64)] + post)
    L0_b, w2_m, L0_m, La_m, Lb_m = POST_Q2_STUMP
    q2_stump_v = _mask_eval(X_post, L0_b) ^ (
        _mask_eval(X_post, w2_m) & (_mask_eval(X_post, L0_m) ^ (_mask_eval(X_post, La_m) & _mask_eval(X_post, Lb_m)))
    )
    assert np.array_equal(projection(post, q1) & q2_stump_v, (k_orig >= 8).astype(int))
    return [tree, fi], (q1, q2), [p9]


def projection(bits, feature):
    h = bits[0] * 0
    for term in feature[1]:
        t = h * 0 + 1
        for i in term:
            t &= bits[i]
        h ^= t
    return h


def special(c, D, v, g, j, phase):
    from exception import patches
    c.cx(j, g)
    if phase:
        c.zp(g, 6 << 61)
    signals = D + v
    for delta, (mask, change) in zip([-2, -3], patches()):
        assert (mask & change).bit_count() % 2 == 0
        def term(fn):
            evaluate(c, signals + [g], [i for i in range(len(signals)) if mask >> i & 1],
                     [len(signals)], fn)
        t = c.alloc()[0]
        term(lambda a, b: c.and_compute(a, b, t))
        if phase:
            c.zp(t, delta << 61)
        for i, w in enumerate(signals):
            if change >> i & 1:
                c.cx(t, w)
        term(lambda a, b: c.and_erase(a, b, t))
    c.cx(j, g)


def project(c, signals, p):
    t = c.alloc()[0]
    cheby(c, signals, t, p)
    return t


def drop(c, signals, p, t):
    b = c.hmr(t)
    c.free_([t])
    cheby(c, signals, None, p, phase=b)


def and3(c, F):
    i, j, k = F
    t = c.and_compute(i, j)
    u = c.and_compute(t, k)
    c.and_erase(i, j, t)
    return u


def unand3(c, F, u):
    i, j, k = F
    t = c.and_compute(i, j)
    c.and_erase(t, k, u)
    c.and_erase(i, j, t)


def special_x4(c, D, v, g, i):
    """Single-input transvection for x=4 inside k=9 (g XOR i == 1) to y=3*2^24-2 (0 direct T!)."""
    from exception import patch_x4
    mask, change = patch_x4()
    assert (mask & change).bit_count() % 2 == 0
    c.cx(i, g)  # g now holds [k == 9]
    signals = D + v
    def term(fn):
        evaluate(c, signals + [g], [idx for idx in range(len(signals)) if (mask >> idx) & 1],
                 [len(signals)], fn)
    t = c.alloc()[0]
    term(lambda a, b: c.and_compute(a, b, t))
    for idx, w in enumerate(signals):
        if (change >> idx) & 1:
            c.cx(t, w)
    term(lambda a, b: c.and_erase(a, b, t))
    c.cx(i, g)


def saturate(c, F, D, v):
    c.tag("FOLD_K")
    a, b, d, g = F
    start = len(c.ops)
    c.low_debt = c.bit()
    c.scale_debt = c.bit()
    # k in 0..9: for g == 1 (k in {8, 9}), b == 0, d == 0, a == [k == 9].
    # i = g & ~a = [k == 8]; g ^ i = [k == 9].
    c.x(a); i = c.and_compute(a, g); c.x(a)
    c.cx(i, a); c.cx(g, b); c.cx(g, d)
    # CODE = (0, 1, 2): k=7->0, k=8->1 (D[0]), k=9->2 (D[1])
    c.cx(i, D[0]); c.xor(D[1], g, i)
    # 2^-2 turn for k=9 (x=4..15)
    c.cx(g, i); c.zp(i, 1 << 62); c.cx(g, i)
    special_x4(c, D, v, g, i)
    mg = c.hmr(g)
    mi = c.hmr(i)
    c.free_([g, i])

    def rebuild():
        c.reclaim([g])
        tree, fi = specs(c.variant)[0]
        joint = D + v
        aux_i = project(c, joint, fi)
        first = c.and_compute(a, b)
        e = c.and_compute(first, d)
        c.and_erase(a, b, first)
        i_r = c.alloc()[0]
        eval_split_tree_into(c, joint, aux_i, e, g, i_r, tree)
        c.ops.append(("HMR", e, c.fold_e_phase))
        c.free_([e])
        drop(c, joint, fi, aux_i)
        c.z(i_r, mi)
        c.z(g, mg)
        c.z(g, c.scale_debt)
        special_x4(c, D, v, g, i_r)
        c.cx(i_r, D[0]); c.xor(D[1], g, i_r)
        c.cx(i_r, a); c.cx(g, b); c.cx(g, d)
        c.z(a, c.low_debt)
        c.x(a); c.and_erase(a, g, i_r); c.x(a)

    c.install(start, rebuild)
    return F[:3]


def unscale(c, F, word, v, rest):
    signals = word + v[:3] + rest
    _, (q1, q2), p2 = specs(c.variant)
    g = None

    def recover():
        nonlocal g
        e = and3(c, F)
        t0 = project(c, signals, q1)
        e1 = c.and_compute(e, t0)
        drop(c, signals, q1, t0)
        # e is needed only for a later sign. Free its live slot now,
        # write the true high scale bit directly and preserve the original
        # first cofactor debt until the high barrel crosses residue three.
        c.sat_phase = c.hmr(e)
        c.free_([e])
        # 3.5-T Stump-CCZ q2 + g in 2 free wires (-0.5 T vs 4.0-T rank-3 q2):
        # t1 = L0 ^ (La & Lb) (1 T), t0 = L0_base ^ (w2 & t1) (1 T),
        # HMR(t1) (0 T, frees t1), g = e1 & t0 (1 T), HMR(t0) (0.5 T via CCZ(w2, La, Lb)).
        L0_base, w2_m, L0_m, La_m, Lb_m = POST_Q2_STUMP
        t1, t0 = c.alloc(2)
        _and_affine_pair(c, signals, La_m, Lb_m, t1)
        _xor_mask(c, signals, L0_m, t1)
        _and_wire_affine(c, signals, t1, w2_m, t0)
        _xor_mask(c, signals, L0_base, t0)
        m_t1 = c.hmr(t1)
        c.free_([t1])
        _z_mask(c, signals, L0_m, m_t1)
        _cz_affine_pair(c, signals, La_m, Lb_m, m_t1)
        g = c.and_compute(e1, t0)
        m_t0 = c.hmr(t0)
        c.free_([t0])
        _z_mask(c, signals, L0_base, m_t0)
        _cz_affine_pair(c, signals, w2_m, L0_m, m_t0)
        _ccz_affine_triple(c, signals, w2_m, La_m, Lb_m, m_t0)
        m = c.hmr(e1)
        c.free_([e1])
        c.cx(g, F[2])
        # e1 = e*Q1 = g XOR [k==7]*Q1. For the latter product the
        # first lane permutation is a fixed invertible linear transform.
        c.z(g, m)
        c.seven_debt = (signals, q1, m)
        c.cx(g, F[1])
        for t, p in zip(F[:1], p2):
            h = project(c, signals, p)
            c.ccx(g, h, t)
            drop(c, signals, p, h)

    def repeat(k9=None):
        c.cx(g, F[1])
        for t, bit in [(F[0], c.low_debt)]:
            h = c.and_compute(g, t) if k9 is None else k9
            c.xor(h, t, g)
            c.ops.append(("HMR", t, bit))
            c.cx(h, t); c.cx(t, h); c.free_([h])
        c.cx(g, F[2])
        c.ops.append(("HMR", g, c.scale_debt))
        c.free_([g])

    recover()
    return F + [g], repeat


def quadratic_min(bits, target, projection):
    """Solve all quadratic forms in the 22-dim witness subspace and pick the minimum-rank nullspace member."""
    from itertools import combinations
    n = len(bits)
    d = len(projection)
    unpack = lambda m: [j for j in range(n) if m >> j & 1]
    cols_idx = [unpack(m) for m in projection]
    v = [_pack(np.bitwise_xor.reduce([bits[i] for i in col], axis=0)) for col in cols_idx]
    pair_idx = list(combinations(range(d), 2))
    all_cols = [(1 << len(target)) - 1] + [_pack(b) for b in bits] + [v[i] & v[j] for i, j in pair_idx]
    t_pk = _pack(target)
    basis = {}
    nulls = []
    for j, w in enumerate(all_cols):
        m = 1 << j
        while w:
            p = w.bit_length() - 1
            if p not in basis:
                basis[p] = (w, m)
                break
            a, b = basis[p]
            w ^= a
            m ^= b
        else:
            nulls.append(m)
    part = 0
    z = t_pk
    while z:
        p = z.bit_length() - 1
        assert p in basis
        a, b = basis[p]
        part ^= b
        z ^= a
    offset = 1 + n
    k_null = min(len(nulls), 9)
    best = (99, None)
    for cm in range(1 << k_null):
        sol = part
        for bi in range(k_null):
            if (cm >> bi) & 1:
                sol ^= nulls[bi]
        qmask = sol >> offset
        rows = [0] * d
        mm = qmask
        while mm:
            lsb = mm & -mm
            idx = lsb.bit_length() - 1
            i, j = pair_idx[idx]
            rows[i] |= 1 << j
            rows[j] |= 1 << i
            mm ^= lsb
        pivs = {}
        for rw in rows:
            while rw:
                p = rw.bit_length() - 1
                if p not in pivs:
                    pivs[p] = rw
                    break
                rw ^= pivs[p]
        rk = len(pivs) // 2
        if rk < best[0]:
            best = (rk, sol)
    rk, ans = best
    assert rk <= 8, f"rank {rk} > 8"
    keys = [()] + [(i,) for i in range(n)] + pair_idx
    out = set()
    for j, key in enumerate(keys):
        if not (ans >> j) & 1:
            continue
        if not key:
            out ^= {()}
        elif len(key) == 1:
            out ^= {key}
        else:
            for a in cols_idx[key[0]]:
                for b in cols_idx[key[1]]:
                    out ^= {tuple(sorted({a, b}))}
    assert len(factors(out)[1]) == rk
    return [], sorted(out)
