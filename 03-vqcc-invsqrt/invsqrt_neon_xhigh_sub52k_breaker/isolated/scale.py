# SPDX-License-Identifier: Apache-2.0
"""A two-bit reversible code on the top four scale classes, parked before DIV2."""

from rare import *

CODE = (0, 1, 2)

# Pre-DIV2 1-product witness fi = L0 ^ (A & B) (separates k==8 from k==9 on x=1..63, balanced 126/129
# across x=1..255), paired with a 7-T split tree (w1 = aux_i) that computes [k==9] -> g (3 T, zero leaf!)
# and [k==8] -> i_r (4 T), eliminating ccx(g, aux_i, i_r) as well (-2.0 T net in FOLD_K).
PRE_FI = (5883394, 2961105, 1054504)
PRE_SPLIT_TREE = (
    (11799286, 3568234),                # Half 0 (aux_i == 0 -> [k==9]): w2_0 (l2==0 is 0!), w3_01
    (5989531, 42097629, 16278043),      # Half 1 (aux_i == 1 -> [k==8]): w2_1, w3_10, w3_11
)

POST_D = (
    612077331, 340379406, 580401204, 430626490, 729628289, 403434506, 602046547,
    813951525, 550669048, 415238874, 1002823900, 658161295, 712926707, 832497365,
    610780357, 83233978, 621309289, 759053269, 336737454, 295175530, 819303239,
    13154138,
)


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


def build_split_tree(bits, hi, target, splits):
    """Build split decision tree routed on aux_i (hi): Half 0 has zero leaf (3 T), Half 1 has 2 leaves (4 T)."""
    X_mat = np.column_stack([np.ones(len(target), dtype=np.int64)] + bits)
    (w2_0, w3_01), (w2_1, w3_10, w3_11) = splits
    # Half 0 (hi == 0 -> [k == 9]): l2 == 0 is identically 0!
    Xh0, yh0 = X_mat[hi == 0], target[hi == 0]
    l2_0 = _mask_eval(Xh0, w2_0)
    assert not np.any(yh0[l2_0 == 0]), "Half 0 zero leaf must be identically 0"
    Xq0, yq0 = Xh0[l2_0 == 1], yh0[l2_0 == 1]
    l3_01 = _mask_eval(Xq0, w3_01)
    v0_01 = _solve_affine(Xq0[l3_01 == 0], yq0[l3_01 == 0])
    v1_01 = _solve_affine(Xq0[l3_01 == 1], yq0[l3_01 == 1])
    half0 = (w2_0, (w3_01, v0_01, v0_01 ^ v1_01))
    # Half 1 (hi == 1 -> [k == 8]): two 1-AND quarters
    Xh1, yh1 = X_mat[hi == 1], target[hi == 1]
    l2_1 = _mask_eval(Xh1, w2_1)
    leaves1 = []
    for q_val, w3 in [(0, w3_10), (1, w3_11)]:
        qm = l2_1 == q_val
        Xq, yq = Xh1[qm], yh1[qm]
        l3 = _mask_eval(Xq, w3)
        v0 = _solve_affine(Xq[l3 == 0], yq[l3 == 0])
        v1 = _solve_affine(Xq[l3 == 1], yq[l3 == 1])
        leaves1.append((w3, v0, v0 ^ v1))
    half1 = (w2_1, leaves1)

    def eval_leaf(X, lf):
        w3, v0, dv = lf
        return _mask_eval(X, v0) ^ (_mask_eval(X, w3) & _mask_eval(X, dv))

    pred0 = _mask_eval(X_mat, w2_0) & eval_leaf(X_mat, half0[1])
    a1 = eval_leaf(X_mat, leaves1[0])
    b1 = eval_leaf(X_mat, leaves1[1])
    pred1 = a1 ^ (_mask_eval(X_mat, w2_1) & (a1 ^ b1))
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


def eval_split_tree_into(c, xs, aux_i, e, g, i_r, tree):
    """Compute [k==9] onto g (3 T) and [k==8] onto i_r (4 T), then g ^= i_r -> g=[k>=8]. Total 8 T!"""
    (w2_0, lf_01), (w2_1, (lf_10, lf_11)) = tree
    e1 = c.and_compute(e, aux_i)
    c.cx(e1, e)  # e holds e0 = e & ~aux_i, e1 holds e & aux_i

    # Half 0 (e0 -> g = [k == 9], 3 T: zero leaf on w2_0 == 0!)
    i_h0 = len(c.ops)
    t1, h = c.alloc(2)
    w3_01, v0_01, dv_01 = lf_01
    _and_affine_pair(c, xs, w3_01, dv_01, t1)
    _xor_mask(c, xs, v0_01, t1)
    _and_wire_affine(c, xs, t1, w2_0, h)
    undo_h0 = c.mirror(c.ops[i_h0:])
    c.ccx(e, h, g)
    c.ops.extend(undo_h0)
    c.free_([t1, h])

    # Half 1 (e1 -> i_r = [k == 8], 4 T)
    i_h1 = len(c.ops)
    t0, t1, h = c.alloc(3)
    w3_10, v0_10, dv_10 = lf_10
    _and_affine_pair(c, xs, w3_10, dv_10, t0)
    _xor_mask(c, xs, v0_10, t0)
    w3_11, v0_11, dv_11 = lf_11
    _and_affine_pair(c, xs, w3_11, dv_11, t1)
    _xor_mask(c, xs, v0_11, t1)
    c.cx(t0, t1)
    _and_wire_affine(c, xs, t1, w2_1, h)
    c.cx(t0, t1)
    c.cx(t0, h)
    undo_h1 = c.mirror(c.ops[i_h1:])
    c.ccx(e1, h, i_r)
    c.ops.extend(undo_h1)
    c.free_([t0, t1, h])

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
    y, r = main(q_in, u)
    v = q_in - 128
    pre = cols(D_in & ((1 << 18) - 1), 18) + cols(v, 7)
    post = cols(y, 25) + cols(v, 3) + cols(r, 2)
    from class_opt import one_product
    fi = _fi_from_masks(len(pre), PRE_FI)
    p9 = one_product([w[:63] for w in post], (k_route[:63] != 9).astype(int))
    hi = projection(pre, fi)
    assert np.array_equal(hi[:63], (k_orig[:63] != 9).astype(int))
    tree = build_split_tree(pre, hi, (k_orig >= 8).astype(int), PRE_SPLIT_TREE)
    r1 = quadratic_min(post, (k_orig >= 8).astype(int), POST_D)
    return [tree, fi], r1, [p9]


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


def special_x4(c, D, v, g, i, phase):
    """Single-input transvection for x=4 inside k=9 (g XOR i == 1) avoiding h1 overflow on P=261119."""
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
    if phase:
        c.zp(t, 1 << 61)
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
    special_x4(c, D, v, g, i, True)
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
        special_x4(c, D, v, g, i_r, False)
        c.cx(i_r, D[0]); c.xor(D[1], g, i_r)
        c.cx(i_r, a); c.cx(g, b); c.cx(g, d)
        c.z(a, c.low_debt)
        c.x(a); c.and_erase(a, g, i_r); c.x(a)

    c.install(start, rebuild)
    return F[:3]


def unscale(c, F, word, v, rest):
    signals = word + v[:3] + rest
    g = c.alloc()[0]
    _, p1, p2 = specs(c.variant)

    def recover():
        e = and3(c, F)
        tmp = project(c, signals, p1)
        c.ccx(e, tmp, g)
        drop(c, signals, p1, tmp)
        c.sat_phase = c.hmr(e)
        c.free_([e])
        c.cx(g, F[2])
        c.cx(g, F[1])
        for t, p in zip(F[:1], p2):
            h = project(c, signals, p)
            c.ccx(g, h, t)
            drop(c, signals, p, h)

    def repeat():
        c.cx(g, F[1])
        for t, bit in [(F[0], c.low_debt)]:
            h = c.and_compute(g, t)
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
