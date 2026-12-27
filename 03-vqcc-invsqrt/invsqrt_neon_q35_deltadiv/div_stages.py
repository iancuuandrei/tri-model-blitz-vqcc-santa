#!/usr/bin/env python3
"""
div_stages.py — Clean-from-source Apache-2.0 ZERO-HELD-WIRE F4_L7_L7 (lvl1) delta/d DIV1 & theta/d DIV2
with lazy low-zero carry-bank allocation, telescoping-XOR level-1 tail precision (0-Tof clean erase!),
and exact GF(2) affine leftover cleanup.

For m = 6 (F1 = 4, a1 = 11, s1 = [0,0,0,1,2,3,4], a2 = 12, s2 = [0,0,0,1,2,3,4]):
  - DIV1: R1 = 21w + 1 lvl1 wire = 22w (3..9 clean carry-bank wires @ Q=35!), held1 = 0!
  - DIV2: R2 = 22w + 1 lvl1 wire = 23w (2..3 clean carry-bank wires @ Q=35!), held2 = 0!
  - Output U: exact 20-bit signed register U[0..19] (live = 30 -> 5 clean wires @ Q=35!!).

Self-test: python div_stages.py
"""
from __future__ import annotations

import numpy as np
from kit import Circ, Sim, ONE
import arith as A


def gf2_affine(cols: list[np.ndarray], y: np.ndarray) -> tuple[list[int], int] | None:
    """Solve y = XOR(cols[idx]) ^ const over GF(2) on all samples, or return None."""
    n = len(y)
    M = np.stack([c_.astype(np.uint8) for c_ in cols] + [np.ones(n, dtype=np.uint8)], axis=1)
    Aug = np.concatenate([M, y.astype(np.uint8)[:, None]], axis=1).copy()
    rows, ncol = Aug.shape[0], M.shape[1]
    piv = []
    r = 0
    for col in range(ncol):
        sel = np.nonzero(Aug[r:, col])[0]
        if not len(sel):
            continue
        p = r + int(sel[0])
        if p != r:
            Aug[[r, p]] = Aug[[p, r]]
        hit = np.nonzero(Aug[:, col])[0]
        hit = hit[hit != r]
        Aug[hit] ^= Aug[r]
        piv.append(col)
        r += 1
        if r == rows:
            break
    if Aug[r:, -1].any():
        return None
    sol = np.zeros(ncol, dtype=np.uint8)
    for i, col in enumerate(piv):
        sol[col] = Aug[i, -1]
    idx = [int(i) for i in np.nonzero(sol[:-1])[0]]
    return idx, int(sol[-1])


def apply_affine_cleanup(c: Circ, rel: dict[int, tuple[list[int], int] | None], known: list[int], u: list[int]) -> list[int]:
    cleared = []
    for pos, r in sorted(rel.items()):
        if r is None:
            continue
        cols, const = r
        for col in cols:
            c.cx(known[col], u[pos])
        if const:
            c.x(u[pos])
        cleared.append(u[pos])
    return cleared


def st_div_line(
    c: Circ,
    R_init: dict[int, int],
    v: list[int],
    m: int,
    a: int,
    sched: list[int],
    x2: int = 0,
    lazy_lo: int = 0,
) -> tuple[dict, list, list[int]]:
    """
    Exact non-restoring line-form division by d = 2^(m+1) + 2*v + 1 (m+2 bits)
    with lazy low-zero allocation and automatic level-1 telescoping-XOR tail wire!
    Supports sched[k-1] >= max(0, k - x2 - 3) (lvl in {0, 1}).
    """
    dsrc = [ONE] + list(v) + [ONE]
    Vb = list(v) + [ONE]
    Rd = dict(R_init)
    top_have = max(Rd)
    top_need = a + m + 3
    for p in range(top_have + 1, top_need + 1):
        w = c.alloc(1)[0]
        c.cx(Rd[top_have], w)
        Rd[p] = w

    def get_w(p: int) -> int:
        if p not in Rd:
            assert p >= min(lazy_lo, -x2)
            Rd[p] = c.alloc(1)[0]
        return Rd[p]

    digit: dict = {}
    for t in range(a, -x2 - 1, -1):
        sig = get_w(t + m + 3)
        tgt = [get_w(p) for p in range(t, t + m + 3)]
        A.fadd(c, sig, dsrc + [None], tgt)
        digit[t] = sig

    assert sched[x2] == 0
    tw = m + 2
    base = -x2
    sig = get_w(base + tw)
    tgt = [get_w(p) for p in range(base, base + tw)]
    A.frame(c, sig, tgt)
    c.x(sig)
    A.add(c, Vb + [None] * (tw - len(Vb)), tgt, cin=sig)
    c.x(sig)
    A.frame(c, sig, tgt)
    digit[-(x2 + 1)] = sig

    u = list(tgt)
    f1_w = None
    f2_w = None
    init1_w = None
    init2_w = None
    lvl1_rows: list[tuple[int, int, object, object]] = []          # (k, ctl_w, a0, ci0)
    lvl2_rows: list[tuple[int, int, object, object, object]] = []  # (k, ctl_w, a0, a1, ci0)

    def _xor_maj(c_ref: Circ, a_src, b_w: int, ci_src, dst_w: int) -> None:
        """XOR MAJ(a_src, b_w, ci_src) into dst_w using 0 extra wires (<= 1 CCX)."""
        f_carry = A._form_b(a_src, b_w, A._lit(ci_src))
        if f_carry[0] == "const":
            if f_carry[1]:
                c_ref.x(dst_w)
        elif f_carry[0] == "alias":
            c_ref.cx(f_carry[1], dst_w)
            if f_carry[2]:
                c_ref.x(dst_w)
        else:
            _, xw, yw, ops_c = f_carry
            A._emit_ops(c_ref, ops_c)
            c_ref.ccx(xw, yw, dst_w)
            A._emit_ops(c_ref, ops_c[::-1])
            A._xor_lit(c_ref, A._lit(ci_src), dst_w)

    def _compute_maj_clean(c_ref: Circ, a_src, b_w: int, ci_src, dst_w: int):
        """Compute MAJ(a_src, b_w, ci_src) onto clean wire dst_w via ANDC (0 undo Tof!). Returns undo token."""
        f_carry = A._form_b(a_src, b_w, A._lit(ci_src))
        if f_carry[0] == "const":
            if f_carry[1]:
                c_ref.x(dst_w)
            return ("const", f_carry[1], dst_w)
        elif f_carry[0] == "alias":
            c_ref.cx(f_carry[1], dst_w)
            if f_carry[2]:
                c_ref.x(dst_w)
            return ("alias", f_carry[1], f_carry[2], dst_w)
        else:
            _, xw, yw, ops_c = f_carry
            A._emit_ops(c_ref, ops_c)
            c_ref.and_compute(xw, yw, dst_w)
            A._emit_ops(c_ref, ops_c[::-1])
            A._xor_lit(c_ref, A._lit(ci_src), dst_w)
            return ("and", xw, yw, ops_c, A._lit(ci_src), dst_w)

    def _erase_maj_clean(c_ref: Circ, tok) -> None:
        if tok[0] == "const":
            if tok[1]:
                c_ref.x(tok[2])
        elif tok[0] == "alias":
            if tok[2]:
                c_ref.x(tok[3])
            c_ref.cx(tok[1], tok[3])
        else:
            _, xw, yw, ops_c, ci_lit, dst_w = tok
            A._xor_lit(c_ref, ci_lit, dst_w)
            A._emit_ops(c_ref, ops_c)
            c_ref.and_erase(xw, yw, dst_w, free=False)
            A._emit_ops(c_ref, ops_c[::-1])

    for k in range(x2 + 2, len(sched) + 1):
        kk = sched[k - 1]
        lvl = (k - x2 - 2) - kk
        assert lvl in (0, 1, 2), f"Unsupported level {lvl} at row k={k}, kk={kk}"
        u = [u[tw - 1]] + u[0 : tw - 1]
        src = Vb[kk + 1 :]
        if lvl == 0:
            A.fadd(c, u[0], src + [None] * (tw - 1 - kk - len(src)), u[kk + 1 : tw], cin=Vb[kk])
        elif lvl == 1:
            if f1_w is None:
                f1_w = c.alloc(1)[0]
                init1_w = u[1]
                c.cx(init1_w, f1_w)
            low_t = [f1_w] + u[k - x2 - 1 : tw]
            A.fadd(c, u[0], src + [None] * (len(low_t) - len(src)), low_t, cin=Vb[kk])
            a0 = src[0] if src else None
            ci0 = Vb[kk]
            lvl1_rows.append((k, u[0], a0, ci0))
        else:
            assert f1_w is not None, "lvl=2 must follow lvl=1"
            if f2_w is None:
                f2_w = c.alloc(1)[0]
                init2_w = u[1]
                c.cx(init2_w, f2_w)
            low_t = [f2_w, f1_w] + u[k - x2 - 1 : tw]
            A.fadd(c, u[0], src + [None] * (len(low_t) - len(src)), low_t, cin=Vb[kk])
            a0 = src[0] if len(src) > 0 else None
            a1 = src[1] if len(src) > 1 else None
            ci0 = Vb[kk]
            lvl2_rows.append((k, u[0], a0, a1, ci0))
        c.cx(v[0], u[0])
        digit[-k] = u[0]

    # Strip nonlinear carries from leftover wire tgtL = u[len(sched)-1-x2] walking f2_w, f1_w backwards!
    # Leaves tgtL 100% AFFINE and frees BOTH f2_w and f1_w (0 held wires!).
    if f2_w is not None:
        tgtL = u[len(sched) - 1 - x2]
        ct = c.alloc(1)[0]
        for k, ctl_w, a0, a1, ci0 in reversed(lvl2_rows):
            A._xor_src(c, a0, f2_w)
            A._xor_src(c, ci0, f2_w)
            c.cx(v[0], ctl_w)
            A.frame(c, ctl_w, [f2_w, f1_w])
            tok = _compute_maj_clean(c, a0, f2_w, ci0, ct)
            A._xor_src(c, a1, f1_w)
            c.cx(ct, f1_w)
            # Now f1_w is its framed value BEFORE row k; strip carry1 = MAJ(a1, f1_w, ct) from tgtL!
            _xor_maj(c, a1, f1_w, ct, tgtL)
            _erase_maj_clean(c, tok)
            A.frame(c, ctl_w, [f2_w, f1_w])
            c.cx(v[0], ctl_w)
        c.free_([ct])
        c.cx(init2_w, f2_w)
        c.free_([f2_w])

    if f1_w is not None:
        tgtL = u[len(sched) - 1 - x2]
        for k, ctl_w, a0, ci0 in reversed(lvl1_rows):
            A._xor_src(c, a0, f1_w)
            A._xor_src(c, ci0, f1_w)
            c.cx(v[0], ctl_w)
            A.frame(c, ctl_w, [f1_w])
            _xor_maj(c, a0, f1_w, ci0, tgtL)
            A.frame(c, ctl_w, [f1_w])
            c.cx(v[0], ctl_w)
        c.cx(init1_w, f1_w)
        c.free_([f1_w])

    digit["fin"] = u[tw - 1]
    for k in range(x2 + 2, len(sched) + 1):
        c.cx(v[0], digit[-k])

    order = list(range(a, -1, -1)) + [-k for k in range(1, len(sched) + 1)] + ["fin"]
    return digit, order, u


def build_div2_input_odd(c: Circ, dig1: dict, ord1: list, free_w: int) -> dict[int, int]:
    """Odd-centered (n1+1)-bit two's complement dividend R2 = [1, ~dig1[n1-1..1], dig1[0]]."""
    n1 = len(ord1)
    c.x(free_w)
    R2 = {0: free_w}
    for pos in range(1, n1):
        w = dig1[ord1[n1 - pos]]
        c.x(w)
        R2[pos] = w
    R2[n1] = dig1[ord1[0]]
    return R2


def build_div2_input_direct(c: Circ, dig1: dict, ord1: list) -> dict[int, int]:
    """
    Direct n1-bit two's complement dividend R2 = [~dig1[n1-1..1], dig1[0]] (NO odd-center 1 wire!).
    For F1=5, a1=12, L1=7: n1 = 21 digits -> 21-wire R2_direct = (val1 - 1) >> 1 (2x finer LSB & 1 fewer wire!).
    """
    n1 = len(ord1)
    R2: dict[int, int] = {}
    for pos in range(n1 - 1):
        w = dig1[ord1[n1 - 1 - pos]]
        c.x(w)
        R2[pos] = w
    R2[n1 - 1] = dig1[ord1[0]]
    return R2


def derive_f5_direct_relations(m: int = 6, F1: int = 5, a1: int = 12, s1=None, a2: int = 12, s2=None, nsamp: int = 2048):
    from explore_m6_model import MAX_X
    import norm_root as NR

    if s1 is None:
        s1 = [0, 0, 0, 1, 2, 3, 4]
    if s2 is None:
        s2 = [0, 0, 0, 1, 2, 3, 4]

    rng = np.random.default_rng(123)
    xs = np.unique(np.concatenate([
        np.arange(1, 300, dtype=np.int64),
        rng.integers(1, MAX_X + 1, nsamp, dtype=np.int64),
        np.array([MAX_X, 1 << 20, (1 << 20) - 1, 1 << 18], dtype=np.int64),
    ]))

    c1 = Circ(n_fixed=22, cap=48)
    X = list(range(22))
    NR.st_norm(c1, X)
    NR.st_root_exact(c1, X, m)
    NR.st_centre(c1, X, m)
    v = X[22 - m : 22]
    R1 = {F1 + i: X[i] for i in range(22 - m)}
    dig1, ord1, u1 = st_div_line(c1, R1, v, m, a1, s1, x2=0, lazy_lo=0)

    sim1 = Sim(len(xs), c1.next, seed=7)
    sim1.set_word(X, xs)
    sim1.run(c1.ops)
    known1 = [dig1[k_] for k_ in ord1] + list(v)
    cols1 = [sim1.q[w].astype(np.int64) for w in known1]
    rel1 = {pos: gf2_affine(cols1, sim1.q[w].astype(np.int64))
            for pos, w in enumerate(u1) if w not in known1}

    c2 = Circ(n_fixed=22, cap=48)
    X2 = list(range(22))
    NR.st_norm(c2, X2)
    NR.st_root_exact(c2, X2, m)
    NR.st_centre(c2, X2, m)
    v2 = X2[22 - m : 22]
    R1_2 = {F1 + i: X2[i] for i in range(22 - m)}
    dig1_2, ord1_2, u1_2 = st_div_line(c2, R1_2, v2, m, a1, s1, x2=0, lazy_lo=0)
    known1_2 = [dig1_2[k_] for k_ in ord1_2] + list(v2)
    clr1 = apply_affine_cleanup(c2, rel1, known1_2, u1_2)
    c2.free_(clr1)

    R2 = build_div2_input_direct(c2, dig1_2, ord1_2)
    dig2, ord2, u2 = st_div_line(c2, R2, v2, m, a2, s2, x2=0, lazy_lo=0)

    sim2 = Sim(len(xs), c2.next, seed=11)
    sim2.set_word(X2, xs)
    sim2.run(c2.ops)
    known2 = [dig2[k_] for k_ in ord2] + list(v2)
    cols2 = [sim2.q[w].astype(np.int64) for w in known2]
    rel2 = {pos: gf2_affine(cols2, sim2.q[w].astype(np.int64))
            for pos, w in enumerate(u2) if w not in known2}
    return rel1, rel2


def st_div1_div2_f5_direct(c: Circ, X: list[int], rel1: dict, rel2: dict,
                           m: int = 6, F1: int = 5, a1: int = 12, s1=None, a2: int = 12, s2=None):
    """
    Zero-held-wire F5_DIRECT_R2 (lvl1) DIV1 + DIV2!
      - DIV1: F1=5, a1=12, L1=7 -> 21 digits (2x finer LSB!), held1=0!
      - DIV2: direct 21-wire R2 (NO odd-center wire -> 3 clean wires @ Q=35!), a2=12, L2=7 -> 20-bit U, held2=0!
    Returns (U[0..19], held1, held2) where held1 == [] and held2 == []!
    """
    if s1 is None:
        s1 = [0, 0, 0, 1, 2, 3, 4]
    if s2 is None:
        s2 = [0, 0, 0, 1, 2, 3, 4]
    v = X[22 - m : 22]

    c.tag("DIV1")
    R1 = {F1 + i: X[i] for i in range(22 - m)}
    dig1, ord1, u1 = st_div_line(c, R1, v, m, a1, s1, x2=0, lazy_lo=0)
    known1 = [dig1[k_] for k_ in ord1] + list(v)
    clr1 = apply_affine_cleanup(c, rel1, known1, u1)
    c.free_(clr1)
    held1 = [w for w in u1 if w not in known1 and w not in clr1]

    c.tag("DIV2")
    R2 = build_div2_input_direct(c, dig1, ord1)
    dig2, ord2, u2 = st_div_line(c, R2, v, m, a2, s2, x2=0, lazy_lo=0)
    known2 = [dig2[k_] for k_ in ord2] + list(v)
    clr2 = apply_affine_cleanup(c, rel2, known2, u2)
    c.free_(clr2)
    held2 = [w for w in u2 if w not in known2 and w not in clr2]

    n2 = len(ord2)
    U_full = [dig2[ord2[n2 - 1 - j]] for j in range(n2)]
    c.x(U_full[n2 - 1])
    c.cx(U_full[n2 - 2], U_full[n2 - 1])
    c.free_([U_full[n2 - 1]])
    return U_full[:-1], held1, held2


def derive_f4_lvl1_relations(m: int = 6, F1: int = 4, a1: int = 11, s1=None, a2: int = 12, s2=None, nsamp: int = 2048):
    from explore_m6_model import MAX_X
    import norm_root as NR

    if s1 is None:
        s1 = [0, 0, 0, 1, 2, 3, 4]
    if s2 is None:
        s2 = [0, 0, 0, 1, 2, 3, 4]

    rng = np.random.default_rng(123)
    xs = np.unique(np.concatenate([
        np.arange(1, 300, dtype=np.int64),
        rng.integers(1, MAX_X + 1, nsamp, dtype=np.int64),
        np.array([MAX_X, 1 << 20, (1 << 20) - 1, 1 << 18], dtype=np.int64),
    ]))

    # Stage 1: DIV1
    c1 = Circ(n_fixed=22, cap=48)
    X = list(range(22))
    NR.st_norm(c1, X)
    NR.st_root_exact(c1, X, m)
    NR.st_centre(c1, X, m)
    v = X[22 - m : 22]
    R1 = {F1 + i: X[i] for i in range(22 - m)}
    dig1, ord1, u1 = st_div_line(c1, R1, v, m, a1, s1, x2=0, lazy_lo=0)

    sim1 = Sim(len(xs), c1.next, seed=7)
    sim1.set_word(X, xs)
    sim1.run(c1.ops)
    known1 = [dig1[k_] for k_ in ord1] + list(v)
    cols1 = [sim1.q[w].astype(np.int64) for w in known1]
    rel1 = {pos: gf2_affine(cols1, sim1.q[w].astype(np.int64))
            for pos, w in enumerate(u1) if w not in known1}

    # Stage 2: DIV2
    c2 = Circ(n_fixed=22, cap=48)
    X2 = list(range(22))
    NR.st_norm(c2, X2)
    NR.st_root_exact(c2, X2, m)
    NR.st_centre(c2, X2, m)
    v2 = X2[22 - m : 22]
    R1_2 = {F1 + i: X2[i] for i in range(22 - m)}
    dig1_2, ord1_2, u1_2 = st_div_line(c2, R1_2, v2, m, a1, s1, x2=0, lazy_lo=0)
    known1_2 = [dig1_2[k_] for k_ in ord1_2] + list(v2)
    clr1 = apply_affine_cleanup(c2, rel1, known1_2, u1_2)
    free_w = clr1[0] if clr1 else c2.alloc(1)[0]
    if len(clr1) > 1:
        c2.free_(clr1[1:])

    R2 = build_div2_input_odd(c2, dig1_2, ord1_2, free_w)
    dig2, ord2, u2 = st_div_line(c2, R2, v2, m, a2, s2, x2=0, lazy_lo=0)

    sim2 = Sim(len(xs), c2.next, seed=11)
    sim2.set_word(X2, xs)
    sim2.run(c2.ops)
    known2 = [dig2[k_] for k_ in ord2] + list(v2)
    cols2 = [sim2.q[w].astype(np.int64) for w in known2]
    rel2 = {pos: gf2_affine(cols2, sim2.q[w].astype(np.int64))
            for pos, w in enumerate(u2) if w not in known2}
    return rel1, rel2


def st_div1_div2_f4_lvl1(c: Circ, X: list[int], rel1: dict, rel2: dict,
                         m: int = 6, F1: int = 4, a1: int = 11, s1=None, a2: int = 12, s2=None):
    """
    Zero-held-wire F4_L7_L7 (lvl1) DIV1 + DIV2!
    Returns (U[0..19], held1, held2) where held1 == [] and held2 == []!
    """
    if s1 is None:
        s1 = [0, 0, 0, 1, 2, 3, 4]
    if s2 is None:
        s2 = [0, 0, 0, 1, 2, 3, 4]
    v = X[22 - m : 22]

    c.tag("DIV1")
    R1 = {F1 + i: X[i] for i in range(22 - m)}
    dig1, ord1, u1 = st_div_line(c, R1, v, m, a1, s1, x2=0, lazy_lo=0)
    known1 = [dig1[k_] for k_ in ord1] + list(v)
    clr1 = apply_affine_cleanup(c, rel1, known1, u1)
    held1 = [w for w in u1 if w not in known1 and w not in clr1]

    c.tag("DIV2")
    free_w = clr1[0] if clr1 else c.alloc(1)[0]
    if len(clr1) > 1:
        c.free_(clr1[1:])
    R2 = build_div2_input_odd(c, dig1, ord1, free_w)
    dig2, ord2, u2 = st_div_line(c, R2, v, m, a2, s2, x2=0, lazy_lo=0)
    known2 = [dig2[k_] for k_ in ord2] + list(v)
    clr2 = apply_affine_cleanup(c, rel2, known2, u2)
    c.free_(clr2)
    held2 = [w for w in u2 if w not in known2 and w not in clr2]

    n2 = len(ord2)
    # U = -(val2 + 1) >> 1: bit j = dig2[ord2[n2-1-j]], top bit = ~dig2[ord2[0]]
    U_full = [dig2[ord2[n2 - 1 - j]] for j in range(n2)]
    c.x(U_full[n2 - 1])
    # Free redundant sign bit U_full[20] == U_full[19] -> 20-bit U!
    c.cx(U_full[n2 - 2], U_full[n2 - 1])
    c.free_([U_full[n2 - 1]])
    return U_full[:-1], held1, held2


def _self_test():
    from explore_m6_model import ref_norm, ref_root, nr_div_line, MAX_X
    import norm_root as NR

    m, F1, a1, s1, a2, s2 = 6, 4, 11, [0, 0, 0, 1, 2, 3, 4], 12, [0, 0, 0, 1, 2, 3, 4]
    rel1, rel2 = derive_f4_lvl1_relations(m, F1, a1, s1, a2, s2)
    print("F4_L7_L7 lvl1 relations:", rel1, rel2, flush=True)

    rng = np.random.default_rng(555)
    xs = np.unique(np.concatenate([
        np.arange(1, 300, dtype=np.int64),
        rng.integers(1, MAX_X + 1, 3000, dtype=np.int64),
        np.array([MAX_X, 1 << 20, (1 << 20) - 1, 1 << 18], dtype=np.int64),
    ]))
    n_ref, k_ref = ref_norm(xs)
    Q_ref, _ = ref_root(n_ref, m)
    d_ref = 2 * Q_ref + 1
    delta_ref = n_ref - 64 * d_ref * d_ref
    _, v1_ref = nr_div_line(delta_ref, d_ref, a1, s1, F_shift=F1)
    _, v2_ref = nr_div_line(v1_ref, d_ref, a2, s2, F_shift=0)
    U_ref = -(v2_ref + 1) >> 1

    for cap in (35, 34):
        c = Circ(n_fixed=22, cap=cap)
        X = list(range(22))
        c.tag("NORM")
        F = NR.st_norm(c, X)
        c.tag("ROOT")
        NR.st_root_exact(c, X, m)
        c.tag("CENTRE")
        NR.st_centre(c, X, m)
        U, held1, held2 = st_div1_div2_f4_lvl1(c, X, rel1, rel2, m, F1, a1, s1, a2, s2)
        live_at_U = c.live
        fwd = list(c.ops)
        c.tag("UNDO")
        c.ops.extend(Circ.mirror_blocks(fwd, c.blocks))

        sim = Sim(len(xs), c.next, seed=77 + cap)
        sim.set_word(X, xs)
        sim.run(fwd)
        U_got = sim.get_word(U, signed=True)
        assert np.array_equal(U_got, U_ref), f"cap={cap}: U mismatch! max diff={np.max(np.abs(U_got - U_ref))}"

        sim.run(c.ops, start=len(fwd))
        assert np.array_equal(sim.get_word(X), xs), f"cap={cap}: X not restored!"
        for q in range(22, c.next):
            assert not sim.q[q].any(), f"cap={cap}: dirty ancilla q{q}"
        assert not sim.sign.any(), f"cap={cap}: phase sign error!"

        print(f"F4_L7_L7 LVL1 cap={cap} PASSED ({len(xs)} inputs)! peak={c.peak}q, live_at_U={live_at_U} "
              f"(held1={len(held1)}, held2={len(held2)}, {cap-live_at_U} clean for H1!), "
              f"total_tof={c.toffolis_exp():.1f}, stages={c.stage_counts()}, peaks={c.stage_peaks}", flush=True)

    # Also test F5_DIRECT_R2 (lvl1): 21-digit DIV1 -> direct 21w R2 -> 20-bit U (held1=0, held2=0!)
    rel1_f5, rel2_f5 = derive_f5_direct_relations(m=6, F1=5, a1=12, s1=s1, a2=12, s2=s2)
    print("\nF5_DIRECT_R2 lvl1 relations:", rel1_f5, rel2_f5, flush=True)
    _, v1_f5 = nr_div_line(delta_ref, d_ref, 12, s1, F_shift=5)
    R2_f5 = (v1_f5 - 1) >> 1
    _, v2_f5 = nr_div_line(R2_f5, d_ref, 12, s2, F_shift=0)
    U_f5_ref = -(v2_f5 + 1) >> 1
    for cap in (35, 34):
        c = Circ(n_fixed=22, cap=cap)
        X = list(range(22))
        c.tag("NORM")
        NR.st_norm(c, X)
        c.tag("ROOT")
        NR.st_root_exact(c, X, m)
        c.tag("CENTRE")
        NR.st_centre(c, X, m)
        U, held1, held2 = st_div1_div2_f5_direct(c, X, rel1_f5, rel2_f5, m=6, F1=5, a1=12, s1=s1, a2=12, s2=s2)
        live_at_U = c.live
        fwd = list(c.ops)
        c.tag("UNDO")
        c.ops.extend(Circ.mirror_blocks(fwd, c.blocks))
        sim = Sim(len(xs), c.next, seed=88 + cap)
        sim.set_word(X, xs)
        sim.run(fwd)
        U_got = sim.get_word(U, signed=True)
        assert np.array_equal(U_got, U_f5_ref), f"F5_DIRECT cap={cap}: U mismatch! max diff={np.max(np.abs(U_got - U_f5_ref))}"
        sim.run(c.ops, start=len(fwd))
        assert np.array_equal(sim.get_word(X), xs), f"F5_DIRECT cap={cap}: X not restored!"
        for q in range(22, c.next):
            assert not sim.q[q].any(), f"F5_DIRECT cap={cap}: dirty ancilla q{q}"
        assert not sim.sign.any(), f"F5_DIRECT cap={cap}: phase sign error!"
        print(f"F5_DIRECT_R2 LVL1 cap={cap} PASSED ({len(xs)} inputs)! peak={c.peak}q, live_at_U={live_at_U} "
              f"(held1={len(held1)}, held2={len(held2)}, {cap-live_at_U} clean for H1!), "
              f"total_tof={c.toffolis_exp():.1f}, stages={c.stage_counts()}, peaks={c.stage_peaks}", flush=True)


if __name__ == "__main__":
    _self_test()
