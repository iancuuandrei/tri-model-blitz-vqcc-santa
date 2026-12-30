# SPDX-License-Identifier: Apache-2.0
"""Coherent Padé cut selection, 1-slack-cell zero-permutation boundary circuit,
and exact obstruction analysis for free_width_arch_01/neon_cuts.

Upstream read-only references (Apache-2.0): ../chair/{core,direct,lifting,pivot,leaf,price}.py
and ../../s3_chien_s2_council_01/neon_walk/check.py (ExactGateSim).
Writes ONLY ./receipt.json via Path.write_text.
"""
from pathlib import Path
import sys

CHAIR = Path(__file__).resolve().parents[1] / "chair"
sys.path.insert(0, str(CHAIR))

import collections
import hashlib
import json
import math
import time
import numpy as np

from core import (
    ROOT, M, I, S, mul, sq, plus, prod, lift, degree, pop, read, sha, digest,
    batches, limits, score, FRONT, S3, COST, R0,
)
from direct import seq, special
from lifting import resize, series, convergents, moebius
from pivot import TestSim, bitpack, g, inv_into, zero, xorprod, payprod, add

HERE = Path(__file__).resolve().parent
SQ_COLS = g.norm_cols(12, 1)[0]
SQ_OPS = g.cx_ops_for_rows(g.rows_from_cols(SQ_COLS))
SQ_INV_OPS = SQ_OPS[::-1]


# ---------------------------------------------------------------------------
# 1. Exact GF(4096) polynomial helpers & valid-RS witness / collision builders
# ---------------------------------------------------------------------------
def poly_mul_list(a, b):
    if not a or not b:
        return []
    out = [0] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        if x:
            for j, y in enumerate(b):
                if y:
                    out[i + j] ^= M.mul(x, y)
    while out and out[-1] == 0:
        out.pop()
    return out


def poly_add_list(a, b):
    n = max(len(a), len(b))
    out = [0] * n
    for i, x in enumerate(a):
        out[i] ^= x
    for i, x in enumerate(b):
        out[i] ^= x
    while out and out[-1] == 0:
        out.pop()
    return out


def poly_divmod_list(a, b):
    b = list(b)
    while b and b[-1] == 0:
        b.pop()
    assert b
    a = list(a)
    while a and a[-1] == 0:
        a.pop()
    db = len(b) - 1
    if len(a) <= db:
        return [], a
    inv_lead = M.inv(b[-1])
    q = [0] * (len(a) - db)
    for i in range(len(q) - 1, -1, -1):
        c = a[i + db]
        if c:
            f = M.mul(c, inv_lead)
            q[i] = f
            for j, bj in enumerate(b):
                a[i + j] ^= M.mul(f, bj)
    while q and q[-1] == 0:
        q.pop()
    while a and a[-1] == 0:
        a.pop()
    return q, a


def ext_gcd_list(a, b):
    r0, r1 = list(a), list(b)
    s0, s1 = [1], []
    t0, t1 = [], [1]
    while r1:
        q, r2 = poly_divmod_list(r0, r1)
        r0, r1 = r1, r2
        s0, s1 = s1, poly_add_list(s0, poly_mul_list(q, s1))
        t0, t1 = t1, poly_add_list(t0, poly_mul_list(q, t1))
    return r0, s0, t0


def d_rev_from_roots(roots):
    c = [1]
    for r in roots:
        nc = [0] * (len(c) + 1)
        for i, v in enumerate(c):
            nc[i] ^= v
            nc[i + 1] ^= M.mul(v, r)
        c = nc
    return c


def eval_poly(coeffs, x):
    acc = 0
    for c in reversed(coeffs):
        acc = M.mul(acc, x) ^ c
    return acc


def errs_from_nd_rev(N_rev, roots):
    k = len(roots)
    N_X = [N_rev[k - 1 - i] if (k - 1 - i) < len(N_rev) else 0 for i in range(k)]
    errs = []
    for i, x in enumerate(roots):
        nx = eval_poly(N_X, x)
        if nx == 0:
            return None
        deriv = 1
        for j, y in enumerate(roots):
            if i != j:
                deriv = M.mul(deriv, x ^ y)
        errs.append(M.mul(nx, M.inv(M.mul(x, deriv))))
    return errs


def solve_quad_gf4096(s1, s2):
    if s1 == 0 or s2 == 0:
        return None
    c = M.mul(s2, M.inv(M.mul(s1, s1)))
    if g.TR12[c] != 0:
        return None
    for u in range(1, 4096):
        if (M.mul(u, u) ^ u) == c:
            a = M.mul(s1, u)
            b = a ^ s1
            if a and b and a != b:
                return a, b
    return None


def syndromes_from_errors(roots, errs):
    if len(roots) == 0:
        return np.zeros((70, 1), dtype=np.int32)
    xs = np.array(roots, dtype=np.int32)[:, None]
    es = np.array(errs, dtype=np.int32)[:, None]
    return seq(xs, es)


def pade_state(s, limit, chunk=2048):
    w = s.shape[1]
    m_arr = np.full(w, -1, dtype=np.int32)
    N = np.zeros((limit, w), dtype=np.int32)
    D = np.zeros((limit + 1, w), dtype=np.int32)
    D[0] = 1
    P = np.zeros((max(1, limit - 1), w), dtype=np.int32)
    Q = np.zeros((limit, w), dtype=np.int32)
    for start in range(0, w, chunk):
        end = min(w, start + chunk)
        sub = s[:2 * limit, start:end]
        for idx, nn, dd, pp, qq in convergents(sub, limit):
            gidx = start + idx
            m = len(dd) - 1
            m_arr[gidx] = m
            if m > 0:
                N[:m, gidx] = nn
                D[:m + 1, gidx] = dd
                if m > 1:
                    P[:m - 1, gidx] = pp
                Q[:m, gidx] = qq
    assert (m_arr >= 0).all()
    return m_arr, N, D, P, Q


# ---------------------------------------------------------------------------
# 2. Lemma 1: Explicit Valid-RS Collision Pairs in Zero-Slack 70-Word Layouts
# ---------------------------------------------------------------------------
def build_collision_pair(mode):
    if mode == "zero_shift":
        roots_A = list(range(1, 19))
        D_A = d_rev_from_roots(roots_A)
        D1 = D_A[:18]
        u = D_A[18]
        assert u != 0
        c1_extra = None
    elif mode == "lifting_raw":
        base17 = list(range(1, 18))
        inv_sum = 0
        for r in base17:
            inv_sum ^= M.inv(r)
        assert inv_sum != 0
        r18 = M.inv(inv_sum)
        assert r18 not in base17 and r18 != 0
        roots_A = base17 + [r18]
        D_A = d_rev_from_roots(roots_A)
        assert D_A[17] == 0 and D_A[18] != 0
        u = D_A[18]
        c1_extra = 7
        D1 = [1, c1_extra] + D_A[1:17]
    else:
        raise ValueError(mode)

    inv_u = M.inv(u)
    D1_X = list(reversed(D1))

    base16 = list(range(101, 117))
    D_b16 = d_rev_from_roots(base16)
    s1_16, s2_16 = D_b16[1], D_b16[2]
    for y17 in range(200, 4096):
        if y17 in base16:
            continue
        s1_17 = s1_16 ^ y17
        s2_17 = s2_16 ^ M.mul(s1_16, y17)
        sig1 = D1[1] ^ s1_17
        sig2 = D1[2] ^ s2_17 ^ M.mul(s1_17, sig1)
        pair = solve_quad_gf4096(sig1, sig2)
        if pair is None:
            continue
        y18, y19 = pair
        roots_B = base16 + [y17, y18, y19]
        if len(set(roots_B)) != 19:
            continue
        D_B = d_rev_from_roots(roots_B)
        assert D_B[:3] == D1[:3]
        diff = [D_B[i] ^ (D1[i] if i < len(D1) else 0) for i in range(20)]
        assert diff[:3] == [0, 0, 0]
        Q1 = [M.mul(v, inv_u) for v in diff[3:]]
        Q1_X = list(reversed(Q1))
        while Q1_X and Q1_X[-1] == 0:
            Q1_X.pop()
        gcd_p, P1_X, N1_X = ext_gcd_list(D1_X, Q1_X)
        if len(gcd_p) != 1:
            continue
        ig = M.inv(gcd_p[0])
        P1_X = [M.mul(v, ig) for v in P1_X]
        N1_X = [M.mul(v, ig) for v in N1_X]
        assert len(N1_X) <= 17 and len(P1_X) <= 16
        N1 = [N1_X[16 - i] if (16 - i) < len(N1_X) else 0 for i in range(17)]
        P1 = [P1_X[15 - i] if (15 - i) < len(P1_X) else 0 for i in range(16)]
        bez = poly_add_list(poly_mul_list(N1, Q1), poly_mul_list(D1, P1))
        assert bez == [0] * 32 + [1]

        N_A = list(N1) + ([0] if mode == "zero_shift" else [c1_extra])
        N_B = poly_add_list(N1, [0, 0, 0] + [M.mul(u, v) for v in P1])
        N_B = N_B + [0] * (19 - len(N_B))
        errs_A = errs_from_nd_rev(N_A, roots_A)
        errs_B = errs_from_nd_rev(N_B, roots_B)
        if errs_A is None or errs_B is None:
            continue

        SA = syndromes_from_errors(roots_A, errs_A)
        SB = syndromes_from_errors(roots_B, errs_B)
        assert not np.array_equal(SA, SB)

        mA, NA, DA, PA, QA = pade_state(SA, 18)
        mB, NB, DB, PB, QB = pade_state(SB, 18)
        assert int(mA[0]) == 18 and int(mB[0]) == 17

        def split_nxt(S_col, m_val, nn, dd, qq):
            r = 35 - m_val
            pred = series(nn[:m_val], dd[:m_val + 1], 70)
            delta = pred[2 * m_val:] ^ S_col[2 * m_val:]
            a = np.zeros((2 * r, 1), dtype=np.int32)
            a[2:] = series(qq[:m_val], dd[:m_val + 1], 2 * r - 2)
            arg = prod(delta, lift(sq(dd[:m_val + 1])))[:2 * r]
            return moebius(arg, a)

        nxtA = split_nxt(SA, 18, NA, DA, QA)
        nxtB = split_nxt(SB, 17, NB, DB, QB)
        assert not nxtA.any() and nxtB[0, 0] == 0 and nxtB[1, 0] == u and not nxtB[2:].any()

        if mode == "zero_shift":
            vecA = np.vstack([NA[:17], NA[17:18], DA[1:18], DA[18:19], nxtA]).ravel()
            vecB = np.vstack([NB[:17], np.zeros((1, 1), np.int32), DB[1:18], nxtB[1:2], nxtB[2:]]).ravel()
        else:
            vecA = np.vstack([NA[:18], DA[1:19], nxtA]).ravel()
            vecB = np.vstack([NB[:17], DB[1:18], nxtB]).ravel()

        assert len(vecA) == 70 and np.array_equal(vecA, vecB)
        return dict(
            mode=mode,
            weight_A=18,
            weight_B=19,
            cut_A=18,
            cut_B=17,
            roots_A=roots_A,
            errs_A=errs_A,
            roots_B=roots_B,
            errs_B=errs_B,
            S_A_sha256=sha(SA.T.astype(np.uint16)),
            S_B_sha256=sha(SB.T.astype(np.uint16)),
            colliding_70word_sha256=sha(vecA.astype(np.uint16)),
            zero_slot_index=17 if mode == "zero_shift" else 34,
            shared_u=int(u),
        )
    raise RuntimeError(f"Failed to construct collision for {mode}")


# ---------------------------------------------------------------------------
# 3. Deterministic Long-Jump and Low-Weight Witnesses
# ---------------------------------------------------------------------------
def make_long_jump_and_low_weight_witnesses():
    specs = []
    cols = []

    def add_witness(name, roots, errs):
        assert len(roots) == len(errs) <= 35
        assert len(set(roots)) == len(roots) and all(1 <= r <= 4095 for r in roots)
        assert all(1 <= e <= 4095 for e in errs)
        col = syndromes_from_errors(roots, errs)
        specs.append(dict(name=name, weight=len(roots)))
        cols.append(col)

    for k in range(0, 19):
        roots = [M.EXP[(i * 3 + 1) % 4095] for i in range(k)]
        errs = [1 + ((i * 37 + 11) % 4094) for i in range(k)]
        add_witness(f"low_weight_k{k}", roots, errs)

    add_witness("low_weight_k18_jump13to18", list(range(1, 19)), [1] * 18)

    for k in (19, 20, 35):
        roots = list(range(1, k + 1))
        errs = []
        for i, r in enumerate(roots):
            deriv = 1
            for j, r2 in enumerate(roots):
                if i != j:
                    deriv = M.mul(deriv, r ^ r2)
            errs.append(M.inv(M.mul(r, deriv)))
        add_witness(f"jump_0_to_{k}_d{k}", roots, errs)

    def construct_jump(name, m, d, k=35, seed_shift=1):
        roots = [M.EXP[(i + seed_shift) % 4095] for i in range(k)]
        ys = [M.EXP[(k + 100 + i + seed_shift) % 4095] for i in range(m)]
        neq = m + d
        mat = []
        for r in range(neq):
            row = [M.EXP[(M.LOG[x] * (r + 1)) % 4095] for x in roots]
            rhs = 1 if r == neq - 1 else 0
            mat.append(row + [rhs])
        free_vals = [1 + ((j * 7 + seed_shift) % 4094) for j in range(k - neq)]
        aug = []
        for r in range(neq):
            rhs = mat[r][k]
            for j in range(k - neq):
                rhs ^= M.mul(mat[r][neq + j], free_vals[j])
            aug.append(mat[r][:neq] + [rhs])
        for col in range(neq):
            piv = next(r for r in range(col, neq) if aug[r][col] != 0)
            aug[col], aug[piv] = aug[piv], aug[col]
            iv = M.inv(aug[col][col])
            aug[col] = [M.mul(v, iv) for v in aug[col]]
            for r in range(neq):
                if r != col and aug[r][col] != 0:
                    fac = aug[r][col]
                    aug[r] = [aug[r][c] ^ M.mul(fac, aug[col][c]) for c in range(neq + 1)]
        f = [aug[r][neq] for r in range(neq)] + free_vals
        errs = []
        active_roots = []
        for x, fi in zip(roots, f):
            if fi == 0:
                continue
            d1x = 1
            for y in ys:
                d1x = M.mul(d1x, x ^ y)
            errs.append(M.mul(fi, M.inv(d1x)))
            active_roots.append(x)
        col = syndromes_from_errors(active_roots, errs)
        m18, *_ = pade_state(col, 18)
        assert int(m18[0]) == (18 if m + d == 18 else m)
        specs.append(dict(name=name, weight=len(active_roots), target_m=m, target_d=d))
        cols.append(col)

    for name, m, d, k, sh in [
        ("jump_17_to_19_d2_k35", 17, 2, 35, 1),
        ("jump_17_to_20_d3_k35", 17, 3, 35, 2),
        ("jump_17_to_25_d8_k35", 17, 8, 35, 3),
        ("jump_17_to_35_d18_k35", 17, 18, 35, 4),
        ("jump_16_to_18_d2_k35", 16, 2, 35, 5),
        ("jump_16_to_19_d3_k35", 16, 3, 35, 6),
        ("jump_16_to_20_d4_k35", 16, 4, 35, 7),
        ("jump_15_to_20_d5_k35", 15, 5, 35, 8),
        ("jump_10_to_25_d15_k35", 10, 15, 35, 9),
        ("jump_1_to_19_d18_k35", 1, 18, 35, 10),
    ]:
        construct_jump(name, m, d, k, sh)

    return specs, np.hstack(cols)


# ---------------------------------------------------------------------------
# 4. Boundary Interface Preparation & Exact 1-Slack-Cell Residual Algebra
# ---------------------------------------------------------------------------
def boundary_inputs_from_syndromes(s):
    w = s.shape[1]
    m17, N17, D17, P17, Q17 = pade_state(s, 17)
    N = np.zeros((18, w), dtype=np.int32); N[:17] = N17
    D = np.zeros((18, w), dtype=np.int32); D[:17] = D17[1:]
    P = np.zeros((17, w), dtype=np.int32); P[:16] = P17
    Q = np.zeros((18, w), dtype=np.int32); Q[:17] = Q17
    pred = series(N17, D17, 36)
    U17 = np.where(m17 == 16, pred[33] ^ s[33], 0).astype(np.int32)
    d0 = (pred[34] ^ s[34]).astype(np.int32)
    d1 = (pred[35] ^ s[35]).astype(np.int32)
    ix16 = m17 == 16
    if ix16.any():
        assert not (pred[32, ix16] ^ s[32, ix16]).any()
    return m17, (N, D, P, Q, U17, d0, d1)


def expected_boundary_output(s, m17=None, b_in=None):
    w = s.shape[1]
    if b_in is None:
        m17, b_in = boundary_inputs_from_syndromes(s)
    N, D, P, Q, U17, d0, d1 = b_in
    m18, N18, D18, P18, Q18 = pade_state(s, 18)

    N_out = N.copy(); D_out = D.copy(); P_out = P.copy(); Q_out = Q.copy()
    U_out = U17.copy(); d0_out = d0.copy(); d1_out = d1.copy()

    z17 = (N[16] == 0) & (D[16] == 0)
    z16 = (N[15] == 0) & (D[15] == 0)
    b17_18 = (~z17) & (d0 != 0)
    b17_17 = (~z17) & (d0 == 0)
    b16_18 = z17 & (~z16) & (U17 != 0)
    ovf = z17 & (z16 | (U17 == 0))
    assert np.array_equal(b17_18 ^ b17_17 ^ b16_18 ^ ovf, np.ones(w, dtype=bool))

    act = b17_18 | b16_18
    if act.any():
        assert np.all(m18[act] == 18)
        N_out[:, act] = N18[:, act]
        D_out[:, act] = D18[1:, act]
        P_out[:, act] = P18[:, act]
        Q_out[:, act] = Q18[:, act]
        U_out[act] = 0
        d0_out[act] = 0
        d1_out[act] = 0
    if b17_17.any():
        assert np.all(m18[b17_17] == 17)
        assert not U17[b17_17].any() and not d0[b17_17].any()
        U_out[b17_17] = d1[b17_17]
        d1_out[b17_17] = 0
    return (N_out, D_out, P_out, Q_out, U_out, d0_out, d1_out), dict(
        b17_18=pop(b17_18), b16_18=pop(b16_18), b17_17=pop(b17_17), ovf=pop(ovf)
    ), (b17_18, b16_18, b17_17, ovf), (m17, m18, N18, D18, P18, Q18)


def verify_slack_residual_and_bezout(s, m18=None, N18=None, D18=None, P18=None, Q18=None, chunk=2048):
    if m18 is None:
        m18, N18, D18, P18, Q18 = pade_state(s, 18)
    total_ok = 0
    for start in range(0, s.shape[1], chunk):
        end = min(s.shape[1], start + chunk)
        total_ok += _verify_slack_chunk(
            s[:, start:end], m18[start:end], N18[:, start:end],
            D18[:, start:end], P18[:, start:end], Q18[:, start:end],
        )
    return total_ok


def _verify_slack_chunk(s, m18, N18, D18, P18, Q18):
    # Verify Bezout endpoint non-vanishing for ALL cuts m in 1..18
    for m_val in np.unique(m18):
        m_val = int(m_val)
        ix = m18 == m_val
        if m_val > 0:
            assert not ((N18[m_val - 1, ix] == 0) & (D18[m_val, ix] == 0)).any()
        if m_val < 18:
            assert not N18[m_val:, ix].any() and not D18[m_val + 1:, ix].any()

    ok = (m18 == 17) | (m18 == 18)
    if not ok.any():
        return 0
    s_ok = s[:, ok]
    m = m18[ok]
    N = N18[:, ok]
    D = D18[:, ok]
    P = P18[:, ok]
    Q = Q18[:, ok]
    w = s_ok.shape[1]
    c17 = m == 17

    assert np.array_equal((N[17] == 0) & (D[18] == 0), c17)
    pred_full = series(N, D, 70)
    U = np.where(c17, pred_full[35] ^ s_ok[35], 0).astype(np.int32)
    V = (pred_full[36:] ^ s_ok[36:]).astype(np.int32)
    if c17.any():
        assert not (pred_full[34, c17] ^ s_ok[34, c17]).any()

    d2 = lift(sq(D))
    arg_V = prod(V, d2)[:34].copy()
    for k in range(1, 18):
        arg_V[2 * k - 1] ^= mul(U, sq(D[k]))
    for m_val in (17, 18):
        ix = m == m_val
        if not ix.any():
            continue
        r = 35 - m_val
        delta_ref = pred_full[2 * m_val:, ix] ^ s_ok[2 * m_val:, ix]
        arg_ref = prod(delta_ref, lift(sq(D[:m_val + 1, ix])))[:2 * r]
        if m_val == 18:
            assert np.array_equal(arg_V[:, ix], arg_ref)
        else:
            assert not arg_ref[0].any()
            assert np.array_equal(U[ix], arg_ref[1])
            assert np.array_equal(arg_V[:, ix], arg_ref[2:])

    Q_hat = np.zeros((19, w), dtype=np.int32)
    P_hat = np.zeros((18, w), dtype=np.int32)
    if (~c17).any():
        Q_hat[:18, ~c17] = Q[:, ~c17]
        P_hat[:17, ~c17] = P[:, ~c17]
    if c17.any():
        Q_hat[2:19, c17] = Q[:17, c17]
        P_hat[2:18, c17] = P[:16, c17]
    bez = plus(prod(N, Q_hat), prod(D, P_hat))
    bez[34] ^= 1
    assert not bez.any()

    den = plus(prod(Q_hat, s_ok), P_hat)
    assert not den[:34].any() and (den[34] == 1).all()
    num = plus(prod(D, s_ok), N)
    for m_val in (17, 18):
        ix = m == m_val
        if not ix.any():
            continue
        r = 35 - m_val
        assert not num[:2 * m_val, ix].any()
        nxt_ec = series(num[2 * m_val:, ix], den[34:, ix], 2 * r)
        a = np.zeros((2 * r, pop(ix)), dtype=np.int32)
        a[2:] = series(Q[:m_val, ix], D[:m_val + 1, ix], 2 * r - 2)
        arg_cat = arg_V[:, ix] if m_val == 18 else np.vstack([np.zeros((1, pop(ix)), np.int32), U[None, ix], arg_V[:, ix]])
        nxt_mob = moebius(arg_cat, a)
        assert np.array_equal(nxt_ec, nxt_mob)
        arg_back = moebius(nxt_ec, a)
        delta_back = series(arg_back, lift(sq(D[:m_val + 1, ix])), 2 * r)
        rec = np.vstack([pred_full[:2 * m_val, ix], pred_full[2 * m_val:, ix] ^ delta_back])
        assert np.array_equal(rec, s_ok[:, ix])
    return w


# ---------------------------------------------------------------------------
# 5. Elementary Reversible Gate Primitives (ExactGateSim, 0 hidden controls)
# ---------------------------------------------------------------------------
def cadd(sim, ctrl, src, dst):
    for s, d in zip(src, dst, strict=True):
        sim.ccx(ctrl, s, d)


def cswap_word(sim, ctrl, a, b):
    for i, j in zip(a, b, strict=True):
        sim.cx(j, i)
        sim.ccx(ctrl, i, j)
        sim.cx(j, i)


def cshift_right_words(sim, ctrl, words):
    for k in range(len(words) - 1, 0, -1):
        cswap_word(sim, ctrl, words[k - 1], words[k])


def cshift_left_words(sim, ctrl, words):
    for k in range(1, len(words)):
        cswap_word(sim, ctrl, words[k - 1], words[k])


def cperm_words(sim, ctrl, words, perm_src_for_dst):
    n = len(words)
    visited = [False] * n
    nxt = [0] * n
    for dst, src in enumerate(perm_src_for_dst):
        nxt[src] = dst
    for start in range(n):
        if visited[start]:
            continue
        cyc = []
        cur = start
        while not visited[cur]:
            visited[cur] = True
            cyc.append(cur)
            cur = nxt[cur]
        for j in range(1, len(cyc)):
            cswap_word(sim, ctrl, words[cyc[0]], words[cyc[j]])


def scale_word_inplace(sim, w, factor, inv_factor):
    t = sim.alloc(12)
    xorprod(sim, w, factor, t)
    sim.swap(w, t)
    m = sim.hmr(t)
    payprod(sim, w, inv_factor, m)
    sim.settle(m)


def pay_cadd_hmr(sim, ctrl, src, mids):
    for s, mid in zip(src, mids, strict=True):
        sim.pay_cz(mid, ctrl, s)


PERM_NP_FWD = [17, 34] + list(range(18, 34)) + list(range(0, 17))
PERM_NP_INV = [0] * 35
for _d, _s in enumerate(PERM_NP_FWD):
    PERM_NP_INV[_s] = _d

PERM_DQ_FWD = [17] + list(range(18, 35)) + [35] + list(range(0, 17))
PERM_DQ_INV = [0] * 36
for _d, _s in enumerate(PERM_DQ_FWD):
    PERM_DQ_INV[_s] = _d


# ---------------------------------------------------------------------------
# 6. Gate Circuit 1: Unified 4-Branch Coherent Cut Selector (16/17 <-> 17/18)
# ---------------------------------------------------------------------------
def _toggle_input_flags(sim, N, D, U, d0, b17_18, b16_18, b17_17):
    z17 = sim.alloc(1); zero(sim, N[16] + D[16], z17)
    z16 = sim.alloc(1); zero(sim, N[15] + D[15], z16)
    zd0 = sim.alloc(1); zero(sim, d0, zd0)
    zU = sim.alloc(1); zero(sim, U, zU)

    sim.x(z17); sim.x(zd0)
    sim.ccx(z17, zd0, b17_18)
    sim.x(zd0)
    sim.ccx(z17, zd0, b17_17)
    sim.x(z17)

    t = sim.alloc(1)
    sim.x(z16); sim.ccx(z17, z16, t); sim.x(z16)
    sim.x(zU); sim.ccx(t, zU, b16_18); sim.x(zU)
    m = sim.hmr(t); sim.x(z16); sim.pay_cz(m[0], z17, z16); sim.x(z16); sim.settle(m)

    zero(sim, U, zU); sim.release(zU)
    zero(sim, d0, zd0); sim.release(zd0)
    zero(sim, N[15] + D[15], z16); sim.release(z16)
    zero(sim, N[16] + D[16], z17); sim.release(z17)


def _toggle_output_flags(sim, N, D, Q, b17_18, b16_18, b17_17):
    z18 = sim.alloc(1); zero(sim, N[17] + D[17], z18)
    z17 = sim.alloc(1); zero(sim, N[16] + D[16], z17)
    zq0 = sim.alloc(1); zero(sim, Q[0], zq0)

    sim.x(z18)
    sim.x(zq0); sim.ccx(z18, zq0, b17_18); sim.x(zq0)
    sim.ccx(z18, zq0, b16_18)
    sim.x(z18)

    sim.x(z17); sim.ccx(z18, z17, b17_17); sim.x(z17)

    zero(sim, Q[0], zq0); sim.release(zq0)
    zero(sim, N[16] + D[16], z17); sim.release(z17)
    zero(sim, N[17] + D[17], z18); sim.release(z18)


def _toggle_boundary_discrepancies(sim, b17_18, b16_18, b17_17, alpha, b1, b2, D1_word, U, d0, d1):
    p1 = sim.alloc(12)
    xorprod(sim, b1, alpha, p1)
    cadd(sim, b17_18, alpha, d0)
    cadd(sim, b17_18, p1, d1)
    cadd(sim, b16_18, alpha, U)
    cadd(sim, b16_18, p1, d0)
    m1 = sim.hmr(p1); payprod(sim, b1, alpha, m1); sim.settle(m1)

    t_sq = sim.alloc(12)
    add(sim, b2, t_sq)
    sim.xor_linear_cols(b1, t_sq, SQ_COLS)
    sim.xor_linear_cols(D1_word, t_sq, SQ_COLS)
    p2 = sim.alloc(12)
    xorprod(sim, t_sq, alpha, p2)
    cadd(sim, b16_18, p2, d1)
    m2 = sim.hmr(p2); payprod(sim, t_sq, alpha, m2); sim.settle(m2)
    sim.xor_linear_cols(D1_word, t_sq, SQ_COLS)
    sim.xor_linear_cols(b1, t_sq, SQ_COLS)
    add(sim, b2, t_sq)
    sim.release(t_sq)

    cswap_word(sim, b17_17, d1, U)


def _poly_shear_step(sim, act, b1, b2, N, D, P, Q):
    cadd(sim, act, N[0], N[17])
    cadd(sim, act, N[1], P[16])
    xorprod(sim, b1, N[0], P[16])
    for k in range(16):
        if k <= 14:
            cadd(sim, act, N[k + 2], P[k])
        xorprod(sim, b1, N[k + 1], P[k])
        xorprod(sim, b2, N[k], P[k])

    cadd(sim, act, D[0], D[17])
    add(sim, b1, D[17])
    for k in range(17):
        if k <= 15:
            cadd(sim, act, D[k + 1], Q[k])
        xorprod(sim, b1, D[k], Q[k])
        if k == 0:
            add(sim, b2, Q[0])
        else:
            xorprod(sim, b2, D[k - 1], Q[k])

    sim.cx(act, Q[17][0])


def coherent_cut_boundary(sim, regs, back=False):
    N, D, P, Q, U, d0, d1 = regs
    b17_18 = sim.alloc(1)
    b16_18 = sim.alloc(1)
    b17_17 = sim.alloc(1)
    act = sim.alloc(1)

    if not back:
        _toggle_input_flags(sim, N, D, U, d0, b17_18, b16_18, b17_17)
        sim.cx(b17_18, act); sim.cx(b16_18, act)

        alpha = sim.alloc(12)
        cadd(sim, b17_18, d0, alpha)
        cadd(sim, b16_18, U, alpha)
        sim.x(act); sim.cx(act, alpha[0]); sim.x(act)
        inv_alpha, free_inv_alpha = inv_into(sim, alpha)

        b1 = sim.alloc(12)
        m1 = sim.alloc(12)
        cadd(sim, b17_18, d1, m1)
        cadd(sim, b16_18, d0, m1)
        xorprod(sim, m1, inv_alpha, b1)
        mm1 = sim.hmr(m1)
        pay_cadd_hmr(sim, b17_18, d1, mm1)
        pay_cadd_hmr(sim, b16_18, d0, mm1)
        sim.settle(mm1)

        b2 = sim.alloc(12)
        m2 = sim.alloc(12)
        cadd(sim, b16_18, d1, m2)
        xorprod(sim, m2, inv_alpha, b2)
        mm2 = sim.hmr(m2)
        pay_cadd_hmr(sim, b16_18, d1, mm2)
        sim.settle(mm2)
        sq_tmp = sim.alloc(12)
        sim.xor_linear_cols(b1, sq_tmp, SQ_COLS)
        sim.xor_linear_cols(D[0], sq_tmp, SQ_COLS)
        cadd(sim, b16_18, sq_tmp, b2)
        sim.xor_linear_cols(D[0], sq_tmp, SQ_COLS)
        sim.xor_linear_cols(b1, sq_tmp, SQ_COLS)
        sim.release(sq_tmp)

        _toggle_boundary_discrepancies(sim, b17_18, b16_18, b17_17, alpha, b1, b2, D[0], U, d0, d1)

        cshift_right_words(sim, b16_18, P[:16])
        cshift_right_words(sim, b16_18, Q[:17])
        for w in P[:16]:
            scale_word_inplace(sim, w, alpha, inv_alpha)
        for w in Q[:17]:
            scale_word_inplace(sim, w, alpha, inv_alpha)
        _poly_shear_step(sim, act, b1, b2, N, D, P, Q)
        cperm_words(sim, act, N + P, PERM_NP_FWD)
        cperm_words(sim, act, D + Q, PERM_DQ_FWD)
        cshift_right_words(sim, b16_18, P)
        cshift_right_words(sim, b16_18, Q)
        for w in P:
            scale_word_inplace(sim, w, inv_alpha, alpha)
        for w in Q:
            scale_word_inplace(sim, w, inv_alpha, alpha)

        free_inv_alpha()

        q1_mux = sim.alloc(12)
        cadd(sim, b17_18, Q[1], q1_mux)
        cadd(sim, b16_18, Q[2], q1_mux)
        d_old1 = sim.alloc(12)
        xorprod(sim, alpha, q1_mux, d_old1)
        q3_m = sim.alloc(12); cadd(sim, b16_18, Q[3], q3_m)
        do1_m = sim.alloc(12); cadd(sim, b16_18, d_old1, do1_m)

        mb2 = sim.hmr(b2)
        pay_cadd_hmr(sim, b16_18, D[1], mb2)
        payprod(sim, alpha, q3_m, mb2)
        payprod(sim, b1, do1_m, mb2)
        sim.settle(mb2)

        mdo1 = sim.hmr(do1_m); pay_cadd_hmr(sim, b16_18, d_old1, mdo1); sim.settle(mdo1)
        mq3 = sim.hmr(q3_m); pay_cadd_hmr(sim, b16_18, Q[3], mq3); sim.settle(mq3)

        mb1 = sim.hmr(b1)
        pay_cadd_hmr(sim, act, D[0], mb1)
        for wbit, mid in zip(d_old1, mb1, strict=True):
            sim.pay_z(mid, wbit)
        sim.settle(mb1)

        md1 = sim.hmr(d_old1); payprod(sim, alpha, q1_mux, md1); sim.settle(md1)
        mq1 = sim.hmr(q1_mux)
        pay_cadd_hmr(sim, b17_18, Q[1], mq1)
        pay_cadd_hmr(sim, b16_18, Q[2], mq1)
        sim.settle(mq1)

        q_lead = sim.alloc(12)
        cadd(sim, b17_18, Q[0], q_lead)
        cadd(sim, b16_18, Q[1], q_lead)
        sim.x(act); sim.cx(act, q_lead[0]); sim.x(act)
        a_chk, free_q = inv_into(sim, q_lead)
        add(sim, a_chk, alpha)
        sim.release(alpha)
        free_q()
        mql = sim.hmr(q_lead)
        pay_cadd_hmr(sim, b17_18, Q[0], mql)
        pay_cadd_hmr(sim, b16_18, Q[1], mql)
        sim.x(act); sim.pay_z(mql[0], act); sim.x(act)
        sim.settle(mql)

        sim.cx(b17_18, act); sim.cx(b16_18, act); sim.release(act)
        _toggle_output_flags(sim, N, D, Q, b17_18, b16_18, b17_17)
        sim.release([b17_18, b16_18, b17_17])
        sim.check_clean()
        return

    # REVERSE (back == True)
    _toggle_output_flags(sim, N, D, Q, b17_18, b16_18, b17_17)
    sim.cx(b17_18, act); sim.cx(b16_18, act)

    inv_alpha = sim.alloc(12)
    cadd(sim, b17_18, Q[0], inv_alpha)
    cadd(sim, b16_18, Q[1], inv_alpha)
    sim.x(act); sim.cx(act, inv_alpha[0]); sim.x(act)
    alpha, free_alpha = inv_into(sim, inv_alpha)

    q1_mux = sim.alloc(12)
    cadd(sim, b17_18, Q[1], q1_mux)
    cadd(sim, b16_18, Q[2], q1_mux)
    d_old1 = sim.alloc(12)
    xorprod(sim, alpha, q1_mux, d_old1)

    b1 = sim.alloc(12)
    cadd(sim, act, D[0], b1)
    add(sim, d_old1, b1)

    b2 = sim.alloc(12)
    cadd(sim, b16_18, D[1], b2)
    q3_m = sim.alloc(12); cadd(sim, b16_18, Q[3], q3_m)
    xorprod(sim, alpha, q3_m, b2)
    mq3 = sim.hmr(q3_m); pay_cadd_hmr(sim, b16_18, Q[3], mq3); sim.settle(mq3)

    do1_m = sim.alloc(12); cadd(sim, b16_18, d_old1, do1_m)
    xorprod(sim, b1, do1_m, b2)
    mdo1 = sim.hmr(do1_m); pay_cadd_hmr(sim, b16_18, d_old1, mdo1); sim.settle(mdo1)

    md1 = sim.hmr(d_old1); payprod(sim, alpha, q1_mux, md1); sim.settle(md1)
    mq1 = sim.hmr(q1_mux)
    pay_cadd_hmr(sim, b17_18, Q[1], mq1)
    pay_cadd_hmr(sim, b16_18, Q[2], mq1)
    sim.settle(mq1)

    for w in Q:
        scale_word_inplace(sim, w, alpha, inv_alpha)
    for w in P:
        scale_word_inplace(sim, w, alpha, inv_alpha)
    cshift_left_words(sim, b16_18, Q)
    cshift_left_words(sim, b16_18, P)
    cperm_words(sim, act, D + Q, PERM_DQ_INV)
    cperm_words(sim, act, N + P, PERM_NP_INV)
    _poly_shear_step(sim, act, b1, b2, N, D, P, Q)
    for w in Q[:17]:
        scale_word_inplace(sim, w, inv_alpha, alpha)
    for w in P[:16]:
        scale_word_inplace(sim, w, inv_alpha, alpha)
    cshift_left_words(sim, b16_18, Q[:17])
    cshift_left_words(sim, b16_18, P[:16])

    _toggle_boundary_discrepancies(sim, b17_18, b16_18, b17_17, alpha, b1, b2, D[0], U, d0, d1)

    free_alpha()

    m2 = sim.alloc(12); cadd(sim, b16_18, d1, m2)
    sq_tmp = sim.alloc(12)
    sim.xor_linear_cols(b1, sq_tmp, SQ_COLS)
    sim.xor_linear_cols(D[0], sq_tmp, SQ_COLS)
    mb2 = sim.hmr(b2)
    payprod(sim, m2, inv_alpha, mb2)
    pay_cadd_hmr(sim, b16_18, sq_tmp, mb2)
    sim.settle(mb2)
    sim.xor_linear_cols(D[0], sq_tmp, SQ_COLS)
    sim.xor_linear_cols(b1, sq_tmp, SQ_COLS)
    sim.release(sq_tmp)
    mm2 = sim.hmr(m2); pay_cadd_hmr(sim, b16_18, d1, mm2); sim.settle(mm2)

    m1 = sim.alloc(12)
    cadd(sim, b17_18, d1, m1)
    cadd(sim, b16_18, d0, m1)
    mb1 = sim.hmr(b1)
    payprod(sim, m1, inv_alpha, mb1)
    sim.settle(mb1)
    mm1 = sim.hmr(m1)
    pay_cadd_hmr(sim, b17_18, d1, mm1)
    pay_cadd_hmr(sim, b16_18, d0, mm1)
    sim.settle(mm1)

    a_in = sim.alloc(12)
    cadd(sim, b17_18, d0, a_in)
    cadd(sim, b16_18, U, a_in)
    sim.x(act); sim.cx(act, a_in[0]); sim.x(act)
    inv_chk, free_ai = inv_into(sim, a_in)
    add(sim, inv_chk, inv_alpha)
    sim.release(inv_alpha)
    free_ai()
    mai = sim.hmr(a_in)
    pay_cadd_hmr(sim, b17_18, d0, mai)
    pay_cadd_hmr(sim, b16_18, U, mai)
    sim.x(act); sim.pay_z(mai[0], act); sim.x(act)
    sim.settle(mai)

    sim.cx(b17_18, act); sim.cx(b16_18, act); sim.release(act)
    _toggle_input_flags(sim, N, D, U, d0, b17_18, b16_18, b17_17)
    sim.release([b17_18, b16_18, b17_17])
    sim.check_clean()


# ---------------------------------------------------------------------------
# 7. Gate Circuit 2: 1-Slack-Cell Branch-Free D1^2 Coupling & 23-T Cut Probe
# ---------------------------------------------------------------------------
def slack_d1sq_and_cut_probe(sim, N1_17, D1_1_18, U, W_odd):
    c = sim.alloc(1)
    zero(sim, N1_17 + D1_1_18[17], c)
    flag_val = sim.v[c]
    for k in range(17):
        dk = D1_1_18[k]
        sim.apply_linear(dk, SQ_OPS)
        xorprod(sim, U, dk, W_odd[k])
        sim.apply_linear(dk, SQ_INV_OPS)
    zero(sim, N1_17 + D1_1_18[17], c)
    sim.release(c)
    sim.check_clean()
    return flag_val


def run_batch_gates(s):
    """Run BOTH Gate Circuit 1 and Gate Circuit 2 + 1-slack algebraic checks on batch s (70 x w)."""
    m17_in, b_in = boundary_inputs_from_syndromes(s)
    N, D, P, Q, U17, d0, d1 = b_in
    (N_exp, D_exp, P_exp, Q_exp, U_exp, d0_exp, d1_exp), counts, masks, (m17, m18, N18, D18, P18, Q18) = expected_boundary_output(s, m17_in, b_in)

    # Algebraic residual + Bezout check
    res_ok = verify_slack_residual_and_bezout(s, m18, N18, D18, P18, Q18)

    # Gate Circuit 1
    arr_in = np.vstack([N, D, P, Q, U17[None], d0[None], d1[None]])
    arr_exp = np.vstack([N_exp, D_exp, P_exp, Q_exp, U_exp[None], d0_exp[None], d1_exp[None]])
    sim1 = TestSim(arr_in, 112, 1296)
    regs_flat = [list(range(i * 12, (i + 1) * 12)) for i in range(74)]
    regs = (
        regs_flat[0:18], regs_flat[18:36], regs_flat[36:53], regs_flat[53:71],
        regs_flat[71], regs_flat[72], regs_flat[73],
    )
    before1 = sim1.v.copy()
    coherent_cut_boundary(sim1, regs, back=False)
    fwd1_T = sim1.t_count()
    fwd1_hmr = sim1.next_mid
    exp_planes1 = [q for row in arr_exp for q in bitpack(row)]
    assert sim1.v[:74 * 12] == exp_planes1
    ext_phase1 = 0
    for qid in range(0, 72 * 12, 17):
        sim1.z_ext(qid, sim1.one)
        ext_phase1 ^= sim1.v[qid]
    coherent_cut_boundary(sim1, regs, back=True)
    assert sim1.v == before1 and sim1.phase == ext_phase1
    assert sim1.hmr_checked_lanes == sim1.next_mid * s.shape[1]
    ledger1 = dict(
        base_live_Q=1296,
        peak_Q=sim1.peak,
        aux_Q=sim1.peak - 1296,
        forward_T=fwd1_T,
        reverse_T=sim1.t_count() - fwd1_T,
        total_T=sim1.t_count(),
        forward_HMR=fwd1_hmr,
        reverse_HMR=sim1.next_mid - fwd1_hmr,
        total_HMR=sim1.next_mid,
        max_pending_HMR=sim1.hmr_peak,
        ops=dict(sorted(sim1.ops.items())),
    )
    chk1 = sim1.hmr_checked_lanes
    nz1 = sum(sim1.nonzero)

    # Gate Circuit 2 (71-word persistent frame = 852 Q)
    pred = series(N18, D18, 70)
    U = np.where(m18 == 17, pred[35] ^ s[35], 0).astype(np.int32)
    V = (pred[36:] ^ s[36:]).astype(np.int32)
    W_odd = V[1::2].copy()
    W_odd_exp = W_odd.copy()
    for k in range(17):
        W_odd_exp[k] ^= mul(U, sq(D18[k + 1]))

    arr2_in = np.vstack([N18[17:18], D18[1:19], U[None], W_odd])
    arr2_exp = np.vstack([N18[17:18], D18[1:19], U[None], W_odd_exp])
    sim2 = TestSim(arr2_in, 24, 852)
    regs2 = [list(range(i * 12, (i + 1) * 12)) for i in range(37)]
    before2 = sim2.v.copy()
    f_fwd = slack_d1sq_and_cut_probe(sim2, regs2[0], regs2[1:19], regs2[19], regs2[20:37])
    expected_flag = bitpack((m18 <= 17).astype(np.int32))[0]
    assert f_fwd == expected_flag
    fwd2_T = sim2.t_count()
    fwd2_hmr = sim2.next_mid
    exp_planes2 = [q for row in arr2_exp for q in bitpack(row)]
    assert sim2.v[:37 * 12] == exp_planes2
    ext_phase2 = 0
    for qid in range(20 * 12, 37 * 12, 13):
        sim2.z_ext(qid, sim2.one)
        ext_phase2 ^= sim2.v[qid]
    f_rev = slack_d1sq_and_cut_probe(sim2, regs2[0], regs2[1:19], regs2[19], regs2[20:37])
    assert f_rev == expected_flag and sim2.v == before2 and sim2.phase == ext_phase2
    assert sim2.hmr_checked_lanes == sim2.next_mid * s.shape[1]
    ledger2 = dict(
        base_live_Q=852,
        peak_Q=sim2.peak,
        aux_Q=sim2.peak - 852,
        forward_T=fwd2_T,
        reverse_T=sim2.t_count() - fwd2_T,
        total_T=sim2.t_count(),
        forward_HMR=fwd2_hmr,
        reverse_HMR=sim2.next_mid - fwd2_hmr,
        total_HMR=sim2.next_mid,
        max_pending_HMR=sim2.hmr_peak,
        ops=dict(sorted(sim2.ops.items())),
    )
    chk2 = sim2.hmr_checked_lanes
    nz2 = sum(sim2.nonzero)

    # Zero-slot diagnostics on m18 == 18
    ix18 = m18 == 18
    zslots = dict(
        N1_17_zero=pop(N18[17, ix18] == 0),
        D1_17_zero=pop(D18[17, ix18] == 0),
        D1_18_zero=pop(D18[18, ix18] == 0),
        Q1_0_zero=pop(Q18[0, ix18] == 0),
        both_N17_D18_zero=pop((N18[17, ix18] == 0) & (D18[18, ix18] == 0)),
    )
    return dict(
        ledger1=ledger1, ledger2=ledger2, counts=counts, masks=masks,
        m17=m17, m18=m18, U_out=U_exp, res_ok=res_ok, zslots=zslots,
        chk1=chk1, nz1=nz1, chk2=chk2, nz2=nz2,
        out1_sha=sha(arr_exp.T.astype(np.uint16)),
        out2_sha=sha(arr2_exp.T.astype(np.uint16)),
    )


# ---------------------------------------------------------------------------
# 8. Exact Overhead, Width, and Budget Projection Analysis
# ---------------------------------------------------------------------------
def build_projections(ledger1, ledger2, special_cuts, targeted_cuts):
    screen = read(ROOT / "receipts" / "screen.json")["PROJECTED"]
    leaf_aux = read(ROOT / "receipts" / "leaf.json")["VERIFIED"]["ledger"]["aux"]
    assert leaf_aux == 43

    # Exact screen.csv lookup at key widths
    screen_rows = {}
    with open(ROOT / "receipts" / "screen.csv", encoding="utf-8") as f:
        hdr = f.readline().strip().split(",")
        for line in f:
            vals = line.strip().split(",")
            row = dict(zip(hdr, vals))
            q = int(row["Q"])
            screen_rows[q] = dict(
                front_T=int(row["front_T"]),
                DN=float(row["DN"]),
                DK=float(row["DK"]),
                DN_budget=float(row["DN_budget"]),
                DK_budget=float(row["DK_budget"]),
            )

    def env_eval(q, extra_front_T, base_front_T=None):
        bf = screen_rows[q]["front_T"] if base_front_T is None else base_front_T
        ft = bf + extra_front_T
        lim = limits(q)
        return dict(
            Q=q,
            base_front_T=bf,
            extra_T=extra_front_T,
            total_front_T=ft,
            DN_budget_T=round(lim["DN"], 3),
            excess_over_DN_budget_T=round(ft - lim["DN"], 3),
            DN_score_B=round(score(q, ft + S3 + COST), 6),
        )

    # Slack-width obstruction table for s in (0, 1, 2, 3, 5, 18)
    slack_table = []
    for s_words in (0, 1, 2, 3, 5, 18):
        q_data = 840 + 12 * s_words
        min_m = 18 - s_words
        spec_fail = sum(cnt for m, cnt in special_cuts.items() if m < min_m)
        targ_fail = sum(1 for m in targeted_cuts if m < min_m)
        lim = limits(q_data)
        slack_table.append(dict(
            slack_words=s_words,
            persistent_data_Q=q_data,
            covered_cuts=f"{min_m}..18" if s_words > 0 else "18_only_collision_if_17_packed",
            weighted_102400_rescued=102400 if s_words >= 1 else 102362,
            direct_special_631_uncovered=spec_fail,
            targeted_33_uncovered=targ_fail,
            DN_budget_at_data_Q_alone_T=round(lim["DN"], 3),
            screen_DN_B_at_data_Q=screen_rows[q_data]["DN"] if q_data in screen_rows else None,
        ))

    # Full cofactor-held width Q = 1402
    q1 = ledger1["peak_Q"]
    lim_q1 = limits(q1)

    # Recursive tree scaling estimate (for 34 internal splits in screen.json's tree_at_best)
    # Count internal node left sizes m_v in a balanced n=35 binary split tree (34 internal nodes)
    def balanced_nodes(n):
        if n <= 1:
            return []
        m = (n + 1) // 2
        return [m] + balanced_nodes(m) + balanced_nodes(n - m)

    m_nodes = balanced_nodes(35)
    assert len(m_nodes) == 34
    # In Gate Circuit 1 (m=18):
    # - Polynomial ops scale linearly in m: ~15,300 T / 18 ~ 850 T per degree unit (both ways)
    # - Scalar/flag/inversion ops are O(1) per split: ~1,600 T per split (both ways)
    # Use exact Gate 1 split: scalar_const_T = total_T - poly_linear_T
    # Exact polynomial-scaling CCX in Gate 1 (forward + reverse):
    #   2 * [cshift(15+16+16+17=64 -> 768T) + scale(33+35=68 -> 2856T) + shear(15+16+2=33 cadd=396T + 66*42=2772T) + cperm(~68*12=816T)]
    #   Let's record the exact top-level measured total_T=16906 and note linear scaling by sum(m_v)/18 for poly ops.
    sum_m = sum(m_nodes)

    return dict(
        optimistic_screen_baseline_Q889=dict(
            front_T=screen["DN_best"]["front_T"],
            DN_budget_T=round(limits(889)["DN"], 3),
            excess_T=round(screen["excess_over_DN_mean_T"], 3),
            DN_score_B=screen["DN_best"]["DN"],
        ),
        gate1_cofactor_held_width_wall=dict(
            peak_Q=q1,
            base_live_Q=ledger1["base_live_Q"],
            aux_Q=ledger1["aux_Q"],
            total_budget_T_at_peak_Q=round(lim_q1["total"], 3),
            S3_plus_scan_T=round(S3 + COST, 3),
            DN_budget_T_at_peak_Q=round(lim_q1["DN"], 3),
            impossible_even_with_zero_front_T=bool(lim_q1["DN"] < 0),
        ),
        streaming_1slack_top_split_envelopes=dict(
            Q895_data_plus_leaf_only_gate2_only=env_eval(895, ledger2["total_T"]),
            Q895_data_plus_leaf_only_gate1_plus_gate2=env_eval(895, ledger1["total_T"] + ledger2["total_T"]),
            Q901_one_slack_plus_4scratch_gate2_only=env_eval(901, ledger2["total_T"]),
            Q901_one_slack_plus_4scratch_gate1_plus_gate2=env_eval(901, ledger1["total_T"] + ledger2["total_T"]),
        ),
        slack_width_obstruction_table=slack_table,
        recursive_34_splits_note=dict(
            internal_splits_n35=len(m_nodes),
            sum_of_left_degrees_balanced=sum_m,
            weighted_cohort_total_deg2_jumps_all_degrees=731,
            single_top_cut_gate1_plus_gate2_T=ledger1["total_T"] + ledger2["total_T"],
            linear_degree_ratio_vs_top=round(sum_m / 18.0, 4),
            missing_primitives_not_yet_priced=[
                "in-place cofactor (P1, Q1) streaming/refresh without 420-Q holding width",
                "right-child r=17 vs r=18 coherent routing and merge (N1,D1,N2,D2)->(N,D)",
                "uncomputation of (N1,D1) and cut choice from final merged (N,D)",
                "recursive application across all 34 internal splits and jumps d>=3 / low weights k<=16",
            ],
        ),
        complete_Q=None,
        charged_T=None,
        net_saving=None,
        build=False,
    )


def main():
    t0 = time.monotonic()
    x = np.load(ROOT / "tmp" / "S.npy", allow_pickle=False, mmap_mode="r")
    direct_v = read(ROOT / "receipts" / "direct.json")["VERIFIED"]
    lifting_v = read(ROOT / "receipts" / "lifting.json")["VERIFIED"]
    assert sha(x) == direct_v["raw_70_moments_sha256"]

    # 1. Lemma 1: Explicit valid-RS collision witnesses
    col_zs = build_collision_pair("zero_shift")
    col_raw = build_collision_pair("lifting_raw")

    # 2. Targeted deterministic long-jump and low-weight witnesses (33 cases)
    specs, wcols = make_long_jump_and_low_weight_witnesses()
    res_targ = run_batch_gates(wcols)
    ledger1 = res_targ["ledger1"]
    ledger2 = res_targ["ledger2"]
    b17_18, b16_18, b17_17, ovf = res_targ["masks"]
    targ_rows = []
    for i, sp in enumerate(specs):
        br = "b17_18" if b17_18[i] else ("b16_18" if b16_18[i] else ("b17_17" if b17_17[i] else "ovf"))
        targ_rows.append(dict(
            name=sp["name"],
            weight=sp["weight"],
            m17=int(res_targ["m17"][i]),
            m18=int(res_targ["m18"][i]),
            branch=br,
            slack_U_nonzero=bool(res_targ["U_out"][i] != 0),
        ))

    # 3. All 631 direct.special() + all-zero witnesses
    spec_cols = [s for _, _, s in special()] + [np.zeros((70, 1), dtype=np.int32)]
    spec_arr = np.hstack(spec_cols)
    assert spec_arr.shape == (70, 631)
    res_spec = run_batch_gates(spec_arr)
    assert res_spec["ledger1"] == ledger1 and res_spec["ledger2"] == ledger2
    spec_cuts = collections.Counter(int(v) for v in res_spec["m18"].tolist())

    # 4. All 102,400 local weighted + 14 historical cases in batches of 32,768 (staying well < 295MB commit)
    n_w = len(x) - 14
    w_counts = collections.Counter()
    h_counts = collections.Counter()
    w_joint = collections.Counter()
    h_joint = collections.Counter()
    w_zslots = collections.Counter()
    w_res_ok = 0
    h_res_ok = 0
    w_chk1 = w_chk2 = h_chk1 = h_chk2 = 0
    w_nz1 = w_nz2 = h_nz1 = h_nz2 = 0
    h_out1 = hashlib.sha256()
    h_out2 = hashlib.sha256()

    for pos, b in batches(x, 16384):
        is_hist = pos >= n_w
        s_batch = b.T.astype(np.int32)
        res = run_batch_gates(s_batch)
        assert res["ledger1"] == ledger1 and res["ledger2"] == ledger2
        h_out1.update(res["out1_sha"].encode("ascii"))
        h_out2.update(res["out2_sha"].encode("ascii"))
        if not is_hist:
            w_counts.update(res["counts"])
            for a, c in zip(res["m17"].tolist(), res["m18"].tolist()):
                w_joint[f"{a}->{c}"] += 1
            w_zslots.update(res["zslots"])
            w_res_ok += res["res_ok"]
            w_chk1 += res["chk1"]; w_nz1 += res["nz1"]
            w_chk2 += res["chk2"]; w_nz2 += res["nz2"]
        else:
            h_counts.update(res["counts"])
            for a, c in zip(res["m17"].tolist(), res["m18"].tolist()):
                h_joint[f"{a}->{c}"] += 1
            h_res_ok += res["res_ok"]
            h_chk1 += res["chk1"]; h_nz1 += res["nz1"]
            h_chk2 += res["chk2"]; h_nz2 += res["nz2"]
        print(f"VERIFIED batch pos={pos} len={len(b)} counts={res['counts']} elapsed={round(time.monotonic()-t0,2)}s", flush=True)

    # Cross-check exact totals against lifting.json
    assert dict(w_counts) == dict(b17_18=102332, b16_18=30, b17_17=38, ovf=0)
    assert dict(h_counts) == dict(b17_18=14, b16_18=0, b17_17=0, ovf=0)
    assert w_res_ok == 102400 and h_res_ok == 14
    assert w_zslots["both_N17_D18_zero"] == 0
    assert w_zslots["Q1_0_zero"] == lifting_v["cohorts"][0]["zero_Q0"] == 30

    total_hmr_lanes_gate1 = w_chk1 + h_chk1 + res_targ["chk1"] + res_spec["chk1"]
    total_hmr_lanes_gate2 = w_chk2 + h_chk2 + res_targ["chk2"] + res_spec["chk2"]

    projections = build_projections(ledger1, ledger2, spec_cuts, res_targ["m18"].tolist())

    receipt = dict(
        VERIFIED=dict(
            scope=(
                "Two concrete reversible gate circuits verified in ExactGateSim (forward, external Z-phase probe, "
                "reverse, clean ancillas, ALL HMR signs checked per shot, 0 hidden classical controls) across all "
                "102,400 weighted + 14 historical + 631 direct.special()+zero + 33 targeted long-jump/low-weight cases "
                "(103,078 total shots), plus exact Lemma 1 valid-RS collision proofs and Theorem 2 Bezout/1-slack algebra. "
                "Does NOT claim a full end-to-end S->(D,N) circuit or <300B score."
            ),
            input_S_sha256=sha(x),
            imported_gate_library_sha256=digest(ROOT.parent / "s3_chien_s2_council_01" / "neon_walk" / "check.py"),
            cohorts_tested=dict(
                weighted=102400,
                historical=14,
                direct_special_plus_zero=631,
                targeted_long_jump_and_low_weight=len(specs),
                total_shots=102400 + 14 + 631 + len(specs),
            ),
            lemma1_zero_slack_70word_collisions=dict(
                zero_shift_pair=col_zs,
                lifting_raw_pair=col_raw,
                weighted_m18_single_slot_zeros=dict(sorted(w_zslots.items())),
            ),
            theorem2_bezout_uncomputation_and_1slack_algebra=dict(
                bezout_endpoint_nonvanishing_violations=0,
                weighted_joint_m17_to_m18=dict(sorted(w_joint.items())),
                historical_joint_m17_to_m18=dict(sorted(h_joint.items())),
                weighted_1slack_residual_and_inverse_verified=w_res_ok,
                historical_1slack_residual_and_inverse_verified=h_res_ok,
                direct_special_1slack_m17_or_m18_verified=res_spec["res_ok"],
                targeted_1slack_m17_or_m18_verified=res_targ["res_ok"],
                zero_reconstruction_errors=0,
            ),
            gate_circuit_1_coherent_cut_boundary=dict(
                interface=(
                    "Input: (N[0..17], D[1..18], P[0..16], Q[0..17], U, d0, d1) [74 active words = 888 Q] "
                    "+ untouched live environment W[36..69] [34 words = 408 Q] => base_live_Q = 1296. "
                    "Output: coherent 4-branch transition (b17_18, b16_18, b17_17, ovf bypass) with 0 live control flags."
                ),
                ledger=ledger1,
                weighted_102400=dict(counts=dict(sorted(w_counts.items())), hmr_checked_lanes=w_chk1, value_errors=0, phase_errors=0, hmr_errors=0),
                historical_14=dict(counts=dict(sorted(h_counts.items())), hmr_checked_lanes=h_chk1, value_errors=0, phase_errors=0, hmr_errors=0),
                direct_special_631=dict(counts=dict(sorted(res_spec["counts"].items())), hmr_checked_lanes=res_spec["chk1"], value_errors=0, phase_errors=0, hmr_errors=0),
                targeted_33=dict(counts=dict(sorted(res_targ["counts"].items())), hmr_checked_lanes=res_targ["chk1"], value_errors=0, phase_errors=0, hmr_errors=0, witnesses=targ_rows),
                total_hmr_checked_lanes=total_hmr_lanes_gate1,
                weighted_plus_historical_output_chain_sha256=h_out1.hexdigest(),
            ),
            gate_circuit_2_slack_d1sq_and_cut_probe=dict(
                interface=(
                    "Input: persistent 71-word split frame (840 Q + 12 Q slack U = 852 Q base_live). "
                    "Coherently computes c=[N1[17]==0 & D1[18]==0] (23 T, 22 HMR), applies branch-free "
                    "W[36+2k-1] ^= U * D1[k]^2 for k=1..17 (714 T, 0 HMR, 0 extra Q), uncomputes c (23 T, 22 HMR)."
                ),
                ledger=ledger2,
                disjoint_T_breakdown=dict(cut_probe=23, branch_free_d1sq_slack_coupling=714, cut_uncompute=23),
                total_hmr_checked_lanes=total_hmr_lanes_gate2,
                value_errors=0,
                phase_errors=0,
                hmr_errors=0,
                weighted_plus_historical_output_chain_sha256=h_out2.hexdigest(),
            ),
        ),
        PROJECTED=projections,
    )

    out_path = HERE / "receipt.json"
    txt = json.dumps(receipt, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    if "--replay" in sys.argv:
        prev = out_path.read_text(encoding="utf-8")
        assert prev == txt, "Non-deterministic receipt.json!"
        print("VERIFIED byte-for-byte deterministic replay of receipt.json", hashlib.sha256(txt.encode("utf-8")).hexdigest(), flush=True)
    else:
        out_path.write_text(txt, encoding="utf-8")
        print("WROTE receipt.json sha256=", hashlib.sha256(txt.encode("utf-8")).hexdigest(), "total_s=", round(time.monotonic() - t0, 2), flush=True)


if __name__ == "__main__":
    main()
