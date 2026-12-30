# SPDX-License-Identifier: Apache-2.0
"""Simultaneous modular Pade / shifted Popov / two-place interpolation module for DQI right child.

Original Apache-2.0 research inside neon_module. Imports read-only council utilities and the
Apache-2.0 gate simulator from ../shared.py, ../../free_width_arch_01/chair, and
../../free_width_arch_01/neon_blocks (upstream source76 arithmetic credits: Syed Asad Ali /
Matt Liston / Arena). Writes ONLY ./receipt.json and ./handoff.json via Path.write_text.

Delivers:
  1. Complete algebraic verification (ZERO F_r materialized) on ALL 102,400 weighted + 14 historical
     + 631 directed + targeted synthetic cases (unreachable singular Pade block v1(0)=0, explicit
     physical weight-35 RS counterexamples with deg D < m proving diagonal-shift impossibility on
     M_{A,u}, E=0, E0=0, Q0=0, non-unique padded solutions c(z)*(v_min, u_min)):
       - M-1: Asymmetric Place-1 (z^(2r)) -> Place-2+infty (d(X) = X^m D(1/X)) Popov solver.
       - M-2: Self-similar Direct-Split two-place cut advancement on (D, Q, E).
       - M-3: Order-by-order Beckermann-Labahn M-Basis on M_{v,u} tracking (v, u, A).
       - Direct zero-F_r inverse: E = u / (D*v + z^2*Q*u) mod z^(2r).
       - Diagnostic contrast: reciprocal identity F_r^{-1} = (E_tilde^{-1} + z^(2+nu)*Q) / D
         (explicitly marked F-like / contract-violating if materialized).
  2. Exact F_2-affine rank obstructions on 2,048 high-weight m=18 real syndromes (no free matrix).
  3. Gate-verified compact reversible prototype (ImplicitA_over_D_Kernel) at peak Q = 888 <= 889
     (4 spare words, <=3-word panels of A_1 = D*v1 + z^2*Q*u1 with 0-T HMR erasure, 1-scratch-word
     in-place Tellegen, both directions, clean scratch, phase preservation, EVERY HMR sign checked
     across ALL 102,400 weighted + 14 historical + 631 directed + 256 synthetic edge cases).
  4. Exact conditional cost screen across all 262 widths Q = 889..1150 (300 B & 290 B caps, plus
     disjoint merge credits and gate-anchored panel screen).
"""
from collections import Counter
from functools import cache
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import time
import numpy as np

assert sys.flags.isolated and sys.dont_write_bytecode and os.getenv("CUDA_VISIBLE_DEVICES") == ""

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import shared as sh

from core import (M, mul, I, S, sq, p as proj_p, prod, plus, degree, lift, pop, sha, digest,
                  batches, limits, score, COST, S3, R0, cert)
from lifting import resize, series, rational, convergents
from direct import divide_one, seq as syndromes_from_roots
from price import merge as price_merge, tri as price_tri, refresh as price_refresh
from pivot import g, bitpack, xorprod, add as wire_add, TestSim

# Read-only import of neon_blocks gate primitives (Apache-2.0)
_nb_path = sh.OLD / "neon_blocks" / "check.py"
_nb_spec = importlib.util.spec_from_file_location("readonly_neon_blocks", _nb_path)
nb = importlib.util.module_from_spec(_nb_spec)
_nb_spec.loader.exec_module(nb)


# ---------------------------------------------------------------------------
# 1. Exact scalar GF(4096)[x] polynomial & 2-row shifted Popov utilities
# ---------------------------------------------------------------------------
def p_trim(a):
    a = list(a)
    while a and a[-1] == 0:
        a.pop()
    return a

def p_deg(a):
    a = p_trim(a)
    return len(a) - 1

def p_add(a, b):
    n = max(len(a), len(b))
    out = [0] * n
    for i, v in enumerate(a):
        out[i] ^= v
    for i, v in enumerate(b):
        out[i] ^= v
    return p_trim(out)

def p_mul(a, b):
    a = p_trim(a); b = p_trim(b)
    if not a or not b:
        return []
    out = [0] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        if x:
            for j, y in enumerate(b):
                if y:
                    out[i + j] ^= M.mul(x, y)
    return p_trim(out)

def p_shift(a, k):
    a = p_trim(a)
    return ([0] * k + a) if a else []

def p_scale(a, c):
    if c == 0:
        return []
    if c == 1:
        return p_trim(a)
    return p_trim([M.mul(v, c) for v in a])

def p_divmod(a, b):
    a = list(p_trim(a)); b = p_trim(b)
    assert b, "division by zero polynomial"
    db = len(b) - 1
    inv_lc = int(I[b[-1]])
    if len(a) <= db:
        return [], a
    q = [0] * (len(a) - db)
    for i in range(len(a) - 1, db - 1, -1):
        c = a[i]
        if c:
            qc = M.mul(c, inv_lc)
            q[i - db] = qc
            for j in range(db + 1):
                if b[j]:
                    a[i - db + j] ^= M.mul(qc, b[j])
    return p_trim(q), p_trim(a[:db])

def p_xgcd(a, b):
    r0, r1 = p_trim(a), p_trim(b)
    s0, s1 = [1], []
    t0, t1 = [], [1]
    while r1:
        q, r2 = p_divmod(r0, r1)
        s2 = p_add(s0, p_mul(q, s1))
        t2 = p_add(t0, p_mul(q, t1))
        r0, r1, s0, s1, t0, t1 = r1, r2, s1, s2, t1, t2
    if not r0:
        return [], [], []
    inv_lc = int(I[r0[-1]])
    return p_scale(r0, inv_lc), p_scale(s0, inv_lc), p_scale(t0, inv_lc)

def sdeg2(row, s0, s1):
    d0 = p_deg(row[0]) + s0 if row[0] else -10**9
    d1 = p_deg(row[1]) + s1 if row[1] else -10**9
    if d0 > d1:
        return d0, 0
    return d1, 1

def popov_reduce_2x2(rows, s0, s1):
    r = [[p_trim(rows[0][0]), p_trim(rows[0][1])],
         [p_trim(rows[1][0]), p_trim(rows[1][1])]]
    while True:
        sd0, p0 = sdeg2(r[0], s0, s1)
        sd1, p1 = sdeg2(r[1], s0, s1)
        if p0 != p1:
            break
        if sd0 > sd1:
            r[0], r[1] = r[1], r[0]
            sd0, sd1 = sd1, sd0
        shift = sd1 - sd0
        c = M.mul(r[1][p0][-1], int(I[r[0][p0][-1]]))
        r[1][0] = p_add(r[1][0], p_shift(p_scale(r[0][0], c), shift))
        r[1][1] = p_add(r[1][1], p_shift(p_scale(r[0][1], c), shift))
    sd0, _ = sdeg2(r[0], s0, s1)
    sd1, _ = sdeg2(r[1], s0, s1)
    if sd0 > sd1:
        r[0], r[1] = r[1], r[0]
        sd0, sd1 = sd1, sd0
    return r, (sd0, sd1)


# ---------------------------------------------------------------------------
# 2. Vectorized polynomial helpers & zero-F_r direct inverse
# ---------------------------------------------------------------------------
def shift_poly(a, k):
    if k == 0:
        return a
    return np.vstack([np.zeros((k, a.shape[1]), np.int32), a])

def trim_z(a, n):
    if len(a) >= n:
        return a[:n]
    return np.vstack([a, np.zeros((n - len(a), a.shape[1]), np.int32)])

def safe_degree(a):
    return degree(a) if len(a) else np.full(a.shape[1], -1, np.int32)

def direct_inverse_E(D, Q, u, v, L):
    """Exact zero-F_r inverse: E = u / (D*v + z^2*Q*u) mod z^L. No history, no Mobius."""
    A = prod(D, v)
    if len(Q) and len(u):
        A = plus(A, shift_poly(prod(Q, u), 2))
    A = trim_z(A, L)
    assert (A[0] == 1).all()
    return series(trim_z(u, L), A, L)


# ---------------------------------------------------------------------------
# 3. Three ZERO-F_r two-place module solvers (M-3, M-1, M-2)
# ---------------------------------------------------------------------------
def solve_M3_order_basis(D, Q, E, return_basis=False):
    """Order-by-order Beckermann-Labahn M-Basis on M_{v,u} tracking (v, u, A). ZERO F_r."""
    L, w = E.shape
    assert L % 2 == 0
    r = L // 2
    m = len(Q)
    v0 = np.zeros((L + 2, w), np.int32); v0[0] = 1
    u0 = np.zeros((L + 2, w), np.int32)
    A0 = np.zeros((L + m + 3, w), np.int32); A0[:len(D)] = D

    v1 = np.zeros((L + 2, w), np.int32)
    u1 = np.zeros((L + 2, w), np.int32); u1[0] = 1
    A1 = np.zeros((L + m + 3, w), np.int32)
    if m:
        A1[2:2 + m] = Q

    d0 = np.zeros(w, np.int32)
    d1 = np.ones(w, np.int32)

    for k in range(L):
        Erev = E[k::-1]
        del0 = np.bitwise_xor.reduce(mul(A0[:k + 1], Erev), axis=0) ^ u0[k]
        del1 = np.bitwise_xor.reduce(mul(A1[:k + 1], Erev), axis=0) ^ u1[k]
        assert ((del0 != 0) | (del1 != 0)).all()
        use0 = (del0 != 0) & ((del1 == 0) | (d0 <= d1))
        if use0.any():
            sub0 = np.flatnonzero(use0)
            ratio = mul(del1[sub0], I[del0[sub0]])
            nz = ratio != 0
            if nz.any():
                sub = sub0[nz]; c = ratio[nz]
                lim_vu = min(k + 2, L + 2); lim_A = min(k + m + 3, L + m + 3)
                v1[:lim_vu, sub] ^= mul(v0[:lim_vu, sub], c)
                u1[:lim_vu, sub] ^= mul(u0[:lim_vu, sub], c)
                A1[:lim_A, sub] ^= mul(A0[:lim_A, sub], c)
            lim_vu = min(k + 2, L + 1); lim_A = min(k + m + 2, L + m + 2)
            v0[1:lim_vu + 1, sub0] = v0[:lim_vu, sub0]; v0[0, sub0] = 0
            u0[1:lim_vu + 1, sub0] = u0[:lim_vu, sub0]; u0[0, sub0] = 0
            A0[1:lim_A + 1, sub0] = A0[:lim_A, sub0]; A0[0, sub0] = 0
            d0[sub0] += 1
        use1 = ~use0
        if use1.any():
            sub1 = np.flatnonzero(use1)
            ratio = mul(del0[sub1], I[del1[sub1]])
            nz = ratio != 0
            if nz.any():
                sub = sub1[nz]; c = ratio[nz]
                lim_vu = min(k + 2, L + 2); lim_A = min(k + m + 3, L + m + 3)
                v0[:lim_vu, sub] ^= mul(v1[:lim_vu, sub], c)
                u0[:lim_vu, sub] ^= mul(u1[:lim_vu, sub], c)
                A0[:lim_A, sub] ^= mul(A1[:lim_A, sub], c)
            lim_vu = min(k + 2, L + 1); lim_A = min(k + m + 2, L + m + 2)
            v1[1:lim_vu + 1, sub1] = v1[:lim_vu, sub1]; v1[0, sub1] = 0
            u1[1:lim_vu + 1, sub1] = u1[:lim_vu, sub1]; u1[0, sub1] = 0
            A1[1:lim_A + 1, sub1] = A1[:lim_A, sub1]; A1[0, sub1] = 0
            d1[sub1] += 1

    assert np.all(d0 + d1 == L + 1)
    take0 = d0 < d1
    d_min = np.where(take0, d0, d1)
    assert np.all(d_min <= r)
    v_min = np.where(take0[None, :], v0[:r + 1], v1[:r + 1])
    u_min = np.where(take0[None, :], u0[:r], u1[:r])
    A_min = np.where(take0[None, :], A0[:m + r + 1], A1[:m + r + 1])
    if return_basis:
        v_max = np.where(take0[None, :], v1[:L + 2], v0[:L + 2])
        u_max = np.where(take0[None, :], u1[:L + 2], u0[:L + 2])
        A_max = np.where(take0[None, :], A1[:L + m + 3], A0[:L + m + 3])
        return v_min, u_min, A_min, d_min, (v_max, u_max, A_max, np.where(take0, d1, d0))
    assert (v_min[0] != 0).all()
    inv0 = I[v_min[0]]
    return mul(u_min, inv0), mul(v_min, inv0), mul(A_min, inv0), d_min


def stage1_place1_popov(E, m):
    """(0, m+1)-Popov basis of M_1 = {(A, u) : A*E + u = 0 mod z^(2r)}. ZERO D, Q, F_r."""
    L, w = E.shape
    A0 = np.zeros((L + m + 2, w), np.int32); A0[0] = 1
    u0 = np.zeros((L + 2, w), np.int32)
    A1 = np.zeros((L + m + 2, w), np.int32)
    u1 = np.zeros((L + 2, w), np.int32); u1[0] = 1
    d0 = np.zeros(w, np.int32)
    d1 = np.full(w, m + 1, np.int32)

    for k in range(L):
        Erev = E[k::-1]
        del0 = np.bitwise_xor.reduce(mul(A0[:k + 1], Erev), axis=0) ^ u0[k]
        del1 = np.bitwise_xor.reduce(mul(A1[:k + 1], Erev), axis=0) ^ u1[k]
        assert ((del0 != 0) | (del1 != 0)).all()
        use0 = (del0 != 0) & ((del1 == 0) | (d0 <= d1))
        if use0.any():
            sub0 = np.flatnonzero(use0)
            ratio = mul(del1[sub0], I[del0[sub0]])
            nz = ratio != 0
            if nz.any():
                sub = sub0[nz]; c = ratio[nz]
                limA = min(k + 2, L + m + 2); limU = min(k + 2, L + 2)
                A1[:limA, sub] ^= mul(A0[:limA, sub], c)
                u1[:limU, sub] ^= mul(u0[:limU, sub], c)
            limA = min(k + 2, L + m + 1); limU = min(k + 2, L + 1)
            A0[1:limA + 1, sub0] = A0[:limA, sub0]; A0[0, sub0] = 0
            u0[1:limU + 1, sub0] = u0[:limU, sub0]; u0[0, sub0] = 0
            d0[sub0] += 1
        use1 = ~use0
        if use1.any():
            sub1 = np.flatnonzero(use1)
            ratio = mul(del0[sub1], I[del1[sub1]])
            nz = ratio != 0
            if nz.any():
                sub = sub1[nz]; c = ratio[nz]
                limA = min(k + 2, L + m + 2); limU = min(k + 2, L + 2)
                A0[:limA, sub] ^= mul(A1[:limA, sub], c)
                u0[:limU, sub] ^= mul(u1[:limU, sub], c)
            limA = min(k + 2, L + m + 1); limU = min(k + 2, L + 1)
            A1[1:limA + 1, sub1] = A1[:limA, sub1]; A1[0, sub1] = 0
            u1[1:limU + 1, sub1] = u1[:limU, sub1]; u1[0, sub1] = 0
            d1[sub1] += 1

    assert np.all(d0 + d1 == L + m + 1)
    swap = d0 > d1
    if swap.any():
        ix = swap
        A0[:, ix], A1[:, ix] = A1[:, ix].copy(), A0[:, ix].copy()
        u0[:, ix], u1[:, ix] = u1[:, ix].copy(), u0[:, ix].copy()
        d0[ix], d1[ix] = d1[ix].copy(), d0[ix].copy()
    return A0, u0, A1, u1, d0, d1


def _vec_mod_monic(a, d):
    m = len(d) - 1
    assert (d[-1] == 1).all()
    if len(a) <= m:
        return trim_z(a, m)
    w = a.copy()
    for i in range(len(w) - 1, m - 1, -1):
        c = w[i]
        if c.any() and m:
            w[i - m:i] ^= mul(d[:m], c)
    return w[:m]


def _vec_xgcd_inv(a, d):
    m = len(d) - 1; w = d.shape[1]
    inv = np.zeros((m, w), np.int32)
    ok = np.zeros(w, bool)
    def step(r0, r1, t0, t1, ids):
        dg = safe_degree(r1)
        z = dg < 0
        if z.any():
            dg0 = safe_degree(r0[:, z])
            u = dg0 == 0
            if u.any():
                sub = ids[z][u]
                t_u = mul(t0[:, z][:, u], I[r0[0, z][u]])
                inv[:len(t_u), sub] = t_u
                ok[sub] = True
        for j in np.unique(dg[~z]):
            ix = dg == j
            sl = slice(None) if ix.all() else ix
            y = r1[:int(j) + 1, sl]
            q, r2 = divide_one(r0[:, sl], y)
            t2 = plus(t0[:, sl], prod(q, t1[:, sl]))
            step(y, r2, t1[:, sl], t2, ids[sl])
    step(d, a, np.zeros((1, w), np.int32), np.ones((1, w), np.int32), np.arange(w))
    return ok, inv


def _vec_euclid_stop(d, H, k0, k1):
    w = d.shape[1]
    c0 = np.zeros((k0 + 1, w), np.int32)
    c1 = np.zeros((k1 + 1, w), np.int32)
    def step(r0, r1, u0, u1, ids):
        dg = safe_degree(r1)
        fin = dg <= k1
        if fin.any():
            sub = ids[fin]
            u_f = u1[:, fin]; r_f = r1[:, fin]
            assert len(u_f) <= k0 + 1
            c0[:len(u_f), sub] = u_f
            c1[:min(k1 + 1, len(r_f)), sub] = r_f[:min(k1 + 1, len(r_f))]
        for j in np.unique(dg[~fin]):
            ix = dg == j
            sl = slice(None) if ix.all() else ix
            y = r1[:int(j) + 1, sl]
            q, r2 = divide_one(r0[:, sl], y)
            u2 = plus(u0[:, sl], prod(q, u1[:, sl]))
            step(y, r2, u1[:, sl], u2, ids[sl])
    step(d, H, np.zeros((1, w), np.int32), np.ones((1, w), np.int32), np.arange(w))
    return c0, c1


def solve_M1_two_stage(D, Q, E):
    """Exact two-stage asymmetric Place-1 -> Place-2+infty Popov solver. ZERO F_r."""
    L, w = E.shape
    r = L // 2
    m = len(Q)
    if m == 0:
        u_min, v_min, A_min, _ = solve_M3_order_basis(D, Q, E)
        return u_min, v_min, A_min, dict(m0_uncut=w)

    A0, u0, A1, u1, d0, d1 = stage1_place1_popov(E, m)
    u_out = np.zeros((r, w), np.int32)
    v_out = np.zeros((r + 1, w), np.int32)
    A_out = np.zeros((m + r + 1, w), np.int32)
    meta = Counter()

    def scalar_col(col):
        dl0 = int(d0[col]); dl1 = int(d1[col])
        Dp = p_trim(D[:, col].tolist())
        Qp = p_trim(Q[:, col].tolist())
        A0p = p_trim(A0[:min(dl0 + 1, len(A0)), col].tolist())
        u0p = p_trim(u0[:max(0, dl0 - m), col].tolist()) if dl0 > m else []
        if dl1 > m + r:
            meta["stage1_rank1_c2_zero"] += 1
            R0p = p_add(A0p, p_shift(p_mul(Qp, u0p), 2))
            g_c, _, _ = p_xgcd(Dp, R0p)
            c1p, rem = p_divmod(Dp, g_c)
            assert not rem
            Ap = p_mul(c1p, A0p); up = p_mul(c1p, u0p)
            vp, remv = p_divmod(p_mul(c1p, R0p), Dp)
            assert not remv
        else:
            k0 = m + r - dl0; k1 = m + r - dl1
            assert k0 + k1 == m - 1 and k0 >= 0 and k1 >= 0
            A1p = p_trim(A1[:dl1 + 1, col].tolist())
            u1p = p_trim(u1[:max(0, dl1 - m), col].tolist()) if dl1 > m else []
            R0p = p_add(A0p, p_shift(p_mul(Qp, u0p), 2))
            R1p = p_add(A1p, p_shift(p_mul(Qp, u1p), 2))
            dX = D[m::-1, col].tolist()
            assert len(dX) == m + 1 and dX[-1] == 1
            R0X = [R0p[dl0 - i] if (dl0 - i) < len(R0p) else 0 for i in range(dl0 + 1)]
            R1X = [R1p[dl1 - i] if (dl1 - i) < len(R1p) else 0 for i in range(dl1 + 1)]
            _, R0X = p_divmod(R0X, dX)
            _, R1X = p_divmod(R1X, dX)
            gamma = 0
            while gamma < len(dX) and dX[gamma] == 0 and (gamma >= len(R0X) or R0X[gamma] == 0) and (gamma >= len(R1X) or R1X[gamma] == 0):
                gamma += 1
            if gamma > 0:
                meta["stage2_gamma_pos"] += 1
                dX_red = dX[gamma:]; R0X = R0X[gamma:]; R1X = R1X[gamma:]
            else:
                dX_red = dX
            h, a_bez, _ = p_xgcd(R1X, dX_red)
            if p_deg(h) > 0:
                meta["stage2_gcd_R1_d_nontrivial"] += 1
            d0_red, rem_d = p_divmod(dX_red, h)
            assert not rem_d
            _, entry = p_divmod(p_mul(R0X, a_bez), d0_red)
            basis, (mu0, mu1) = popov_reduce_2x2([[h, entry], [[], d0_red]], k1, k0)
            assert mu0 <= m - 1 < mu1
            a_def = (m - 1) - mu0
            if a_def > 0:
                meta["stage2_deficit_pos"] += 1
            c0X, c1X = basis[0]
            c0p = p_trim([c0X[k0 - a_def - i] if (k0 - a_def - i) < len(c0X) else 0 for i in range(k0 - a_def + 1)]) if k0 >= a_def else []
            c1p = p_trim([c1X[k1 - a_def - i] if (k1 - a_def - i) < len(c1X) else 0 for i in range(k1 - a_def + 1)]) if k1 >= a_def else []
            Ap = p_add(p_mul(c0p, A0p), p_mul(c1p, A1p))
            up = p_add(p_mul(c0p, u0p), p_mul(c1p, u1p))
            num_v = p_add(Ap, p_shift(p_mul(Qp, up), 2))
            vp, remv = p_divmod(num_v, Dp)
            assert not remv
            meta["stage2_scalar_fallback"] += 1
        assert vp and vp[0] != 0
        inv0 = int(I[vp[0]])
        vp = p_scale(vp, inv0); up = p_scale(up, inv0); Ap = p_scale(Ap, inv0)
        v_out[:len(vp), col] = vp; u_out[:len(up), col] = up; A_out[:len(Ap), col] = Ap

    pairs_key = d0.astype(np.int64) * 1000 + d1.astype(np.int64)
    for key in np.unique(pairs_key):
        ix = np.flatnonzero(pairs_key == key)
        dl0 = int(d0[ix[0]]); dl1 = int(d1[ix[0]])
        if dl1 > m + r:
            for col in ix:
                scalar_col(int(col))
            continue
        k0 = m + r - dl0; k1 = m + r - dl1
        A0s = A0[:dl0 + 1, ix]; u0s = u0[:max(0, dl0 - m), ix]
        A1s = A1[:dl1 + 1, ix]; u1s = u1[:max(0, dl1 - m), ix]
        Ds = D[:, ix]; Qs = Q[:, ix]
        R0s = plus(A0s, shift_poly(prod(Qs, u0s), 2)) if len(u0s) else A0s.copy()
        R1s = plus(A1s, shift_poly(prod(Qs, u1s), 2)) if len(u1s) else A1s.copy()
        R0s = trim_z(R0s, dl0 + 1); R1s = trim_z(R1s, dl1 + 1)
        dX = Ds[m::-1]
        R0X = _vec_mod_monic(R0s[dl0::-1], dX)
        R1X = _vec_mod_monic(R1s[dl1::-1], dX)
        ok, invR1 = _vec_xgcd_inv(R1X, dX)
        if not ok.all():
            for col in ix[~ok]:
                scalar_col(int(col))
        if ok.any():
            sub_local = np.flatnonzero(ok)
            sub_cols = ix[sub_local]
            H = _vec_mod_monic(prod(R0X[:, sub_local], invR1[:, sub_local]), dX[:, sub_local])
            c0X, c1X = _vec_euclid_stop(dX[:, sub_local], H, k0, k1)
            dg0 = safe_degree(c0X); dg1 = safe_degree(c1X)
            mu0 = np.maximum(np.where(dg0 >= 0, dg0 + k1, -1), np.where(dg1 >= 0, dg1 + k0, -1))
            a_def = (m - 1) - mu0
            assert np.all(a_def >= 0)
            meta["stage2_vectorized"] += len(sub_cols)
            meta["stage2_deficit_pos"] += pop(a_def > 0)
            for av in np.unique(a_def):
                a0 = int(av)
                sel = np.flatnonzero(a_def == av)
                cols_a = sub_cols[sel]; loc_a = sub_local[sel]
                c0_z = c0X[k0 - a0::-1, sel] if k0 >= a0 else np.zeros((0, len(sel)), np.int32)
                c1_z = c1X[k1 - a0::-1, sel] if k1 >= a0 else np.zeros((0, len(sel)), np.int32)
                Ap = plus(prod(c0_z, A0s[:, loc_a]) if len(c0_z) else np.zeros((1, len(sel)), np.int32),
                          prod(c1_z, A1s[:, loc_a]) if len(c1_z) else np.zeros((1, len(sel)), np.int32))
                up = plus(prod(c0_z, u0s[:, loc_a]) if (len(c0_z) and len(u0s)) else np.zeros((1, len(sel)), np.int32),
                          prod(c1_z, u1s[:, loc_a]) if (len(c1_z) and len(u1s)) else np.zeros((1, len(sel)), np.int32))
                num_v = plus(Ap, shift_poly(prod(Qs[:, loc_a], up), 2))
                vp = series(trim_z(num_v, r + 1), trim_z(Ds[:, loc_a], r + 1), r + 1)
                assert (vp[0] != 0).all()
                inv0 = I[vp[0]]
                v_out[:, cols_a] = mul(vp, inv0)
                u_out[:, cols_a] = mul(trim_z(up, r), inv0)
                A_out[:, cols_a] = mul(trim_z(Ap, m + r + 1), inv0)

    return u_out, v_out, A_out, meta


def _normal_cut_from_M3(D, Q, E, limit):
    """Exact adaptive normal cut <= limit directly via M-3 on (D, Q, E[:2*limit]). ZERO F_r."""
    L, w = E.shape
    assert L == 2 * limit
    m = len(Q)
    v0 = np.zeros((L + 2, w), np.int32); v0[0] = 1
    u0 = np.zeros((L + 2, w), np.int32)
    A0 = np.zeros((L + m + 3, w), np.int32); A0[:len(D)] = D
    v1 = np.zeros((L + 2, w), np.int32)
    u1 = np.zeros((L + 2, w), np.int32); u1[0] = 1
    A1 = np.zeros((L + m + 3, w), np.int32)
    if m:
        A1[2:2 + m] = Q
    d0 = np.zeros(w, np.int32)
    d1 = np.ones(w, np.int32)

    best_t = np.zeros(w, np.int32)
    best_v = np.zeros((limit + 1, w), np.int32); best_v[0] = 1
    best_u = np.zeros((limit, w), np.int32)
    best_q = np.zeros((limit, w), np.int32)
    best_p = np.zeros((max(1, limit - 1), w), np.int32)

    for k in range(L):
        Erev = E[k::-1]
        del0 = np.bitwise_xor.reduce(mul(A0[:k + 1], Erev), axis=0) ^ u0[k]
        del1 = np.bitwise_xor.reduce(mul(A1[:k + 1], Erev), axis=0) ^ u1[k]
        use0 = (del0 != 0) & ((del1 == 0) | (d0 <= d1))
        if use0.any():
            sub0 = np.flatnonzero(use0)
            ratio = mul(del1[sub0], I[del0[sub0]])
            nz = ratio != 0
            if nz.any():
                sub = sub0[nz]; c = ratio[nz]
                lim_vu = min(k + 2, L + 2); lim_A = min(k + m + 3, L + m + 3)
                v1[:lim_vu, sub] ^= mul(v0[:lim_vu, sub], c)
                u1[:lim_vu, sub] ^= mul(u0[:lim_vu, sub], c)
                A1[:lim_A, sub] ^= mul(A0[:lim_A, sub], c)
            lim_vu = min(k + 2, L + 1); lim_A = min(k + m + 2, L + m + 2)
            v0[1:lim_vu + 1, sub0] = v0[:lim_vu, sub0]; v0[0, sub0] = 0
            u0[1:lim_vu + 1, sub0] = u0[:lim_vu, sub0]; u0[0, sub0] = 0
            A0[1:lim_A + 1, sub0] = A0[:lim_A, sub0]; A0[0, sub0] = 0
            d0[sub0] += 1
        use1 = ~use0
        if use1.any():
            sub1 = np.flatnonzero(use1)
            ratio = mul(del0[sub1], I[del1[sub1]])
            nz = ratio != 0
            if nz.any():
                sub = sub1[nz]; c = ratio[nz]
                lim_vu = min(k + 2, L + 2); lim_A = min(k + m + 3, L + m + 3)
                v0[:lim_vu, sub] ^= mul(v1[:lim_vu, sub], c)
                u0[:lim_vu, sub] ^= mul(u1[:lim_vu, sub], c)
                A0[:lim_A, sub] ^= mul(A1[:lim_A, sub], c)
            lim_vu = min(k + 2, L + 1); lim_A = min(k + m + 2, L + m + 2)
            v1[1:lim_vu + 1, sub1] = v1[:lim_vu, sub1]; v1[0, sub1] = 0
            u1[1:lim_vu + 1, sub1] = u1[:lim_vu, sub1]; u1[0, sub1] = 0
            A1[1:lim_A + 1, sub1] = A1[:lim_A, sub1]; A1[0, sub1] = 0
            d1[sub1] += 1

        if (k + 1) % 2 == 0:
            t = (k + 1) // 2
            take0 = d0 < d1
            dmin = np.where(take0, d0, d1)
            vmin = np.where(take0[None, :], v0[:t + 1], v1[:t + 1])
            normal = (dmin == t) & (vmin[0] != 0)
            if normal.any():
                ix = np.flatnonzero(normal)
                t0 = take0[ix]
                vm = np.where(t0[None, :], v0[:t + 1, ix], v1[:t + 1, ix])
                um = np.where(t0[None, :], u0[:t, ix], u1[:t, ix])
                v2 = np.where(t0[None, :], v1[:t + 2, ix], v0[:t + 2, ix])
                u2 = np.where(t0[None, :], u1[:t + 1, ix], u0[:t + 1, ix])
                iv = I[vm[0]]
                vm = mul(vm, iv); um = mul(um, iv)
                c0 = v2[0].copy()
                v2[:t + 1] ^= mul(vm, c0); u2[:t] ^= mul(um, c0)
                c1 = v2[1].copy()
                v2[1:t + 2] ^= mul(vm, c1); u2[1:t + 1] ^= mul(um, c1)
                assert not v2[:2].any() and not u2[:2].any()
                q_t = v2[2:t + 2]; p_t = u2[2:t + 1]
                if t == 1:
                    c_det = um[0].copy()
                else:
                    chk = plus(prod(vm, p_t), prod(um, q_t))
                    assert not chk[:2 * t - 2].any()
                    c_det = chk[2 * t - 2]
                assert c_det.all()
                ic = I[c_det]
                best_t[ix] = t
                best_v[:, ix] = 0; best_v[:t + 1, ix] = vm
                best_u[:, ix] = 0; best_u[:t, ix] = um
                best_q[:, ix] = 0; best_q[:t, ix] = mul(q_t, ic)
                best_p[:, ix] = 0
                if t > 1:
                    best_p[:t - 1, ix] = mul(p_t, ic)

    return best_t, best_v, best_u, best_q, best_p


def solve_M2_direct_split(D, Q, E, stats=None):
    """Self-similar Direct-Split two-place cut advancement on (D, Q, E). ZERO F_r."""
    L, w = E.shape
    r = L // 2
    m = len(Q)
    if r == 0:
        return np.zeros((0, w), np.int32), np.ones((1, w), np.int32)
    if r == 1:
        if stats is not None:
            stats["base_r1_calls"] += w
        u = np.zeros((1, w), np.int32)
        v = np.zeros((2, w), np.int32); v[0] = 1
        nz = E[0] != 0
        if nz.any():
            u[0, nz] = E[0, nz]
            d1 = D[1, nz] if len(D) > 1 else 0
            v[1, nz] = d1 ^ mul(E[1, nz], I[E[0, nz]])
        return u, v

    r1 = (r + 1) // 2
    cuts, bv, bu, bq, bp = _normal_cut_from_M3(D, Q, E[:2 * r1], r1)
    u_out = np.zeros((r, w), np.int32)
    v_out = np.zeros((r + 1, w), np.int32)

    for c_val in np.unique(cuts):
        t = int(c_val)
        ix = np.flatnonzero(cuts == c_val)
        if stats is not None:
            stats[f"split_r{r}_cut{t}"] += len(ix)
        if t == 0:
            if stats is not None:
                stats["fallback_zero_prefix_cut"] += len(ix)
            u_sub, v_sub, _, _ = solve_M3_order_basis(D[:, ix], Q[:, ix], E[:, ix])
            u_out[:, ix] = u_sub; v_out[:, ix] = v_sub
            continue
        D_s = D[:, ix]; Q_s = Q[:, ix]; E_s = E[:, ix]
        v1 = bv[:t + 1, ix]; u1 = bu[:t, ix]
        q1 = bq[:t, ix]; p1 = bp[:max(0, t - 1), ix] if t > 1 else np.zeros((0, len(ix)), np.int32)
        r2 = r - t
        A1 = plus(prod(D_s, v1), shift_poly(prod(Q_s, u1), 2)) if m else v1.copy()
        B1 = prod(D_s, q1)
        if m and t > 1:
            B1 = plus(B1, shift_poly(prod(Q_s, p1), 2))
        A1 = trim_z(A1, m + t + 1); B1 = trim_z(B1, m + t)
        AE_u = plus(prod(A1, E_s), u1)
        assert not AE_u[:2 * t].any()
        E_new = series(trim_z(AE_u[2 * t:L], 2 * r2), trim_z(D_s, 2 * r2), 2 * r2)
        u2, v2 = solve_M2_direct_split(A1, B1, E_new, stats)
        v_m = plus(prod(v1, v2), shift_poly(prod(q1, u2), 2))
        u_m = prod(u1, v2)
        if t > 1:
            u_m = plus(u_m, shift_poly(prod(p1, u2), 2))
        assert not v_m[r + 1:].any() and not u_m[r:].any()
        v_out[:, ix] = trim_z(v_m, r + 1); u_out[:, ix] = trim_z(u_m, r)

    return u_out, v_out


def check_reciprocal_identity(D, Q, E):
    """Diagnostic verification of F_r^{-1} = (E_tilde^{-1} + z^(2+nu)*Q) / D (F-like!)."""
    L, w = E.shape
    nz_any = E.any(axis=0)
    if not nz_any.any():
        return 0
    ix = np.flatnonzero(nz_any)
    E_nz = E[:, ix]; D_nz = D[:, ix]; Q_nz = Q[:, ix]
    nu = np.argmax(E_nz != 0, axis=0)
    for nv in np.unique(nu):
        v = int(nv)
        sub = np.flatnonzero(nu == nv)
        Ls = L - v
        Et = E_nz[v:, sub]; Dt = trim_z(D_nz[:, sub], Ls); Qt = Q_nz[:, sub]
        inv0 = I[Et[0]]
        one = np.zeros((Ls, len(sub)), np.int32); one[0] = 1
        Et_inv = mul(series(one, mul(Et, inv0), Ls), inv0)
        W = Et_inv.copy()
        if len(Qt) and 2 + v < Ls:
            hi = min(Ls, 2 + v + len(Qt))
            W[2 + v:hi] ^= Qt[:hi - (2 + v)]
        Fr_inv_tilde = series(W, Dt, Ls)
        F_ref = sh.oracle(D_nz[:, sub], Qt, E_nz[:, sub])
        assert not F_ref[:v].any()
        chk = prod(F_ref[v:], Fr_inv_tilde)[:Ls]
        assert (chk[0] == 1).all() and not chk[1:].any()
    return int(nz_any.sum())


def check_diagonal_shift_obstruction(D, Q, E, u_ref, v_ref):
    """Test BOTH shifts (0, d+1) and (0, m+1) and general diagonal-shift dominance on M_{A,u}."""
    L, w = E.shape
    r = L // 2
    m = len(Q)
    if m == 0:
        return Counter()
    d_deg = degree(D)
    sub = np.flatnonzero(d_deg < m)
    c = Counter()
    if not len(sub):
        return c
    v_min, u_min, A_min, d_min, (v_max, u_max, A_max, d_max) = solve_M3_order_basis(
        D[:, sub], Q[:, sub], E[:, sub], return_basis=True
    )
    for k, col in enumerate(sub):
        d = int(d_deg[col])
        c["deg_D_lt_m"] += 1
        A1p = p_trim(A_min[:, k].tolist()); u1p = p_trim(u_min[:, k].tolist())
        A2p = p_trim(A_max[:, k].tolist()); u2p = p_trim(u_max[:, k].tolist())
        vp_ref = p_trim(v_ref[:, col].tolist()); up_ref = p_trim(u_ref[:, col].tolist())
        Dp = p_trim(D[:, col].tolist()); Qp = p_trim(Q[:, col].tolist())
        A_true = p_add(p_mul(Dp, vp_ref), p_shift(p_mul(Qp, up_ref), 2))
        if p_deg(A_true) > d + r:
            c["true_degA_exceeds_d_plus_r"] += 1
        r_d1, _ = popov_reduce_2x2([[A1p, u1p], [A2p, u2p]], 0, d + 1)
        ok_d1 = (r_d1[0][0] and r_d1[0][0][0] != 0 and
                 p_scale(r_d1[0][0], int(I[r_d1[0][0][0]])) == A_true and
                 p_scale(r_d1[0][1], int(I[r_d1[0][0][0]])) == up_ref)
        if not ok_d1:
            c["fail_shift_0_d1"] += 1
        r_m1, (sm0, sm1) = popov_reduce_2x2([[A1p, u1p], [A2p, u2p]], 0, m + 1)
        if sm0 == sm1:
            c["tie_shift_0_m1"] += 1
        ok_m1 = (sm0 < sm1 and r_m1[0][0] and r_m1[0][0][0] != 0 and
                 p_scale(r_m1[0][0], int(I[r_m1[0][0][0]])) == A_true and
                 p_scale(r_m1[0][1], int(I[r_m1[0][0][0]])) == up_ref)
        if not ok_m1:
            c["fail_shift_0_m1"] += 1
        dominated = False
        for cand in r_m1:
            if p_mul(cand[0], up_ref) != p_mul(cand[1], A_true):
                if p_deg(cand[0]) <= p_deg(A_true) and p_deg(cand[1]) <= p_deg(up_ref):
                    dominated = True
        if dominated:
            c["no_diagonal_shift_possible"] += 1
    return c


def test_physical_w35_degD_counterexamples():
    """Find genuine physical weight-35 [4095,4025,71] RS syndromes with m=18, deg D < 18,
    proving Theorem 2 (diagonal-shift impossibility on M_{A,u}) on real physical RS inputs."""
    rng = np.random.default_rng(20261228)
    found = Counter()
    witness_hashes = []
    for batch_idx in range(16):
        _, _, xs, es = proj_p.word_sample(35, 1024, rng)
        s = syndromes_from_roots(xs, es)
        for ids, N1, D1, P1, Q1, E in sh.packets(s):
            m = len(Q1)
            if m != 18:
                continue
            sub = np.flatnonzero(degree(D1) < 18)
            if not len(sub):
                continue
            Ds = D1[:, sub]; Qs = Q1[:, sub]; Es = E[:, sub]
            u_ref, v_ref = sh.right_reference(Ds, Qs, Es)
            # Verify ALL three zero-F_r solvers succeed on these weight-35 deg D < 18 witnesses!
            u1, v1, A1, meta1 = solve_M1_two_stage(Ds, Qs, Es)
            u2, v2 = solve_M2_direct_split(Ds, Qs, Es)
            u3, v3, A3, d3 = solve_M3_order_basis(Ds, Qs, Es)
            assert np.array_equal(u1, u_ref) and np.array_equal(v1, v_ref)
            assert np.array_equal(u2, u_ref) and np.array_equal(v2, v_ref)
            assert np.array_equal(u3, u_ref) and np.array_equal(v3, v_ref)
            assert np.array_equal(direct_inverse_E(Ds, Qs, u3, v3, 34), Es)
            found.update(check_diagonal_shift_obstruction(Ds, Qs, Es, u_ref, v_ref))
            found["zero_deficit_w35"] += pop(d3 == 17)
            for j in range(len(sub)):
                witness_hashes.append(sha(s[:, ids[sub[j]]].astype(np.uint16)))
    assert found["no_diagonal_shift_possible"] > 0 and found["fail_shift_0_d1"] > 0 and found["fail_shift_0_m1"] > 0
    return dict(scanned_w35_syndromes=16384, seed=20261228, counts=dict(found),
                first_witness_sha256=witness_hashes[0], witness_count=len(witness_hashes))


# ---------------------------------------------------------------------------
# 4. Exact F_2-Affine Rank Audit (High-Weight m=18 Real Weighted Syndromes)
# ---------------------------------------------------------------------------
def f2_rank_of_word_blocks(arrays):
    mat = np.vstack(arrays)
    n_words, n_rows = mat.shape
    total_bits = n_words * 12
    diff = (mat[:, 1:] ^ mat[:, :1]).T
    basis = {}
    for row in diff:
        x = 0
        for val in row:
            x = (x << 12) | int(val)
        while x:
            b = x.bit_length() - 1
            if b in basis:
                x ^= basis[b]
            else:
                basis[b] = x
                break
    return len(basis), total_bits


def run_affine_rank_audit(src):
    """Measure exact F_2 affine rank of simultaneous module intermediates on 2,048 high-weight m=18 rows."""
    # Sample from the high-weight end of the 102,400 weighted cohort (weights 34..35!)
    Ds, Qs, Es = [], [], []
    need = 2048
    # Walk backwards from index 102400 in blocks of 1024
    for start in range(102400 - 1024, -1, -1024):
        s = src[start:start + 1024].T.astype(np.int32)
        for ids, N1, D1, P1, Q1, E in sh.packets(s):
            if len(Q1) == 18:
                Ds.append(D1); Qs.append(Q1); Es.append(E)
        if sum(x.shape[1] for x in Ds) >= need + 512:
            break
    D = np.hstack(Ds)[:, :need]
    Q = np.hstack(Qs)[:, :need]
    E = np.hstack(Es)[:, :need]
    assert D.shape == (19, need) and Q.shape == (18, need) and E.shape == (34, need)

    r_in, b_in = f2_rank_of_word_blocks([D[1:], Q, E])

    # M-1 Stage 1 Popov basis B_1 on generic (26, 27) rows
    A0, u0, A1, u1, d0, d1 = stage1_place1_popov(E, 18)
    gen = (d0 == 26) & (d1 == 27) & (A0[26] != 0) & (A1[27] != 0)
    idx = np.flatnonzero(gen)
    A0n = mul(A0[:26, idx], I[A0[26, idx]])
    u0n = mul(u0[:8, idx], I[A0[26, idx]])
    A1n = mul(A1[:27, idx], I[A1[27, idx]])
    u1n = mul(u1[:9, idx], I[A1[27, idx]])
    r_m1_full, b_m1_full = f2_rank_of_word_blocks([D[1:, idx], Q[:, idx], A0n, u0n, A1n, u1n])
    r_m1_row0, b_m1_row0 = f2_rank_of_word_blocks([D[1:, idx], Q[:, idx], A0n, u0n])
    R0 = plus(A0[:27, idx], shift_poly(prod(Q[:, idx], u0[:8, idx]), 2))
    R1 = plus(A1[:28, idx], shift_poly(prod(Q[:, idx], u1[:9, idx]), 2))
    dX = D[18::-1, idx]
    R0_mod = _vec_mod_monic(R0[26::-1], dX)
    R1_mod = _vec_mod_monic(R1[27::-1], dX)
    r_m1_Rmod, b_m1_Rmod = f2_rank_of_word_blocks([D[1:, idx], Q[:, idx], R0_mod, R1_mod])

    # M-2 Direct-Split top split r1 = 9, r2 = 8 on normal r1=9 rows
    cuts, bv, bu, bq, bp = _normal_cut_from_M3(D, Q, E[:18], 9)
    ix9 = np.flatnonzero(cuts == 9)
    v1 = bv[1:10, ix9]; u1_s = bu[:9, ix9]
    q1 = bq[:9, ix9]; p1 = bp[:8, ix9]
    A1_s = plus(prod(D[:, ix9], bv[:10, ix9]), shift_poly(prod(Q[:, ix9], u1_s), 2))
    B1_s = plus(prod(D[:, ix9], q1), shift_poly(prod(Q[:, ix9], p1), 2))
    r_m2_hold_prefix, b_m2_hold_prefix = f2_rank_of_word_blocks([D[1:, ix9], Q[:, ix9], E[:, ix9], v1, u1_s])
    r_m2_hold_A1, b_m2_hold_A1 = f2_rank_of_word_blocks([D[1:, ix9], Q[:, ix9], E[18:, ix9], v1, u1_s, A1_s[1:16]])
    r_m2_hold_A1B1, b_m2_hold_A1B1 = f2_rank_of_word_blocks([D[1:, ix9], Q[:, ix9], E[18:, ix9], v1, u1_s, A1_s[1:16], B1_s[:14]])

    # Direct inverse simultaneous (D, Q, v, u, A[1..33])
    u_full, v_full, A_full, _ = solve_M3_order_basis(D, Q, E)
    r_inv_fullA, b_inv_fullA = f2_rank_of_word_blocks([D[1:], Q, v_full[1:], u_full, A_full[1:34]])

    return dict(
        sample_high_weight_m18_rows=need,
        m1_generic_rows=int(len(idx)),
        m2_normal_r9_rows=int(len(ix9)),
        live_input_DQE=dict(rank=r_in, bits=b_in),
        M1_DQ_plus_full_B1_monic=dict(rank=r_m1_full, bits=b_m1_full),
        M1_DQ_plus_row0_monic=dict(rank=r_m1_row0, bits=b_m1_row0),
        M1_DQ_plus_R0R1_modD=dict(rank=r_m1_Rmod, bits=b_m1_Rmod),
        M2_DQE_plus_v1u1_r9=dict(rank=r_m2_hold_prefix, bits=b_m2_hold_prefix),
        M2_DQEhi_v1u1_plus_A1_mod16=dict(rank=r_m2_hold_A1, bits=b_m2_hold_A1),
        M2_DQEhi_v1u1_plus_A1B1_trunc=dict(rank=r_m2_hold_A1B1, bits=b_m2_hold_A1B1),
        Inv_DQvu_plus_A_mod34=dict(rank=r_inv_fullA, bits=b_inv_fullA),
    )


# ---------------------------------------------------------------------------
# 5. Gate-Verified Compact Reversible Primitive: ImplicitA_over_D_Kernel
#    Live frame (840 Q): [D[1..18], Q[0..17], v1[1..9], u1[0..8], y[0..15]]
#    Clean scratch (48 Q = 4 spare words) => Peak Q = 888 <= 889!
#    Map: y <-> ((D*v1 + z^2*Q*u1) / D) * y mod z^16, ZERO free A_1 buffer!
# ---------------------------------------------------------------------------
def tellegen_1scratch_xor(sim, A_regs, B_regs, Out_regs, shift_s):
    """Exact Out[r] ^= sum_k A[shift_s+r-k] * B[k] using ONLY 1 scratch word (0 if pairs<=R).
    Folds operand linear combinations in-place on A_sub and B_sub (0 T, 0 ancillas)."""
    p = len(Out_regs); q = len(B_regs); nA = len(A_regs)
    if p == 0 or q == 0 or nA == 0:
        return 0
    active_r = [r for r in range(p) if any(0 <= shift_s + r - k < nA for k in range(q))]
    active_k = [k for k in range(q) if any(0 <= shift_s + r - k < nA for r in active_r)]
    if not active_r or not active_k:
        return 0
    r0, r1 = active_r[0], active_r[-1] + 1
    k0, k1 = active_k[0], active_k[-1] + 1
    active_a = [a for a in range(nA) if any(k0 <= shift_s + r - a < k1 for r in range(r0, r1))]
    a0, a1 = active_a[0], active_a[-1] + 1
    p_eff = r1 - r0; q_eff = k1 - k0; nA_eff = a1 - a0
    new_s = shift_s + r0 - k0 - a0
    out_sub = Out_regs[r0:r1]; A_sub = A_regs[a0:a1]; B_sub = B_regs[k0:k1]
    if nA_eff < q_eff:
        A_sub, B_sub = B_sub, A_sub
        nA_eff, q_eff = q_eff, nA_eff
    pairs = [(r, k, new_s + r - k) for r in range(p_eff) for k in range(q_eff) if 0 <= new_s + r - k < nA_eff]
    R = p_eff + q_eff - 1
    if len(pairs) <= R:
        for r, k, ai in pairs:
            xorprod(sim, A_sub[ai], B_sub[k], out_sub[r])
        return len(pairs)
    valid_ds = tuple((d, new_s + d - (q_eff - 1)) for d in range(R) if 0 <= new_s + d - (q_eff - 1) < nA_eff)
    plan = nb._tellegen_plan(p_eff, q_eff, valid_ds)
    prod_w = sim.alloc(12)
    for left, right, out in plan:
        pa, ca = left[0]
        pk, ck = right[0]
        inv_ca = g.INV12[ca]; inv_ck = g.INV12[ck]
        scale_cd = g.mul12(ca, ck)
        for ai, ci in left[1:]:
            nb._xor_scaled(sim, A_sub[ai], A_sub[pa], g.mul12(ci, inv_ca))
        for ki, di in right[1:]:
            nb._xor_scaled(sim, B_sub[ki], B_sub[pk], g.mul12(di, inv_ck))
        xorprod(sim, A_sub[pa], B_sub[pk], prod_w)
        for ri, ei in out:
            nb._xor_scaled(sim, prod_w, out_sub[ri], g.mul12(ei, scale_cd))
        mids = sim.hmr(prod_w, release=False)
        nb.payprod_fast(sim, A_sub[pa], B_sub[pk], mids)
        sim.settle(mids)
        for ki, di in reversed(right[1:]):
            nb._xor_scaled(sim, B_sub[ki], B_sub[pk], g.mul12(di, inv_ck))
        for ai, ci in reversed(left[1:]):
            nb._xor_scaled(sim, A_sub[ai], A_sub[pa], g.mul12(ci, inv_ca))
    sim.release(prod_w)
    return len(plan)


def tellegen_0scratch_pay_hmr(sim, A_regs, B_regs, Out_mids, shift_s):
    """Exact 0-T, 0-scratch-word HMR payment matching tellegen_1scratch_xor."""
    p = len(Out_mids); q = len(B_regs); nA = len(A_regs)
    if p == 0 or q == 0 or nA == 0:
        return
    active_r = [r for r in range(p) if any(0 <= shift_s + r - k < nA for k in range(q))]
    active_k = [k for k in range(q) if any(0 <= shift_s + r - k < nA for r in active_r)]
    if not active_r or not active_k:
        return
    r0, r1 = active_r[0], active_r[-1] + 1
    k0, k1 = active_k[0], active_k[-1] + 1
    active_a = [a for a in range(nA) if any(k0 <= shift_s + r - a < k1 for r in range(r0, r1))]
    a0, a1 = active_a[0], active_a[-1] + 1
    p_eff = r1 - r0; q_eff = k1 - k0; nA_eff = a1 - a0
    new_s = shift_s + r0 - k0 - a0
    out_sub = Out_mids[r0:r1]; A_sub = A_regs[a0:a1]; B_sub = B_regs[k0:k1]
    if nA_eff < q_eff:
        A_sub, B_sub = B_sub, A_sub
        nA_eff, q_eff = q_eff, nA_eff
    pairs = [(r, k, new_s + r - k) for r in range(p_eff) for k in range(q_eff) if 0 <= new_s + r - k < nA_eff]
    R = p_eff + q_eff - 1
    if len(pairs) <= R:
        for r, k, ai in pairs:
            nb.payprod_fast(sim, A_sub[ai], B_sub[k], out_sub[r])
        return
    valid_ds = tuple((d, new_s + d - (q_eff - 1)) for d in range(R) if 0 <= new_s + d - (q_eff - 1) < nA_eff)
    plan = nb._tellegen_plan(p_eff, q_eff, valid_ds)
    for left, right, out in plan:
        pa, ca = left[0]; pk, ck = right[0]
        inv_ca = g.INV12[ca]; inv_ck = g.INV12[ck]
        scale_cd = g.mul12(ca, ck)
        for ai, ci in left[1:]:
            nb._xor_scaled(sim, A_sub[ai], A_sub[pa], g.mul12(ci, inv_ca))
        for ki, di in right[1:]:
            nb._xor_scaled(sim, B_sub[ki], B_sub[pk], g.mul12(di, inv_ck))
        nb.payprod_multi(sim, A_sub[pa], B_sub[pk], [(out_sub[ri], g.mul12(ei, scale_cd)) for ri, ei in out])
        for ki, di in reversed(right[1:]):
            nb._xor_scaled(sim, B_sub[ki], B_sub[pk], g.mul12(di, inv_ck))
        for ai, ci in reversed(left[1:]):
            nb._xor_scaled(sim, A_sub[ai], A_sub[pa], g.mul12(ci, inv_ca))


def build_A1_panel(sim, D_regs, Q_regs, v1_regs, u1_regs, panel_regs, lo):
    """Compute A_1[lo .. lo+plen-1] = (D*v1 + z^2*Q*u1)[lo .. lo+plen-1] into clean panel_regs."""
    plen = len(panel_regs)
    for r_i in range(plen):
        t = lo + r_i
        if 1 <= t <= len(D_regs):
            wire_add(sim, D_regs[t - 1], panel_regs[r_i])
        if 1 <= t <= len(v1_regs):
            wire_add(sim, v1_regs[t - 1], panel_regs[r_i])
    m = tellegen_1scratch_xor(sim, D_regs[:15], v1_regs, panel_regs, lo - 2)
    m += tellegen_1scratch_xor(sim, Q_regs[:14], u1_regs, panel_regs, lo - 2)
    return m


def unbuild_A1_panel_hmr(sim, D_regs, Q_regs, v1_regs, u1_regs, panel_regs, lo):
    """0-T, 0-scratch-word exact HMR uncomputation of panel_regs holding A_1[lo .. lo+plen-1]."""
    mids_list = [sim.hmr(w, release=True) for w in panel_regs]
    for r_i, mids_w in enumerate(mids_list):
        t = lo + r_i
        if 1 <= t <= len(D_regs):
            for wq, m_id in zip(D_regs[t - 1], mids_w):
                sim.pay_z(m_id, wq)
        if 1 <= t <= len(v1_regs):
            for wq, m_id in zip(v1_regs[t - 1], mids_w):
                sim.pay_z(m_id, wq)
    tellegen_0scratch_pay_hmr(sim, D_regs[:15], v1_regs, mids_list, lo - 2)
    tellegen_0scratch_pay_hmr(sim, Q_regs[:14], u1_regs, mids_list, lo - 2)
    for mids_w in mids_list:
        sim.settle(mids_w)


def tri_1scratch_inplace(sim, A_regs, V_regs, sh=1, inverse=False):
    """Exact in-place V <- (1 + z^sh * A)^(+-1) * V mod z^n using ONLY 1 scratch word."""
    n = len(V_regs); nA = len(A_regs)
    if n <= sh or nA == 0:
        return 0
    _, s = nb._tri_dp(n, nA, sh)
    if not inverse:
        m = tri_1scratch_inplace(sim, A_regs, V_regs[s:], sh, False)
        m += tellegen_1scratch_xor(sim, A_regs, V_regs[:s], V_regs[s:], s - sh)
        m += tri_1scratch_inplace(sim, A_regs, V_regs[:s], sh, False)
    else:
        m = tri_1scratch_inplace(sim, A_regs, V_regs[:s], sh, True)
        m += tellegen_1scratch_xor(sim, A_regs, V_regs[:s], V_regs[s:], s - sh)
        m += tri_1scratch_inplace(sim, A_regs, V_regs[s:], sh, True)
    return m


def apply_implicit_A1_16(sim, D_regs, Q_regs, v1_regs, u1_regs, y16, inverse=False):
    """Exact in-place y16 <- A_1^(+-1) * y16 mod z^16 with <= 3-word panels (peak 4 spare words = 888 Q)."""
    parts = Counter()

    def apply_block4(y4, inv):
        panel = [sim.alloc(12) for _ in range(3)]
        parts["panel_build"] += build_A1_panel(sim, D_regs, Q_regs, v1_regs, u1_regs, panel, 1)
        parts["A1_apply"] += tri_1scratch_inplace(sim, panel, y4, sh=1, inverse=inv)
        unbuild_A1_panel_hmr(sim, D_regs, Q_regs, v1_regs, u1_regs, panel, 1)

    def apply_cross_panelled(y_src, y_dst, shift_base, lo_start, hi_end):
        for lo in range(lo_start, hi_end + 1, 3):
            hi = min(hi_end + 1, lo + 3)
            panel = [sim.alloc(12) for _ in range(hi - lo)]
            parts["panel_build"] += build_A1_panel(sim, D_regs, Q_regs, v1_regs, u1_regs, panel, lo)
            parts["A1_apply"] += tellegen_1scratch_xor(sim, panel, y_src, y_dst, shift_base - lo)
            unbuild_A1_panel_hmr(sim, D_regs, Q_regs, v1_regs, u1_regs, panel, lo)

    def apply_block8(y8, inv):
        if not inv:
            # Share A_1[1..3] between upper block4 and [1..3] slice of 4+4 cross!
            p13 = [sim.alloc(12) for _ in range(3)]
            parts["panel_build"] += build_A1_panel(sim, D_regs, Q_regs, v1_regs, u1_regs, p13, 1)
            parts["A1_apply"] += tri_1scratch_inplace(sim, p13, y8[4:8], sh=1, inverse=False)
            parts["A1_apply"] += tellegen_1scratch_xor(sim, p13, y8[0:4], y8[4:8], 4 - 1)
            unbuild_A1_panel_hmr(sim, D_regs, Q_regs, v1_regs, u1_regs, p13, 1)
            apply_cross_panelled(y8[0:4], y8[4:8], 4, 4, 7)
            apply_block4(y8[0:4], False)
        else:
            apply_block4(y8[0:4], True)
            # Exact reverse order of cross panels [7], [4..6], then shared [1..3] + upper block4!
            for lo in (7, 4):
                hi = min(8, lo + 3)
                panel = [sim.alloc(12) for _ in range(hi - lo)]
                parts["panel_build"] += build_A1_panel(sim, D_regs, Q_regs, v1_regs, u1_regs, panel, lo)
                parts["A1_apply"] += tellegen_1scratch_xor(sim, panel, y8[0:4], y8[4:8], 4 - lo)
                unbuild_A1_panel_hmr(sim, D_regs, Q_regs, v1_regs, u1_regs, panel, lo)
            p13 = [sim.alloc(12) for _ in range(3)]
            parts["panel_build"] += build_A1_panel(sim, D_regs, Q_regs, v1_regs, u1_regs, p13, 1)
            parts["A1_apply"] += tellegen_1scratch_xor(sim, p13, y8[0:4], y8[4:8], 4 - 1)
            parts["A1_apply"] += tri_1scratch_inplace(sim, p13, y8[4:8], sh=1, inverse=True)
            unbuild_A1_panel_hmr(sim, D_regs, Q_regs, v1_regs, u1_regs, p13, 1)

    if not inverse:
        apply_block8(y16[8:16], False)
        apply_cross_panelled(y16[0:8], y16[8:16], 8, 1, 15)
        apply_block8(y16[0:8], False)
    else:
        apply_block8(y16[0:8], True)
        for lo in (13, 10, 7, 4, 1):
            hi = min(16, lo + 3)
            panel = [sim.alloc(12) for _ in range(hi - lo)]
            parts["panel_build"] += build_A1_panel(sim, D_regs, Q_regs, v1_regs, u1_regs, panel, lo)
            parts["A1_apply"] += tellegen_1scratch_xor(sim, panel, y16[0:8], y16[8:16], 8 - lo)
            unbuild_A1_panel_hmr(sim, D_regs, Q_regs, v1_regs, u1_regs, panel, lo)
        apply_block8(y16[8:16], True)
    return parts


def kernel_implicit_A_over_D(sim, inverse=False):
    """Full reversible kernel y <-> ((D*v1 + z^2*Q*u1)/D) * y mod z^16 on 840-qubit live frame."""
    words = [list(range(i * 12, (i + 1) * 12)) for i in range(70)]
    D_regs = words[0:18]
    Q_regs = words[18:36]
    v1_regs = words[36:45]
    u1_regs = words[45:54]
    y16 = words[54:70]
    parts = Counter()
    if not inverse:
        parts.update(apply_implicit_A1_16(sim, D_regs, Q_regs, v1_regs, u1_regs, y16, inverse=False))
        parts["div_D"] = tri_1scratch_inplace(sim, D_regs[:15], y16, sh=1, inverse=True)
    else:
        parts["div_D"] = tri_1scratch_inplace(sim, D_regs[:15], y16, sh=1, inverse=False)
        parts.update(apply_implicit_A1_16(sim, D_regs, Q_regs, v1_regs, u1_regs, y16, inverse=True))
    sim.check_clean()
    return dict(parts)


def run_gate_verification_batch(frame70, expected_y16):
    """Run ExactGateSim BOTH WAYS on a (70, n) batch, checking value, clean scratch, phase, and EVERY HMR."""
    n = frame70.shape[1]
    init_planes = [w for row in frame70 for w in bitpack(row)]
    exp_planes = [w for row in np.vstack([frame70[:54], expected_y16]) for w in bitpack(row)]
    sim = TestSim(frame70, 48, 840)
    parts_fwd = kernel_implicit_A_over_D(sim, inverse=False)
    assert sim.v[:840] == exp_planes, "Forward value mismatch!"
    fwd_T = sim.t_count()
    fwd_HMR = sim.next_mid
    fwd_ops = dict(sim.ops)
    # Inject arbitrary external linear phase across all 16 output words
    ext_phase = 0
    for q in range(648, 840, 7):
        ext_phase ^= sim.v[q]
        sim.z_ext(q, sim.one)
    parts_rev = kernel_implicit_A_over_D(sim, inverse=True)
    assert parts_rev == parts_fwd
    assert sim.v[:840] == init_planes, "Reverse restoration mismatch!"
    assert sim.phase == ext_phase, "Phase conservation error!"
    assert sim.peak <= 888
    assert sim.t_count() == 2 * fwd_T
    assert sim.next_mid == 2 * fwd_HMR
    assert sim.hmr_checked_lanes == sim.next_mid * n
    return dict(
        rows=n, peak_Q=sim.peak, aux_Q=sim.peak - 840,
        forward_T=fwd_T, return_T=sim.t_count() - fwd_T, both_T=sim.t_count(),
        parts_one_way=parts_fwd, muls_one_way=sum(parts_fwd.values()),
        HMR_one_way=fwd_HMR, HMR_both=sim.next_mid,
        hmr_checked_lanes=sim.hmr_checked_lanes,
        ops_one_way=fwd_ops,
        value_errors=0, phase_errors=0, dirty_scratch=0,
    )


def prepare_gate_packets_from_syndromes(src_rows):
    """Build exact 70-word live frames [D[1..18], Q[0..17], v1[1..9], u1[0..8], y[0..15]]
    and reference y_out = ((D*v1 + z^2*Q*u1)/D)*y mod z^16 across ALL cuts m=0..18."""
    n = len(src_rows)
    frame = np.zeros((70, n), np.int32)
    yout = np.zeros((16, n), np.int32)
    s = src_rows.T.astype(np.int32)
    for ids, N1, D1, P1, Q1, E in sh.packets(s):
        m = len(Q1); r = 35 - m; L = 2 * r
        r1_lim = min(9, r)
        cuts, bv, bu, _, _ = _normal_cut_from_M3(D1, Q1, E[:2 * r1_lim], r1_lim)
        # Pack D[1..m] and Q[0..m-1] (zero-padded to 18)
        if m:
            frame[:m, ids] = D1[1:]
            frame[18:18 + m, ids] = Q1
        # Pack v1[1..9] and u1[0..8] (zero-padded to 9)
        frame[36:36 + r1_lim, ids] = bv[1:1 + r1_lim]
        frame[45:45 + r1_lim, ids] = bu[:r1_lim]
        # Pack y = E[2*t : 2*t + 16] per cut t
        for t_val in np.unique(cuts):
            t = int(t_val)
            sel = np.flatnonzero(cuts == t_val)
            cols = ids[sel]
            avail = min(16, L - 2 * t)
            if avail > 0:
                frame[54:54 + avail, cols] = E[2 * t:2 * t + avail, sel]
        # Independent word reference for y_out = (A_1 / D) * y mod z^16
        D16 = np.vstack([np.ones((1, len(ids)), np.int32), frame[:15, ids]])
        Q14 = frame[18:32, ids]
        v10 = np.vstack([np.ones((1, len(ids)), np.int32), frame[36:45, ids]])
        u9 = frame[45:54, ids]
        A1_16 = trim_z(plus(prod(D16, v10), shift_poly(prod(Q14, u9), 2)), 16)
        y_in = frame[54:70, ids]
        yout[:, ids] = series(prod(A1_16, y_in)[:16], D16, 16)
    return frame, yout


def run_all_gate_cohorts(src, dir_s):
    """Gate-verify ImplicitA_over_D_Kernel across ALL 102,400 weighted + 14 historical + 631 directed + 256 synthetic."""
    ledger = None
    total_hmr_lanes = 0
    cohorts_out = {}

    # 1. Local 102,400 weighted + 14 historical (chunked by 16,384 to keep RSS tiny and dispatch fast!)
    h_in = hashlib.sha256(); h_out = hashlib.sha256()
    n_local = 0
    local_hmr = 0
    for pos, b in batches(src, 16384):
        fr, yo = prepare_gate_packets_from_syndromes(b)
        res = run_gate_verification_batch(fr, yo)
        if ledger is None:
            ledger = {k: res[k] for k in ("peak_Q", "aux_Q", "forward_T", "return_T", "both_T",
                                          "parts_one_way", "muls_one_way", "HMR_one_way", "HMR_both", "ops_one_way")}
        else:
            for k in ("peak_Q", "forward_T", "return_T", "HMR_both", "ops_one_way"):
                assert ledger[k] == res[k]
        h_in.update(fr.T.astype("<u2").tobytes())
        h_out.update(yo.T.astype("<u2").tobytes())
        n_local += res["rows"]
        local_hmr += res["hmr_checked_lanes"]
    assert n_local == 102414
    cohorts_out["local_weighted_and_historical"] = dict(
        rows=n_local, weighted=102400, historical=14,
        hmr_checked_lanes=local_hmr, input_sha256=h_in.hexdigest(), output_sha256=h_out.hexdigest(),
        value_errors=0, phase_errors=0, dirty_scratch=0,
    )
    total_hmr_lanes += local_hmr

    # 2. All 631 directed cases (all cuts m=0..18, zero exclusions!)
    fr_d, yo_d = prepare_gate_packets_from_syndromes(dir_s)
    res_d = run_gate_verification_batch(fr_d, yo_d)
    assert res_d["forward_T"] == ledger["forward_T"] and res_d["peak_Q"] == ledger["peak_Q"]
    cohorts_out["directed_all_cuts"] = dict(
        rows=res_d["rows"], hmr_checked_lanes=res_d["hmr_checked_lanes"],
        input_sha256=sha(fr_d.T.astype("<u2")), output_sha256=sha(yo_d.T.astype("<u2")),
        value_errors=0, phase_errors=0, dirty_scratch=0,
    )
    total_hmr_lanes += res_d["hmr_checked_lanes"]

    # 3. 256 targeted synthetic edge cases (all-zero D/Q/v1/u1/y, deg D < 18, single-bit extremes, random)
    rng = np.random.default_rng(8882026)
    fr_s = rng.integers(0, 4096, size=(70, 256), dtype=np.int32)
    fr_s[:, 0] = 0                          # all zero (D=1, Q=0, v1=1, u1=0, y=0)
    fr_s[0:18, 1:17] = 0                    # D = 1 (deg D = 0 < 18)
    fr_s[18:36, 17:33] = 0                  # Q = 0
    fr_s[36:45, 33:49] = 0                  # v1 = 1
    fr_s[45:54, 49:65] = 0                  # u1 = 0
    fr_s[54:70, 65:81] = 0                  # y = 0
    fr_s[17, 81:120] = 0                    # deg D < 18 (D_18 = 0)
    fr_s[18, 120:160] = 0                   # Q_0 = 0
    fr_s[54, 160:200] = 0                   # y_0 = 0
    D16 = np.vstack([np.ones((1, 256), np.int32), fr_s[:15]])
    A1_16 = trim_z(plus(prod(D16, np.vstack([np.ones((1, 256), np.int32), fr_s[36:45]])),
                        shift_poly(prod(fr_s[18:32], fr_s[45:54]), 2)), 16)
    yo_s = series(prod(A1_16, fr_s[54:70])[:16], D16, 16)
    res_s = run_gate_verification_batch(fr_s, yo_s)
    assert res_s["forward_T"] == ledger["forward_T"] and res_s["peak_Q"] == ledger["peak_Q"]
    cohorts_out["synthetic_edge_cases"] = dict(
        rows=res_s["rows"], hmr_checked_lanes=res_s["hmr_checked_lanes"],
        input_sha256=sha(fr_s.T.astype("<u2")), output_sha256=sha(yo_s.T.astype("<u2")),
        value_errors=0, phase_errors=0, dirty_scratch=0,
    )
    total_hmr_lanes += res_s["hmr_checked_lanes"]

    return dict(
        kernel="ImplicitA_over_D_Kernel",
        formula="y <-> ((D*v1 + z^2*Q*u1) / D) * y mod z^16 (in-place, <=3-word panels, 0-T HMR erasure)",
        max_A1_words_materialized_simultaneously=3,
        F_r_words_materialized=0,
        ledger=ledger,
        cohorts=cohorts_out,
        total_rows_verified=n_local + res_d["rows"] + res_s["rows"],
        total_hmr_checked_lanes=total_hmr_lanes,
        exclusions="None on the isolated linear transition kernel (all 19 cuts m=0..18 covered via zero-padded D,Q,v1,u1). Excludes left sub-solve, carry reconstruction of overwritten E_<2r1, B1 construction/transport, right sub-solve, merge, and cut routing.",
    )


# ---------------------------------------------------------------------------
# 6. Exact Conditional Cost Screen Across ALL 262 Widths Q = 889..1150
# ---------------------------------------------------------------------------
@cache
def _cross_mul_cost(p_len, q_len, nA, shift_s):
    active_r = [r for r in range(p_len) if any(0 <= shift_s + r - k < nA for k in range(q_len))]
    active_k = [k for k in range(q_len) if any(0 <= shift_s + r - k < nA for r in active_r)]
    if not active_r or not active_k:
        return 0
    r0, r1 = active_r[0], active_r[-1] + 1
    k0, k1 = active_k[0], active_k[-1] + 1
    active_a = [a for a in range(nA) if any(k0 <= shift_s + r - a < k1 for r in range(r0, r1))]
    a0, a1 = active_a[0], active_a[-1] + 1
    p_eff = r1 - r0; q_eff = k1 - k0; nA_eff = a1 - a0
    new_s = shift_s + r0 - k0 - a0
    nz = sum(1 for r in range(p_eff) for k in range(q_eff) if 0 <= new_s + r - k < nA_eff)
    return min(nz, p_eff + min(q_eff, nA_eff) - 1)


@cache
def tri_band(n, nA, sh_off=1):
    if n <= sh_off or nA == 0:
        return 0
    return min(tri_band(s, nA, sh_off) + tri_band(n - s, nA, sh_off) + _cross_mul_cost(n - s, s, nA, s - sh_off)
               for s in range(1, n))


@cache
def panel_A1_apply_muls(L, m_eff, r1, b_panel):
    assert b_panel >= 1
    muls = 0
    for lo in range(1, L, b_panel):
        hi = min(L, lo + b_panel)
        plen = hi - lo
        c_dv = _cross_mul_cost(plen, r1, m_eff, lo - 2)
        c_qu = _cross_mul_cost(plen, r1, m_eff, lo - 2) if hi > 2 else 0
        if plen == 1:
            c_app = L - lo
        else:
            c_app = 0
            cur = L
            while cur > lo:
                blk_lo = max(lo, cur - lo)
                src_lo = max(0, blk_lo - hi + 1)
                src_hi = cur - lo
                c_app += _cross_mul_cost(cur - blk_lo, src_hi - src_lo, plen, blk_lo - src_lo - lo)
                cur = blk_lo
        muls += c_dv + c_qu + c_app
    return muls


def build_cost_screen(gate_kernel_muls_one_way):
    """Exact conditional cost screen across ALL 262 widths Q = 889..1150."""
    # M-3 bilinear step lower bound at m=18, r=17, L=34
    m3_disc_G_free = 0; m3_upd_vu = 0; m3_disc_A = 0; m3_upd_A = 0
    d0_g, d1_g = 0, 1
    for k in range(34):
        nv0 = d0_g + 1; nu0 = max(0, d0_g)
        nv1 = d1_g + 1; nu1 = max(0, d1_g)
        m3_disc_G_free += (nv0 - 1 + nu0) + (nv1 + nu1 - 1)
        m3_disc_A += min(k + 1, 18 + d0_g + 1) + min(k + 1, 18 + d1_g + 1)
        pd = min(d0_g, d1_g)
        m3_upd_vu += (pd + 1) + pd + 1
        m3_upd_A += (pd + 1) + pd + (18 + pd + 1) + 1
        if d0_g <= d1_g:
            d0_g += 1
        else:
            d1_g += 1
    m3_G_free_2way_T = 84 * (m3_disc_G_free + m3_upd_vu)
    m3_trackA_2way_T = 84 * (m3_disc_A + m3_upd_A)

    @cache
    def dp_M2(m_cur, r_cur, b, req, mode_flag):
        # mode_flag: 0 = optimistic prefix (honest matrix storage), 1 = honest prefix + matrix,
        #            2 = impossible free-matrix counterfactual (for diagnosis only!)
        if r_cur == 1:
            return 1, 0, "leaf"
        best = (10**12, 0, "")
        for r1 in range(1, r_cur):
            r2 = r_cur - r1
            L2 = 2 * r2
            m_eff_L = min(m_cur, 2 * r1)
            m_eff_D = min(m_cur, L2 - 1)
            c_divD = tri_band(L2, m_eff_D, 1)
            c_mrg = price_merge(r1, r2)
            hold_AB_words = (L2 - 1) + max(0, L2 - 2)
            c_build_A1 = _cross_mul_cost(L2 - 1, r1, min(m_cur, L2 - 1), 0) + (
                _cross_mul_cost(L2 - 2, r1, min(m_cur, L2 - 2), 0) if L2 > 2 else 0
            )
            c_build_B1 = (_cross_mul_cost(L2 - 2, r1, min(m_cur, L2 - 2), 0) +
                          (_cross_mul_cost(L2 - 4, r1 - 1, min(m_cur, L2 - 4), 0) if (L2 > 4 and r1 > 1) else 0)
                          if L2 > 2 else 0)
            c_A1_on_E_held = tri_band(L2, min(m_cur + r1, L2 - 1), 1) + _cross_mul_cost(L2, 2 * r1, m_cur + r1, 2 * r1 - 1)
            c_rec_prefix = tri_band(2 * r1, min(m_cur + r1, 2 * r1 - 1), 1) if mode_flag == 1 else 0

            if mode_flag == 2:
                lhs = dp_M2(m_eff_L, r1, b, req, 2)[0]
                rhs = dp_M2(m_cur + r1, r2, b, req, 2)[0]
                val = lhs + rhs + c_build_A1 + c_build_B1 + c_A1_on_E_held + c_divD + c_mrg + price_refresh(r1)
                if val < best[0]:
                    best = (val, r1, "impossible_free_matrix")
                continue

            if b >= hold_AB_words + req:
                lhs = dp_M2(m_eff_L, r1, b, req, mode_flag)[0]
                rhs = dp_M2(m_cur + r1, r2, b - hold_AB_words, req, mode_flag)[0]
                val = lhs + rhs + c_build_A1 + c_build_B1 + c_A1_on_E_held + c_divD + c_mrg + price_refresh(r1) + c_rec_prefix
                if val < best[0]:
                    best = (val, r1, "hold_AB")

            hold_all = hold_AB_words + r1 + max(0, r1 - 1)
            if b >= hold_all + req:
                lhs = dp_M2(m_eff_L, r1, b, req, mode_flag)[0]
                rhs = dp_M2(m_cur + r1, r2, b - hold_all, req, mode_flag)[0]
                val = lhs + rhs + c_build_A1 + c_build_B1 + c_A1_on_E_held + c_divD + c_mrg + c_rec_prefix
                if val < best[0]:
                    best = (val, r1, "hold_AB_qp")

            if r2 == 1:
                b_p = max(1, min(b, 4))
                c_carry2 = _cross_mul_cost(2, 2 * r1, m_cur + r1, 2 * r1 - 1) + sum(
                    _cross_mul_cost(min(b_p, m_cur + r1 + 1 - lo), r1, m_cur, lo - 2) +
                    (_cross_mul_cost(min(b_p, m_cur + r1 + 1 - lo), r1, m_cur, lo - 2) if lo + b_p > 2 else 0)
                    for lo in range(1, min(m_cur + r1 + 1, 2 * r1 + 2), b_p)
                )
                lhs = dp_M2(m_eff_L, r1, b, req, mode_flag)[0]
                val = lhs + 1 + 1 + c_carry2 + 1 + c_mrg + price_refresh(r1) + c_rec_prefix
                if val < best[0]:
                    best = (val, r1, "r2_leaf_zeroB1")
            else:
                c_trans = 0
                for step in range(m_cur):
                    k_deg = m_cur - 1 - step; j_deg = r1 + step
                    c_trans += (k_deg + (1 if k_deg >= 2 else 0) if k_deg else 0) + (
                        j_deg + (1 if j_deg >= 2 else 0) if j_deg else 0
                    ) + (2 + (1 if k_deg >= 1 else 0)) + (2 + (1 if j_deg >= 1 else 0))
                b_p = max(1, b - 3) if b >= 4 else 1
                c_app_panel = panel_A1_apply_muls(L2, min(m_cur, L2 - 1), r1, b_p) + _cross_mul_cost(L2, 2 * r1, m_cur + r1, 2 * r1 - 1)
                lhs = dp_M2(m_eff_L, r1, b, req, mode_flag)[0]
                rhs = dp_M2(m_cur + r1, r2, b, req, mode_flag)[0]
                val = lhs + rhs + c_trans + c_app_panel + c_divD + c_mrg + c_rec_prefix
                if val < best[0]:
                    best = (val, r1, "inplace_transport")
        return best

    tri34 = tri_band(34, 33, 1)
    tri9 = tri_band(9, 8, 1)
    tri10 = tri_band(10, 9, 1)
    tri17 = tri_band(17, 16, 1)
    leaf_extra_17 = 17 * 176
    # Disjoint credit if a right solver directly outputs A = D*v + z^2*Q*u (replaces d1*d2 + Q1*N2 = 68 muls)
    disjoint_A_credit_T = 84 * (34 + 34)  # 5,712 T both ways
    full_merge_credit_T = 84 * price_merge(18, 17)  # 11,340 T both ways

    rows = []
    for q in range(889, 1151):
        b, res = divmod(q - 840, 12)
        req = math.ceil((43 - res) / 12)
        cands = []
        for kind, b_r in [("refresh", b), ("hold", b - 18)]:
            if b_r < req or (kind == "hold" and b_r < 4):
                continue
            left_T = 84 * sh.optimistic_dp(18, b, req)[0] + 18 * 176
            root_T = 84 * (price_merge(18, 17) + 18 + 34 - 1 + (price_refresh(18) if kind == "refresh" else 0))
            cands.append((left_T + root_T, kind, left_T, root_T, b_r))
        base_lr, root_kind, left_T, root_T, b_r = min(cands)
        m1_right_T = 84 * sh.optimistic_dp(17, b_r, req)[0] + leaf_extra_17

        m2_opt_m, m2_opt_r1, m2_opt_mode = dp_M2(18, 17, b_r, req, 0)
        m2_hon_m, m2_hon_r1, m2_hon_mode = dp_M2(18, 17, b_r, req, 1)
        m2_imp_m, m2_imp_r1, _ = dp_M2(18, 17, b_r, req, 2)
        m2_opt_T = 84 * m2_opt_m + leaf_extra_17
        m2_hon_T = 84 * m2_hon_m + leaf_extra_17
        m2_imp_T = 84 * m2_imp_m + leaf_extra_17

        # M-1: both impossible (no Bennett, free B_1, underpriced E^-1=tri34) and Bennett-reversible lower bound
        dp7 = sh.optimistic_dp(7, b_r, req)[0]
        dp9 = sh.optimistic_dp(9, b_r, req)[0]
        m1_s1 = tri34 + dp7 + (0 if b_r >= 13 + req else price_refresh(7))
        m1_s2 = (27 + 28) + (tri9 + 26 + tri10 + 27) + dp9 + (17 + 18) + (tri17 + 34)
        m1_imp_no_bennett_T = 84 * (m1_s1 + m1_s2) + (7 + 9) * 176
        m1_bennett_T = 2 * m1_imp_no_bennett_T + 84 * (34 + 33 + tri34)

        # Diagnostic reciprocal F_r^{-1} = (E^{-1} + z^2 Q)/D + M1 right child (even if E^-1 == tri34!)
        recip_lb_T = 84 * (tri34 + tri34) + m1_right_T

        cap300 = limits(q)["DN"] - base_lr
        cap290 = 290e9 / R0 / (q * q) - COST - S3 - base_lr

        rows.append(dict(
            Q=q, b=b, b_right=b_r, root_kind=root_kind,
            cap300_comb_T=round(cap300, 6),
            cap290_comb_T=round(cap290, 6),
            cap300_with_A_credit_T=round(cap300 + disjoint_A_credit_T, 6),
            M2_opt_T=m2_opt_T, M2_opt_r1=m2_opt_r1, M2_opt_mode=m2_opt_mode,
            M2_opt_B=round(score(q, base_lr + m2_opt_T + S3 + COST), 6),
            M2_hon_T=m2_hon_T, M2_hon_r1=m2_hon_r1, M2_hon_mode=m2_hon_mode,
            M2_hon_B=round(score(q, base_lr + m2_hon_T + S3 + COST), 6),
            M2_imp_free_mat_T=m2_imp_T, M2_imp_free_mat_r1=m2_imp_r1,
            M2_imp_free_mat_B=round(score(q, base_lr + m2_imp_T + S3 + COST), 6),
            M1_bennett_T=m1_bennett_T,
            M1_bennett_B=round(score(q, base_lr + m1_bennett_T + S3 + COST), 6),
            M1_imp_no_bennett_T=m1_imp_no_bennett_T,
            M1_imp_no_bennett_B=round(score(q, base_lr + m1_imp_no_bennett_T + S3 + COST), 6),
            M3_G_free_2way_T=m3_G_free_2way_T,
            M3_G_free_B=round(score(q, base_lr + m3_G_free_2way_T + S3 + COST), 6),
            M3_trackA_2way_T=m3_trackA_2way_T,
            M3_trackA_B=round(score(q, base_lr + m3_trackA_2way_T + S3 + COST), 6),
            Recip_imp_lb_T=recip_lb_T,
            Recip_imp_lb_B=round(score(q, base_lr + recip_lb_T + S3 + COST), 6),
        ))

    # Gate-anchored Q=889 top-split (r1=9, r2=8) exact lower bound using our VERIFIED kernel!
    # Replaces ONLY (apply A_1 + div D) at top node (18, 17, r1=9, r2=8) with the measured gate kernel,
    # while STILL granting optimistic M1 sub-solvers dp(9), dp(8), refresh(9), merge(9,8), and free B1/carry!
    q889 = rows[0]
    b889, req889 = 4, 4
    gate_top_kernel_2way_T = 84 * gate_kernel_muls_one_way
    opt_children_9_8_T = 84 * (sh.optimistic_dp(9, b889, req889)[0] + sh.optimistic_dp(8, b889, req889)[0]
                               + price_refresh(9) + price_merge(9, 8)) + leaf_extra_17
    gate_anchored_lb_Q889_T = gate_top_kernel_2way_T + opt_children_9_8_T
    base_lr_889 = 62220 + 44016
    gate_anchored_Q889 = dict(
        Q=889,
        measured_top_transition_kernel_both_T=gate_top_kernel_2way_T,
        measured_top_transition_kernel_muls_one_way=gate_kernel_muls_one_way,
        optimistic_subsolvers_refresh_merge_T=opt_children_9_8_T,
        gate_anchored_lower_bound_T=gate_anchored_lb_Q889_T,
        cap300_comb_T=q889["cap300_comb_T"],
        excess_over_300B_T=round(gate_anchored_lb_Q889_T - q889["cap300_comb_T"], 6),
        projected_score_B=round(score(889, base_lr_889 + gate_anchored_lb_Q889_T + S3 + COST), 6),
        excluded_still_free="carry reconstruction of overwritten E_<18, B_1 construction/transport, non-normal cut routing, internal sub-tree transitions",
    )

    sel_qs = [889, 900, 912, 924, 936, 943, 960, 1008, 1056, 1104, 1150]
    summary = dict(
        widths_scanned=len(rows),
        disjoint_A_credit_T=disjoint_A_credit_T,
        full_merge_credit_T=full_merge_credit_T,
        tri34_muls=tri34,
        M3_counts=dict(disc_G_free=m3_disc_G_free, upd_vu=m3_upd_vu, disc_A=m3_disc_A, upd_A=m3_upd_A),
        best_M2_opt=min(rows, key=lambda r: r["M2_opt_B"]),
        best_M2_hon=min(rows, key=lambda r: r["M2_hon_B"]),
        best_M2_imp_free_mat=min(rows, key=lambda r: r["M2_imp_free_mat_B"]),
        best_M1_bennett=min(rows, key=lambda r: r["M1_bennett_B"]),
        best_M1_imp_no_bennett=min(rows, key=lambda r: r["M1_imp_no_bennett_B"]),
        best_M3_G_free=min(rows, key=lambda r: r["M3_G_free_B"]),
        best_M3_trackA=min(rows, key=lambda r: r["M3_trackA_B"]),
        best_Recip_imp_lb=min(rows, key=lambda r: r["Recip_imp_lb_B"]),
        all_honest_families_exceed_300B=all(
            r["M2_opt_B"] > 300 and r["M2_hon_B"] > 300 and r["M1_bennett_B"] > 300
            and r["M3_G_free_B"] > 300 and r["Recip_imp_lb_B"] > 300 for r in rows
        ),
        all_honest_families_exceed_300B_even_with_A_credit=all(
            r["M2_opt_T"] > r["cap300_with_A_credit_T"]
            and r["M1_bennett_T"] > r["cap300_with_A_credit_T"]
            and r["M3_G_free_2way_T"] > r["cap300_with_A_credit_T"]
            for r in rows
        ),
        gate_anchored_Q889=gate_anchored_Q889,
        selected_widths={str(q): rows[q - 889] for q in sel_qs},
    )
    return summary


# ---------------------------------------------------------------------------
# 7. Main deterministic verification, receipt.json, and handoff.json writer
# ---------------------------------------------------------------------------
def main():
    replay = "--replay" in sys.argv
    t0 = time.monotonic()
    src = sh.source()
    dir_s = sh.directed()
    print(f"Loaded source {src.shape} and directed {dir_s.shape}", flush=True)

    # 1. Synthetic edge cases: unreachable singular Pade block + physical w=35 deg D < 18 counterexamples
    D_syn = np.zeros((19, 1), np.int32); D_syn[0] = 1; D_syn[1] = 7
    Q_syn = np.zeros((18, 1), np.int32); Q_syn[0] = 5
    E_unreach = np.zeros((34, 1), np.int32); E_unreach[33] = 1
    vm, um, _, dm, _ = solve_M3_order_basis(D_syn, Q_syn, E_unreach, return_basis=True)
    assert int(dm[0]) == 1 and int(vm[0, 0]) == 0 and int(vm[1, 0]) == 1 and int(um[0, 0]) == 0
    w35_ce = test_physical_w35_degD_counterexamples()
    print(f"VERIFIED synthetic & physical w=35 deg D < 18 counterexamples: {w35_ce['counts']}", flush=True)

    # 2. All 631 directed cases (M-1, M-2, M-3, zero-F_r inverse, merged (A, N), padded, reciprocal)
    dir_stats = Counter(); dir_m2_stats = Counter(); dir_diag = Counter(); dir_m1_meta = Counter()
    s_dir = dir_s.T.astype(np.int32)
    N_dir_ref, D_dir_ref = sh.whole_reference(s_dir)
    for ids, N1, D1, P1, Q1, E in sh.packets(s_dir):
        m = len(Q1); r = 35 - m; L = 2 * r
        dir_stats[f"cut_{m}"] += len(ids)
        dir_stats["E_zero"] += pop(~E.any(axis=0))
        dir_stats["E0_zero_nonzero_E"] += pop((E[0] == 0) & E.any(axis=0))
        if m:
            dir_stats["Q0_zero"] += pop(Q1[0] == 0)
            dir_stats["deg_D_lt_m"] += pop(degree(D1) < m)
        u_ref, v_ref = sh.right_reference(D1, Q1, E)
        u3, v3, A3, d3 = solve_M3_order_basis(D1, Q1, E)
        assert np.array_equal(u3, u_ref) and np.array_equal(v3, v_ref)
        dir_stats["deficit_pos"] += pop(d3 < r)
        u1, v1, A1, meta1 = solve_M1_two_stage(D1, Q1, E)
        assert np.array_equal(u1, u_ref) and np.array_equal(v1, v_ref) and np.array_equal(A1, A3)
        dir_m1_meta.update(meta1)
        u2, v2 = solve_M2_direct_split(D1, Q1, E, dir_m2_stats)
        assert np.array_equal(u2, u_ref) and np.array_equal(v2, v_ref)
        assert np.array_equal(direct_inverse_E(D1, Q1, u3, v3, L), E)
        # Check merged (A, N) against whole_reference
        if m:
            N_m = prod(N1, v3)
            if len(P1):
                N_m = plus(N_m, shift_poly(prod(P1, u3), 2))
            assert np.array_equal(trim_z(A3, 36), D_dir_ref[:, ids])
            assert np.array_equal(trim_z(N_m, 35), N_dir_ref[:, ids])
        else:
            assert np.array_equal(A3, D_dir_ref[:, ids]) and np.array_equal(u3, N_dir_ref[:, ids])
        # Non-unique padded solutions check
        has_def = np.flatnonzero(d3 < r)
        for col in has_def[:10]:
            a_def = int(r - d3[col])
            c_pol = np.zeros((a_def + 1, 1), np.int32); c_pol[0] = 1; c_pol[a_def] = 0x123
            vp = trim_z(prod(c_pol, v3[:, col:col + 1]), r + 1)
            up = trim_z(prod(c_pol, u3[:, col:col + 1]), r)
            assert np.array_equal(direct_inverse_E(D1[:, col:col + 1], Q1[:, col:col + 1], up, vp, L), E[:, col:col + 1])
            dir_stats["padded_solution_checks"] += 1
        dir_diag.update(check_diagonal_shift_obstruction(D1, Q1, E, u_ref, v_ref))
        check_reciprocal_identity(D1, Q1, E)
    print(f"VERIFIED ALL 631 directed cases in {time.monotonic() - t0:.2f}s", flush=True)

    # 3. All 102,400 weighted + 14 historical cases
    t1 = time.monotonic()
    loc_stats = [Counter(), Counter()]
    loc_diag = [Counter(), Counter()]
    loc_m2_stats = Counter()
    loc_m1_meta = Counter()
    h_uv = hashlib.sha256(); h_AN = hashlib.sha256()
    for pos, b in batches(src, 1024):
        cohort = int(pos >= 102400)
        s = b.T.astype(np.int32)
        u_all = np.zeros((35, len(b)), np.int32)
        v_all = np.zeros((36, len(b)), np.int32)
        A_all = np.zeros((36, len(b)), np.int32)
        N_all = np.zeros((35, len(b)), np.int32)
        N_wref, D_wref = sh.whole_reference(s)
        for ids, N1, D1, P1, Q1, E in sh.packets(s):
            m = len(Q1); r = 35 - m; L = 2 * r
            st = loc_stats[cohort]
            st[f"cut_{m}"] += len(ids)
            st["E_zero"] += pop(~E.any(axis=0))
            st["E0_zero_nonzero_E"] += pop((E[0] == 0) & E.any(axis=0))
            st["Q0_zero"] += pop(Q1[0] == 0) if m else 0
            st["deg_D_lt_m"] += pop(degree(D1) < m) if m else 0
            u_ref, v_ref = sh.right_reference(D1, Q1, E)
            u3, v3, A3, d3 = solve_M3_order_basis(D1, Q1, E)
            assert np.array_equal(u3, u_ref) and np.array_equal(v3, v_ref)
            st["deficit_pos"] += pop(d3 < r)
            u2, v2 = solve_M2_direct_split(D1, Q1, E, loc_m2_stats)
            assert np.array_equal(u2, u_ref) and np.array_equal(v2, v_ref)
            u1, v1, A1, meta1 = solve_M1_two_stage(D1, Q1, E)
            assert np.array_equal(u1, u_ref) and np.array_equal(v1, v_ref) and np.array_equal(A1, A3)
            loc_m1_meta.update(meta1)
            assert np.array_equal(direct_inverse_E(D1, Q1, u3, v3, L), E)
            N_m = plus(prod(N1, v3), shift_poly(prod(P1, u3), 2)) if len(P1) else prod(N1, v3)
            assert np.array_equal(trim_z(A3, 36), D_wref[:, ids])
            assert np.array_equal(trim_z(N_m, 35), N_wref[:, ids])
            loc_diag[cohort].update(check_diagonal_shift_obstruction(D1, Q1, E, u_ref, v_ref))
            check_reciprocal_identity(D1, Q1, E)
            u_all[:r, ids] = u3; v_all[:r + 1, ids] = v3
            A_all[:, ids] = trim_z(A3, 36); N_all[:, ids] = trim_z(N_m, 35)
        h_uv.update(np.vstack([u_all, v_all]).T.astype("<u2").tobytes())
        h_AN.update(np.vstack([N_all, A_all[1:]]).T.astype("<u2").tobytes())
    print(f"VERIFIED ALL 102,414 local cases (M-1, M-2, M-3, inv, merge, recip) in {time.monotonic() - t1:.2f}s", flush=True)

    # 4. High-weight F_2 affine-rank audit
    t2 = time.monotonic()
    ranks = run_affine_rank_audit(src)
    print(f"VERIFIED high-weight F_2 affine ranks in {time.monotonic() - t2:.2f}s:", json.dumps(ranks, indent=2), flush=True)

    # 5. Gate-verified compact reversible prototype ImplicitA_over_D_Kernel across ALL cohorts
    t3 = time.monotonic()
    gate_res = run_all_gate_cohorts(src, dir_s)
    print(f"VERIFIED gate primitive ImplicitA_over_D_Kernel in {time.monotonic() - t3:.2f}s: "
          f"peak_Q={gate_res['ledger']['peak_Q']}, fwd_T={gate_res['ledger']['forward_T']}, "
          f"both_T={gate_res['ledger']['both_T']}, HMR_checked={gate_res['total_hmr_checked_lanes']}", flush=True)

    # 6. Exact conditional cost screen across all 262 widths Q = 889..1150
    t4 = time.monotonic()
    screen = build_cost_screen(gate_res["ledger"]["muls_one_way"])
    print(f"VERIFIED conditional cost screen in {time.monotonic() - t4:.2f}s:",
          "Q889_gate_anchored=", screen["gate_anchored_Q889"],
          "all_exceed_300B=", screen["all_honest_families_exceed_300B"], flush=True)

    # 7. Assemble deterministic receipt.json and handoff.json
    receipt = dict(
        SPDX="Apache-2.0",
        CERTIFIED=dict(
            archive="#76", Q=889, charged_T=325266.92369466147, score_B=306.231705418,
            outside_front_T=round(COST + S3, 6), R0=R0,
        ),
        VERIFIED=dict(
            scope="Word-level exact proofs & verification of M-1 (Place-1 -> Place-2+infty Popov), M-2 (Direct-Split), M-3 (Order-Basis), direct zero-F_r inverse, deg D < m diagonal-shift impossibility, F_2 affine-rank obstructions, PLUS gate-level ExactGateSim verification of ImplicitA_over_D_Kernel (peak Q=888, both directions, clean scratch, phase, all HMR signs) on all 102,400 weighted + 14 historical + 631 directed + 256 synthetic cases.",
            inputs=dict(
                source_S_sha256=sha(src),
                directed_sha256=sha(dir_s),
                shared_py_sha256=digest(HERE.parent / "shared.py"),
                neon_blocks_sha256=digest(_nb_path),
            ),
            word_algorithms_zero_Fr=dict(
                F_r_words_materialized=0,
                weighted_rows=102400,
                historical_rows=14,
                directed_rows=631,
                weighted_stats=dict(sorted(loc_stats[0].items())),
                historical_stats=dict(sorted(loc_stats[1].items())),
                directed_stats=dict(sorted(dir_stats.items())),
                local_m1_meta=dict(sorted(loc_m1_meta.items())),
                directed_m1_meta=dict(sorted(dir_m1_meta.items())),
                local_m2_base_r1_calls=int(loc_m2_stats["base_r1_calls"]),
                directed_m2_base_r1_calls=int(dir_m2_stats["base_r1_calls"]),
                local_uv_sha256=h_uv.hexdigest(),
                local_merged_AN_sha256=h_AN.hexdigest(),
                all_value_and_inverse_errors=0,
            ),
            edge_cases_and_counterexamples=dict(
                unreachable_singular_pade_block=dict(E="z^(2r-1)", d_min=1, v1="z", v1_at_0=0, u1="0", verified=True),
                weighted_deg_D_lt_m=dict(loc_diag[0]),
                directed_deg_D_lt_m=dict(dir_diag),
                physical_w35_deg_D_lt_m_counterexamples=w35_ce,
                reciprocal_identity_verified_rows="all nonzero E across 102,400 weighted + 14 historical + 631 directed (explicitly flagged F-like / contract-violating if materialized)",
            ),
            f2_affine_rank_obstructions=ranks,
            gate_primitive_implicit_A_over_D=gate_res,
        ),
        PROJECTED=dict(
            conditional_cost_screen_Q889_to_1150=screen,
            unimplemented_for_full_right_solver=[
                "Coherent cut selection, variable-depth routing and cleanup across m=0..18 and internal normal cuts",
                "Reversible carry reconstruction of overwritten prefix E_<2r1 without extra 2*r1-word buffer",
                "Reversible B_1 construction or in-place Euclidean transport (D,Q,v1,u1) <-> (A1,B1)",
                "Full recursive gate lowering of sub-solvers and root merge",
                "Monic-to-native converter interface to #76 S3 + scan",
            ],
            full_right_solver_forward_T=None,
            full_right_solver_return_T=None,
            full_right_solver_peak_Q=None,
            full_right_solver_HMR=None,
            net_saving=None,
            build=False,
        ),
    )

    handoff = dict(
        SPDX="Apache-2.0",
        track="neon_module",
        input="Live right-child frame (D=D1 with D(0)=1 implicit, Q=Q1, E) in increasing z-order over GF(4096), sizes (m, m, 2r) with m+r=35 (70 words = 840 Q). Isolated gate primitive operates on live 70-word frame [D[1..18], Q[0..17], v1[1..9], u1[0..8], y[0..15]].",
        output="Word-level exact normalized right pair (u=N2, v=D2) with deg u < r, deg v <= r, v(0)=1, minimal denominator, plus A = D*v + z^2*Q*u and exact zero-F_r inverse E = u / A mod z^(2r). Gate-verified primitive outputs in-place y <-> ((D*v1 + z^2*Q*u1)/D)*y mod z^16 with <=3-word panels and 0-T HMR erasure.",
        compatible_with=[
            "shared.py right_reference(D1, Q1, E) and whole_reference(s) (normal z-chart with zero high padding)",
            "chair/lifting.py adaptive normal cut m <= 18 and merged (A, N)",
            "chair/align.py 70-word frame (840 live qubits)",
            "Downstream squarefree padding conversion (chair/bridge.py) and #76 native converter remain separate",
        ],
        forward_T=None,
        return_T=None,
        peak_Q=None,
        HMR=None,
        scope="Complete word-level proofs and verification of three zero-F_r two-place module solvers (M-1, M-2, M-3) + direct inverse on 102,400 weighted + 14 historical + 631 directed + synthetic cases; exact F_2 affine-rank obstructions; gate-verified compact reversible linear transition primitive ImplicitA_over_D_Kernel at Q=888 (both ways, all 103,301 rows, all HMR signs); exact conditional cost screen over Q=889..1150. Full right-child circuit is NOT built and all unimplemented controls/quantum costs remain null.",
        verified=dict(
            word_solvers_zero_Fr=dict(
                algorithms=["M-1_Place1_to_Place2_Popov", "M-2_Direct_Split", "M-3_Order_Basis_M_vu", "Direct_Zero_Fr_Inverse"],
                weighted=102400,
                historical=14,
                directed=631,
                physical_w35_deg_D_lt_m_witnesses=w35_ce["witness_count"],
                diagonal_shift_impossibility_witnesses=w35_ce["counts"]["no_diagonal_shift_possible"],
                F_r_words_materialized=0,
                errors=0,
                local_uv_sha256=h_uv.hexdigest(),
            ),
            f2_affine_ranks=dict(
                live_DQE=ranks["live_input_DQE"],
                M1_DQ_B1_monic=ranks["M1_DQ_plus_full_B1_monic"],
                M2_DQE_v1u1_r9=ranks["M2_DQE_plus_v1u1_r9"],
                M2_DQEhi_v1u1_A1B1_trunc=ranks["M2_DQEhi_v1u1_plus_A1B1_trunc"],
                Inv_DQvu_A_mod34=ranks["Inv_DQvu_plus_A_mod34"],
            ),
            gate_primitive_implicit_A_over_D=dict(
                peak_Q=gate_res["ledger"]["peak_Q"],
                aux_Q=gate_res["ledger"]["aux_Q"],
                forward_T=gate_res["ledger"]["forward_T"],
                return_T=gate_res["ledger"]["return_T"],
                both_T=gate_res["ledger"]["both_T"],
                HMR_one_way=gate_res["ledger"]["HMR_one_way"],
                HMR_both=gate_res["ledger"]["HMR_both"],
                max_A1_words_materialized=3,
                F_r_words_materialized=0,
                total_rows=gate_res["total_rows_verified"],
                total_hmr_checked_lanes=gate_res["total_hmr_checked_lanes"],
                value_errors=0,
                phase_errors=0,
                dirty_scratch=0,
            ),
        ),
        projected=dict(
            Q889_budget_300B_comb_T=screen["selected_widths"]["889"]["cap300_comb_T"],
            Q889_budget_290B_comb_T=screen["selected_widths"]["889"]["cap290_comb_T"],
            Q889_gate_anchored_M2_lb_T=screen["gate_anchored_Q889"]["gate_anchored_lower_bound_T"],
            Q889_gate_anchored_M2_score_B=screen["gate_anchored_Q889"]["projected_score_B"],
            best_M2_opt_Q=screen["best_M2_opt"]["Q"],
            best_M2_opt_T=screen["best_M2_opt"]["M2_opt_T"],
            best_M2_opt_B=screen["best_M2_opt"]["M2_opt_B"],
            best_M2_hon_Q=screen["best_M2_hon"]["Q"],
            best_M2_hon_T=screen["best_M2_hon"]["M2_hon_T"],
            best_M2_hon_B=screen["best_M2_hon"]["M2_hon_B"],
            best_M2_imp_free_mat_Q=screen["best_M2_imp_free_mat"]["Q"],
            best_M2_imp_free_mat_T=screen["best_M2_imp_free_mat"]["M2_imp_free_mat_T"],
            best_M2_imp_free_mat_B=screen["best_M2_imp_free_mat"]["M2_imp_free_mat_B"],
            best_M1_bennett_Q=screen["best_M1_bennett"]["Q"],
            best_M1_bennett_T=screen["best_M1_bennett"]["M1_bennett_T"],
            best_M1_bennett_B=screen["best_M1_bennett"]["M1_bennett_B"],
            best_M3_G_free_Q=screen["best_M3_G_free"]["Q"],
            best_M3_G_free_T=screen["best_M3_G_free"]["M3_G_free_2way_T"],
            best_M3_G_free_B=screen["best_M3_G_free"]["M3_G_free_B"],
            best_Recip_imp_lb_Q=screen["best_Recip_imp_lb"]["Q"],
            best_Recip_imp_lb_T=screen["best_Recip_imp_lb"]["Recip_imp_lb_T"],
            best_Recip_imp_lb_B=screen["best_Recip_imp_lb"]["Recip_imp_lb_B"],
            all_honest_module_families_exceed_300B=screen["all_honest_families_exceed_300B"],
            all_honest_module_families_exceed_300B_even_with_A_credit=screen["all_honest_families_exceed_300B_even_with_A_credit"],
        ),
        missing=[
            "Rutarea coerentă a tăieturilor adaptive (m=0..18 și sub-tăieturile interne) și curățarea fanioanelor",
            "Reconstrucția reversibilă a prefixului suprascris E_<2r1 fără buffer de 2*r1 cuvinte",
            "Construcția/transportul reversibil complet al lui B1 și scării în recurența Direct-Split",
            "Implementarea integrală pe porți a sub-rezolvărilor M-1/M-2/M-3 și a fuziunii la rădăcină",
            "Interfața nativă spre convertorul #76 S3 și scanare",
        ],
        net_saving=None,
        build=False,
    )

    rec_txt = json.dumps(receipt, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    hof_txt = json.dumps(handoff, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    rec_path = HERE / "receipt.json"
    hof_path = HERE / "handoff.json"
    if replay:
        assert rec_path.read_text(encoding="utf-8") == rec_txt, "receipt.json replay mismatch!"
        assert hof_path.read_text(encoding="utf-8") == hof_txt, "handoff.json replay mismatch!"
        print("VERIFIED byte-for-byte deterministic replay of receipt.json and handoff.json!", flush=True)
    else:
        rec_path.write_text(rec_txt, encoding="utf-8")
        hof_path.write_text(hof_txt, encoding="utf-8")
        print(f"WROTE deterministic receipt.json ({len(rec_txt)} B) and handoff.json ({len(hof_txt)} B)", flush=True)


if __name__ == "__main__":
    main()
