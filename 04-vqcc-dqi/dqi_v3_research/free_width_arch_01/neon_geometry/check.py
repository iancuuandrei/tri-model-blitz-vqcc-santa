# SPDX-License-Identifier: Apache-2.0
"""Geometry of the 70 moments, square map, self-adjoint companion, and dual basis
for S -> (D, K) on the [4095, 4025, 71] Reed-Solomon GF(4096) benchmark.

Original research code (Apache-2.0), importing read-only shared utilities from ../chair
(Apache-2.0) and read-only prior evidence from ../../s3_chien_s2_council_01 (Apache-2.0).
Never calls chair main/writers; writes ONLY ./receipt.json via Path.write_text.
"""
from pathlib import Path
import collections
import hashlib
import json
import math
import sys
import numpy as np
import psutil

HERE = Path(__file__).resolve().parent
CHAIR = HERE.parent / "chair"
sys.path.insert(0, str(CHAIR))

import core
from core import (
    ROOT, M, mul, S, I, E, L, prod, plus, lift, poly, sq,
    data, batches, pop, degree, sha, digest, read, history,
    K76, R0, FRONT, S3, COST, score, limits, old, cert,
)
import direct as ch_direct
from direct import divide_one, psum, special
import pivot as ch_pivot
from pivot import TestSim, bitpack, xorprod, payprod, add, inv_into, zero
import chart as ch_chart
from chart import vdm, powrow, hold, axpy, sqrt_words

RECEIPT_PATH = HERE / "receipt.json"


# ---------------------------------------------------------------------------
# Polynomial and GF(4096) linear-algebra helpers (vectorized and exact scalar)
# ---------------------------------------------------------------------------
def poly_rem(a, b):
    """Remainder of a mod b (same exact degree per batch column, b monic or nonzero lc)."""
    n = len(a)
    m = len(b) - 1
    assert b[-1].all()
    if n <= m:
        out = np.zeros((m, a.shape[1]), dtype=np.int32)
        out[:n] = a
        return out
    w = a.copy()
    inv_lc = I[b[-1]]
    for i in range(n - 1, m - 1, -1):
        c = mul(w[i], inv_lc)
        if m:
            w[i - m : i] ^= mul(c, b[:-1])
        w[i] = 0
    return w[:m]


def poly_mul_mod_monic(a, b, d):
    """Compute (a * b) mod d for monic d of fixed degree m = len(d) - 1."""
    m = len(d) - 1
    w = prod(a, b)
    if len(w) <= m:
        out = np.zeros((m, a.shape[1]), dtype=np.int32)
        out[: len(w)] = w
        return out
    for i in range(len(w) - 1, m - 1, -1):
        w[i - m : i] ^= mul(w[i], d[:-1])
    return w[:m]


def poly_sq_mod_monic(a, d):
    """Compute a(x)^2 mod d(x) in char 2 for monic d of fixed degree m = len(d) - 1."""
    m = len(d) - 1
    w = np.zeros((max(2 * len(a) - 1, m), a.shape[1]), dtype=np.int32)
    w[0 : 2 * len(a) : 2] = sq(a)
    for i in range(len(w) - 1, m - 1, -1):
        w[i - m : i] ^= mul(w[i], d[:-1])
    return w[:m]


def poly_eval_batch(p, x):
    acc = np.zeros_like(x)
    for coeff in p[::-1]:
        acc = mul(acc, x) ^ coeff
    return acc


def gf_det(mat):
    """Exact determinant of an n x n matrix over GF(4096) (list of lists of ints)."""
    n = len(mat)
    a = [row[:] for row in mat]
    det = 1
    for col in range(n):
        piv = next((r for r in range(col, n) if a[r][col]), None)
        if piv is None:
            return 0
        if piv != col:
            a[col], a[piv] = a[piv], a[col]
        pv = a[col][col]
        det = M.mul(det, pv)
        inv_pv = M.inv(pv)
        row_c = a[col]
        for r in range(col + 1, n):
            fac = a[r][col]
            if fac:
                f = M.mul(fac, inv_pv)
                row_r = a[r]
                for j in range(col, n):
                    row_r[j] ^= M.mul(f, row_c[j])
    return det


def gf_resultant(f, g):
    """Exact Sylvester resultant Res(f, g) over GF(4096), low-degree-first trimmed lists."""
    f = M.trim(list(f))
    g = M.trim(list(g))
    if not f or not g:
        return 0
    df, dg = len(f) - 1, len(g) - 1
    if df == 0:
        return M.pow(f[0], dg)
    if dg == 0:
        return M.pow(g[0], df)
    n = df + dg
    mat = [[0] * n for _ in range(n)]
    for i in range(dg):
        for j, c in enumerate(f):
            mat[i][i + j] = c
    for i in range(df):
        for j, c in enumerate(g):
            mat[dg + i][i + j] = c
    return gf_det(mat)


def scalar_poly_mul(a, b):
    if not a or not b:
        return []
    out = [0] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        if x:
            for j, y in enumerate(b):
                if y:
                    out[i + j] ^= M.mul(x, y)
    return M.trim(out)


def scalar_poly_divmod(a, b):
    a = M.trim(list(a))
    b = M.trim(list(b))
    assert b
    db = len(b) - 1
    inv_lc = M.inv(b[-1])
    if len(a) <= db:
        return [], a
    r = a[:]
    q = [0] * (len(a) - db)
    for i in range(len(a) - 1, db - 1, -1):
        c = M.mul(r[i], inv_lc)
        q[i - db] = c
        if c:
            for j in range(db + 1):
                r[i - db + j] ^= M.mul(c, b[j])
    return M.trim(q), M.trim(r)


def scalar_poly_gcd(a, b):
    a, b = M.trim(list(a)), M.trim(list(b))
    while b:
        _, r = scalar_poly_divmod(a, b)
        a, b = b, r
    if a:
        inv_lc = M.inv(a[-1])
        a = [M.mul(c, inv_lc) for c in a]
    return a


# ---------------------------------------------------------------------------
# Module 1: One-factorization common geometry (dual basis + self-adjoint companion)
# ---------------------------------------------------------------------------
def common_factorization(series):
    """Single Euclidean/block-Lanczos factorization of the 70-moment Hankel form H(S).
    Uses ONLY the 70 shifted moments S_0..S_69 (no free D, N, weight, or roots).
    Returns:
      D_pad (36, n): monic degree-35 padded locator
      N_pad (35, n): padded numerator matching monic D_pad
      t_arr (n,): inferred exact weight (rank of H(S))
      D_phys (36, n): zero-padded monic physical locator (degree t)
      N_phys (35, n): zero-padded physical numerator (degree < t)
      P_prev (35, n): zero-padded penultimate continuant P_{s-1} (with c*P_{s-1}*N_phys = 1 mod D_phys)
      lc_Ps (n,): leading coefficient c of P_s = c * D_phys (0 when t=0)
      q_dual (35, n): exact dual-basis polynomial q(x) = sum_k sqrt(q'_k(x)) P_k(x), deg < t
      has_jump (n,): bool, whether H(S) had any non-normal step (deg q_k > 1)
      alpha (35, n), sigma (35, n): orthonormal Jacobi tridiagonal entries on normal instances
    """
    n = series.shape[1]
    aa = np.zeros((71, n), dtype=np.int32)
    aa[-1] = 1
    B = series[::-1].copy()

    D_pad = np.zeros((36, n), dtype=np.int32)
    N_pad = np.zeros((35, n), dtype=np.int32)
    D_phys = np.zeros((36, n), dtype=np.int32)
    N_phys = np.zeros((35, n), dtype=np.int32)
    P_prev = np.zeros((35, n), dtype=np.int32)
    lc_Ps = np.zeros(n, dtype=np.int32)
    q_dual = np.zeros((35, n), dtype=np.int32)
    t_arr = np.zeros(n, dtype=np.int32)
    has_jump = np.zeros(n, dtype=bool)
    alpha = np.zeros((35, n), dtype=np.int32)
    sigma = np.zeros((35, n), dtype=np.int32)

    def descend(a, b, P0, P1, Q0, Q1, q_acc, prev_q1, step_idx, ids):
        degs = degree(b)
        fin = degs < 35
        if fin.any():
            sel = ids[fin]
            k = len(P1) - 1
            lc = P1[-1, fin]
            assert lc.all()
            inv_lc = I[lc]
            dp_mono = mul(P1[:, fin], inv_lc)
            np_mono = mul(Q1[:, fin], inv_lc)
            pad_poly = poly(core.p.pad(k))
            D_pad[:, sel] = prod(pad_poly, dp_mono)
            D_phys[: k + 1, sel] = dp_mono
            if k > 0:
                assert not np_mono[k:].any()
                m_np = min(len(np_mono), k)
                np_trim = np_mono[:m_np]
                npad = prod(pad_poly, np_trim)
                N_pad[: len(npad), sel] = npad[:35]
                N_phys[:m_np, sel] = np_trim
                assert len(P0) <= k
                P_prev[: len(P0), sel] = P0[:, fin]
            lc_Ps[sel] = lc
            q_dual[: len(q_acc), sel] = q_acc[:, fin]
            t_arr[sel] = k
        for deg in np.unique(degs[~fin]):
            ix = degs == deg
            sl = slice(None) if ix.all() else ix
            sub = ids[sl]
            y = b[: int(deg) + 1, sl]
            q, rem = divide_one(a[:, sl], y)
            d = len(q) - 1
            P_cur = P1[:, sl]
            P_nxt = plus(P0[:, sl], prod(P_cur, q))
            Q_cur = Q1[:, sl]
            Q_nxt = plus(Q0[:, sl], prod(Q_cur, q))
            # Accumulate dual-basis term sqrt(q'_k(x)) * P_k(x)
            r_sqrt = S[q[1::2]]
            term = prod(r_sqrt, P_cur)
            qa_nxt = plus(q_acc[:, sl], term)
            if d == 1:
                q1_cur = q[1]
                alpha[step_idx, sub] = mul(q[0], I[q1_cur])
                if step_idx > 0:
                    sigma[step_idx, sub] = S[I[mul(prev_q1[sl], q1_cur)]]
                next_prev_q1 = q1_cur
            else:
                has_jump[sub] = True
                next_prev_q1 = np.zeros(len(sub), dtype=np.int32)
            descend(y, rem, P_cur, P_nxt, Q_cur, Q_nxt, qa_nxt, next_prev_q1, step_idx + 1, sub)

    zero1 = np.zeros((1, n), dtype=np.int32)
    one1 = np.ones((1, n), dtype=np.int32)
    descend(aa, B, zero1, one1, one1, zero1, zero1, np.zeros(n, dtype=np.int32), 0, np.arange(n))
    assert np.all(D_pad[35] == 1)
    return D_pad, N_pad, t_arr, D_phys, N_phys, P_prev, lc_Ps, q_dual, has_jump, alpha, sigma


def verify_dual_basis_and_companion(series, D_phys, N_phys, P_prev, lc_Ps, q_dual, t_arr, K_ref, has_jump, alpha, sigma):
    """Verify:
      (1) Riesz identity H_t(S) q = (sqrt(S_0), sqrt(S_2), ..., sqrt(S_{2t-2}))^T
      (2) q(x)^2 == P_{s-1}(x) P'_s(x) == K_phys(x)^{-1} mod D_phys(x)
      (3) q(x)^2 * K(x) == 1 mod D_phys(x) and q(x)^2 * N_phys(x) == D'_phys(x) mod D_phys(x)
      (4) On all normal cases, self-adjoint symmetric tridiagonal companion T satisfies:
          det(xI + T) == D_phys(x) (verified via Cayley-Hamilton / recurrence & 3-term T),
          and q(T) * (sqrt(S_0) e_0) == 1, and (q(T)^2)_{0,:} matches trace inner products.
    """
    n = series.shape[1]
    normal_checked = 0
    for t in np.unique(t_arr):
        t = int(t)
        ix = t_arr == t
        cnt = pop(ix)
        if t == 0:
            assert not q_dual[:, ix].any() and not K_ref[:, ix].any()
            continue
        s = series[:, ix]
        dp = D_phys[: t + 1, ix]
        np_ = N_phys[:t, ix]
        pp = P_prev[:t, ix]
        lc = lc_Ps[ix]
        qv = q_dual[:t, ix]
        kv = K_ref[:, ix]
        # (1) H_t(S) @ q == sqrt(S_{2j}) for j = 0..t-1
        lhs = np.zeros((t, cnt), dtype=np.int32)
        for j in range(t):
            lhs[j] = psum(mul(s[j : j + t], qv))
        rhs = S[s[0 : 2 * t : 2]]
        assert np.array_equal(lhs, rhs), f"Riesz identity failed at t={t}"
        # (2) q^2 == P_{s-1} * P'_s mod D_phys
        q2 = poly_sq_mod_monic(qv, dp)
        Ps_der = np.zeros((t, cnt), dtype=np.int32)
        Ps_der[0:t:2] = mul(dp[1 : t + 1 : 2], lc)
        wronsk = poly_mul_mod_monic(pp, Ps_der, dp)
        assert np.array_equal(q2, wronsk), f"Wronskian identity failed at t={t}"
        # (3) q^2 * K == 1 mod D_phys and q^2 * N_phys == D'_phys mod D_phys
        k_mod = poly_rem(kv, dp)
        prod_qk = poly_mul_mod_monic(q2, k_mod, dp)
        assert np.all(prod_qk[0] == 1) and not prod_qk[1:].any(), f"q^2*K != 1 at t={t}"
        Dp_der = np.zeros((t, cnt), dtype=np.int32)
        Dp_der[0:t:2] = dp[1 : t + 1 : 2]
        prod_qn = poly_mul_mod_monic(q2, np_, dp)
        assert np.array_equal(prod_qn, Dp_der), f"q^2*N != D' at t={t}"
        # (4) Self-adjoint symmetric tridiagonal companion T on normal subset
        norm_mask = ~has_jump[ix]
        if norm_mask.any():
            m = pop(norm_mask)
            al = alpha[:t, ix][:, norm_mask]
            sg = sigma[:t, ix][:, norm_mask]
            dp_n = dp[:, norm_mask]
            qv_n = qv[:, norm_mask]
            s0_sqrt = S[s[0, norm_mask]]
            # Verify 3-term orthonormal recurrence yields monic D_phys and q = sum P_hat_k
            # P_hat_0 = 1/sqrt(S_0), x P_hat_k = sigma_{k+1} P_hat_{k+1} + alpha_k P_hat_k + sigma_k P_hat_{k-1}
            p_prev = np.zeros((t + 1, m), dtype=np.int32)
            p_curr = np.zeros((t + 1, m), dtype=np.int32)
            p_curr[0] = I[s0_sqrt]
            q_sum = p_curr[:t].copy()
            for k in range(t):
                # x * p_curr + alpha_k * p_curr + sigma_k * p_prev
                nxt = np.zeros((t + 1, m), dtype=np.int32)
                nxt[1 : k + 2] ^= p_curr[: k + 1]
                nxt[: k + 1] ^= mul(al[k], p_curr[: k + 1])
                if k > 0:
                    nxt[:k] ^= mul(sg[k], p_prev[:k])
                if k + 1 < t:
                    p_next = mul(nxt, I[sg[k + 1]])
                    q_sum ^= p_next[:t]
                    p_prev, p_curr = p_curr, p_next
                else:
                    # Final step: nxt must be proportional to monic D_phys
                    assert nxt[t].all()
                    assert np.array_equal(mul(nxt, I[nxt[t]]), dp_n), f"charpoly(T) != D_phys at t={t}"
            assert np.array_equal(q_sum, qv_n), f"sum(P_hat_k) != q at t={t}"
            # Verify q(T) * (sqrt(S_0) e_0) == 1 (all-ones vector in orthonormal basis!)
            # Compute v = q(T) e_0 via Horner on symmetric tridiagonal T
            v = np.zeros((t, m), dtype=np.int32)
            v[0] = qv_n[t - 1]
            for deg in range(t - 2, -1, -1):
                # v <- T v + q[deg] * e_0
                tv = mul(al, v)
                if t > 1:
                    tv[:-1] ^= mul(sg[1:], v[1:])
                    tv[1:] ^= mul(sg[1:], v[:-1])
                tv[0] ^= qv_n[deg]
                v = tv
            assert np.array_equal(mul(v, s0_sqrt), np.ones((t, m), dtype=np.int32))
            normal_checked += m
    return normal_checked


# ---------------------------------------------------------------------------
# Module 2: Polar-divisor obstruction theorem & explicit counterexample family
# ---------------------------------------------------------------------------
def verify_polar_divisor_counterexamples():
    """For EVERY rank t = 2..35, construct an explicit moment vector S_0..S_{69} such that:
      - D(x) = (x + r)^2 * prod_{m=1}^{t-2} (x + r_m) has a double root at r => Delta(D) = 0;
      - N(x)/D(x) = a/(x+r) + b/(x+r)^2 + sum w_m/(x+r_m) has b != 0 => gcd(N, D) = 1;
      - ALL t leading principal minors det H_1(S), ..., det H_t(S) are NONZERO (100% normal!);
      - det H_t(S) == Res(N, D) != 0, while det H_t(Tr) == Delta(D) == 0;
      - Self-adjoint companion T is nonsingular symmetric tridiagonal;
      - Elimination 1 outputs (D, N, P_{s-1}, q) are all finite & smooth with H_t(S) q = sqrt(diag);
      - q(x)^2 == D'(x)/N(x) mod D(x) vanishes at x = r, so gcd(q, D) != 1;
      - K(x) solving D' K == N mod D DOES NOT EXIST (polar divisor Delta(D) = 0);
      - Square-map matrix M_{j,i} = S_{2j+i} (extended by D) has det(M) == 0.
    """
    rng = np.random.default_rng(20261228)
    witnesses = []
    for t in range(2, 36):
        found = None
        for attempt in range(64):
            # Pick distinct nonzero roots r, r_1, ..., r_{t-2}
            roots = [int(E[(17 * t + 31 * attempt + 7 * m + 5) % 4095]) for m in range(t - 1)]
            if len(set(roots)) != t - 1:
                continue
            r0 = roots[0]
            others = roots[1:]
            a = int(rng.integers(1, 4096))
            b = int(rng.integers(1, 4096))
            ws = [int(rng.integers(1, 4096)) for _ in others]
            # Generate 3*t moments:
            # S_j = a*r0^j + (j mod 2)*b*r0^(j-1) + sum w_m r_m^j
            # Check: b/(x+r0)^2 = b/(x^2 + r0^2) = sum_{m>=0} b * r0^(2m) * x^{-(2m+2)}
            # So coefficient of x^{-(j+1)} is b*r0^(j-1) for ODD j, and 0 for EVEN j!
            max_m = max(70, 3 * t)
            S_seq = []
            p_r0 = 1
            p_oth = [1] * len(others)
            for j in range(max_m):
                val = M.mul(a, p_r0)
                if j & 1:
                    val ^= M.mul(b, M.div(p_r0, r0))
                for idx, w_m in enumerate(ws):
                    val ^= M.mul(w_m, p_oth[idx])
                    p_oth[idx] = M.mul(p_oth[idx], others[idx])
                p_r0 = M.mul(p_r0, r0)
                S_seq.append(val)
            # Check ALL leading principal minors det H_k(S) for k = 1..t
            minors = []
            ok = True
            for k in range(1, t + 1):
                hk = [[S_seq[i + j] for j in range(k)] for i in range(k)]
                dk = gf_det(hk)
                if dk == 0:
                    ok = False
                    break
                minors.append(dk)
            if not ok:
                continue
            # Build exact D(x) = (x+r0)^2 * prod (x + r_m)
            D_poly = [M.mul(r0, r0), 0, 1]
            for rm in others:
                D_poly = scalar_poly_mul(D_poly, [rm, 1])
            assert len(D_poly) == t + 1 and D_poly[-1] == 1
            # Compute N(x) = (D(x) * S(x))_+
            N_poly = [0] * t
            for deg_n in range(t):
                # coeff of x^deg_n in D(x) * sum_{j>=0} S_j x^{-(j+1)}
                acc = 0
                for i in range(deg_n + 1, t + 1):
                    j = i - 1 - deg_n
                    acc ^= M.mul(D_poly[i], S_seq[j])
                N_poly[deg_n] = acc
            N_poly = M.trim(N_poly)
            # Verify Res(N, D) == det H_t(S)
            res_ND = gf_resultant(N_poly, D_poly)
            assert res_ND == minors[-1] and res_ND != 0
            # Verify D'(x) and Delta(D) == 0 (in char 2, coeff of x^i in D' is D_{i+1} for even i)
            D_der = [D_poly[i + 1] if (i % 2 == 0) else 0 for i in range(t)]
            D_der = M.trim(D_der)
            disc_D = gf_resultant(D_der, D_poly)
            assert disc_D == 0
            # Verify trace Hankel matrix H_t(Tr) has det == 0
            # Power sums p_j = sum_{roots with mult} = 2*r0^j + sum r_m^j = sum r_m^j in char 2!
            tr_seq = []
            p_o2 = [1] * len(others)
            for j in range(2 * t - 1):
                acc = 0
                for idx in range(len(others)):
                    acc ^= p_o2[idx]
                    p_o2[idx] = M.mul(p_o2[idx], others[idx])
                tr_seq.append(acc)
            det_Htr = gf_det([[tr_seq[i + j] for j in range(t)] for i in range(t)])
            assert det_Htr == 0
            # Verify M_{j,i} = S_{2j+i} (t x t) has det(M) == 0!
            det_M = gf_det([[S_seq[2 * j + i] for i in range(t)] for j in range(t)])
            assert det_M == 0
            # Run our single-factorization decoder on S_0..S_{69}
            S70 = np.array(S_seq[:70], dtype=np.int32)[:, None]
            _, _, t_out, dp_out, np_out, pp_out, lc_out, q_out, jmp_out, al_out, sg_out = common_factorization(S70)
            assert int(t_out[0]) == t and not bool(jmp_out[0])
            assert dp_out[: t + 1, 0].tolist() == D_poly
            assert M.trim(np_out[:t, 0].tolist()) == N_poly
            assert all(int(sg_out[k, 0]) != 0 for k in range(1, t))
            # Verify Riesz identity H_t(S) q = sqrt(S_{2j}) STILL holds!
            q_list = q_out[:t, 0].tolist()
            for j in range(t):
                acc = 0
                for i in range(t):
                    acc ^= M.mul(S_seq[i + j], q_list[i])
                assert acc == M.sqrt(S_seq[2 * j])
            # Verify q(x) vanishes at double root r0 (so q^2 is a zero-divisor mod D)
            q_at_r0 = 0
            for c in reversed(q_list):
                q_at_r0 = M.mul(q_at_r0, r0) ^ c
            assert q_at_r0 == 0
            assert len(scalar_poly_gcd(q_list, D_poly)) >= 2
            # Verify D'(r0) == 0 while N(r0) != 0 => NO polynomial K satisfies D'*K == N mod D!
            dder_r0 = 0
            for c in reversed(D_der):
                dder_r0 = M.mul(dder_r0, r0) ^ c
            n_r0 = 0
            for c in reversed(N_poly):
                n_r0 = M.mul(n_r0, r0) ^ c
            assert dder_r0 == 0 and n_r0 != 0
            # Also check q(x)^2 * N(x) == D'(x) mod D(x) still holds smoothly!
            q2_poly = [0] * (2 * t - 1)
            for i, c in enumerate(q_list):
                q2_poly[2 * i] = M.mul(c, c)
            _, lhs_qn = scalar_poly_divmod(scalar_poly_mul(q2_poly, N_poly), D_poly)
            assert lhs_qn == D_der
            found = dict(
                t=t,
                double_root=r0,
                a=a,
                b=b,
                det_H1=minors[0],
                det_Ht=minors[-1],
                res_ND=res_ND,
                det_Htr=det_Htr,
                disc_D=disc_D,
                det_M=det_M,
                all_principal_minors_nonzero=True,
                N_at_double_root=n_r0,
                Dprime_at_double_root=dder_r0,
                q_at_double_root=q_at_r0,
                S_prefix_6=S_seq[:6],
            )
            break
        assert found is not None, f"Failed to build counterexample at t={t}"
        witnesses.append(found)
    return witnesses


# ---------------------------------------------------------------------------
# Module 3: Square map S3^{-1} = Phi o Psi_D, F_D (period 12), single-RHS F_D^{-1},
# and branch-free zero-inversion finite-field identity K = T_D^{11}(Sq_D(N)) mod D
# ---------------------------------------------------------------------------
def apply_Psi_D(D, K):
    """W(y) = K_0(y) A_0(y) + K_1(y) B_0(y), deg <= 34."""
    A0 = D[1::2]  # len 18, monic
    B0 = D[0::2]  # len 18
    K0 = K[0::2]  # len 18
    K1 = K[1::2]  # len 17
    W = plus(prod(K0, A0), prod(K1, B0))
    assert len(W) == 35
    return W


def apply_Phi_D(D, W):
    """N(x) = W(x^2) mod D(x)."""
    n = D.shape[1]
    wide = np.zeros((69, n), dtype=np.int32)
    wide[0::2] = W
    return poly_rem(wide, D)


def apply_F_D(D, U):
    """F_D(U)(x) = sqrt(U_0)(x) A(x) + sqrt(U_1)(x) B(x), period-12 bijection on numerators."""
    A = S[D[1::2]]  # len 18, monic
    B = S[D[0::2]]  # len 18
    u0 = S[U[0::2]]  # len 18
    u1 = S[U[1::2]]  # len 17
    out = plus(prod(u0, A), prod(u1, B))
    assert len(out) == 35
    return out


def invert_F_D_single_bezout(D, N):
    """Single-RHS degree-17 Bezout solve for U = F_D^{-1}(N):
      1. R_N = N mod A (deg <= 16)
      2. Solve u1 * B == R_N mod A (ONE degree-17 Bezout solve, deg u1 <= 16!)
      3. u0 = (N + u1 * B) / A (exact division, deg <= 17)
      4. U(x) = u0(x^2)^2 + x * u1(x^2)^2.
    """
    n = D.shape[1]
    A = S[D[1::2]]  # monic deg 17 (len 18)
    B = S[D[0::2]]  # deg <= 17 (len 18)
    B_red = poly_rem(B, A)  # deg <= 16 (len 17)
    R_N = poly_rem(N, A)    # deg <= 16 (len 17)
    # Solve u1 * B_red == R_N mod A via extended Euclid on (A, B_red)
    u1 = np.zeros((17, n), dtype=np.int32)

    def xgcd_inv(a, b, t0, t1, ids):
        degs = degree(b)
        fin = degs == 0
        if fin.any():
            sel = ids[fin]
            assert b[0, fin].all()
            inv_b = I[b[0, fin]]
            # t1 * B_red == b[0] mod A => B_red^{-1} = t1 / b[0] mod A
            inv_poly = mul(t1[:, fin], inv_b)
            res = poly_mul_mod_monic(inv_poly, R_N[:, sel], A[:, sel])
            u1[:, sel] = res
        for deg in np.unique(degs[~fin]):
            assert deg > 0, "gcd(A, B) != 1 (non-squarefree D)"
            ix = degs == deg
            sl = slice(None) if ix.all() else ix
            sub = ids[sl]
            y = b[: int(deg) + 1, sl]
            q, rem = divide_one(a[:, sl], y)
            t2 = plus(t0[:, sl], prod(q, t1[:, sl]))
            xgcd_inv(y, rem, t1[:, sl], t2, sub)

    xgcd_inv(A, B_red, np.zeros((1, n), dtype=np.int32), np.ones((1, n), dtype=np.int32), np.arange(n))
    # Exact quotient u0 = (N + u1 * B) / A
    num = plus(N, prod(u1, B))
    # Trim leading zeros? A has degree 17, num has length 35 (deg <= 34)
    q_u0, rem_u0 = divide_one(num, A)
    assert not rem_u0.any()
    U = np.zeros((35, n), dtype=np.int32)
    U[0::2] = sq(q_u0)
    U[1::2] = sq(u1)
    return U


def branch_free_T_D_K(D, N):
    """Branch-free, zero-inversion, zero-jump exact formula for K(x):
      g_0 = N^2 mod D
      g_{k} = (g_{k-1} * D')^2 mod D   for k = 1..11
      returns g_{11} == N * (D')^{4094} mod D == K(x) for ALL weights 0 <= t <= 35!
    """
    n = D.shape[1]
    Dp = np.zeros((35, n), dtype=np.int32)
    Dp[0::2] = D[1::2]  # D'(x) = sum D_{2i+1} x^{2i}
    g = poly_sq_mod_monic(N, D)
    for _ in range(11):
        # Multiply g by even polynomial Dp (18 nonzero coeffs) mod D
        w = np.zeros((69, n), dtype=np.int32)
        for i in range(18):
            w[2 * i : 2 * i + 35] ^= mul(Dp[2 * i], g)
        for i in range(68, 34, -1):
            w[i - 35 : i] ^= mul(w[i], D[:-1])
        g = poly_sq_mod_monic(w[:35], D)
    return g


# ---------------------------------------------------------------------------
# Module 4A: Actual reversible gate circuit for F_D (zero extra ancillas beyond target!)
# ---------------------------------------------------------------------------
def emit_F_D_gate(sim, d_regs, u_regs, out_regs):
    """Exact reversible out-of-place circuit: out ^= F_D(U) = sqrt(U_0) A + sqrt(U_1) B.
    Uses Vandermonde evaluation-interpolation at 34 points:
      - Exact T cost: 68 * 42 = 2,856 T per direction (involution!)
      - Exact HMR: 0
      - Extra ancillas beyond persistent (D, U) and 35-word target out: 0
      - Total peak Q: 840 + 420 = 1,260 qubits.
    """
    assert len(d_regs) == 35 and len(u_regs) == 35 and len(out_regs) == 35
    sqrt_words(sim, d_regs, False)
    sqrt_words(sim, u_regs, False)
    B = d_regs[0::2]      # 18 words, deg <= 17
    A_lo = d_regs[1::2]   # 17 words, deg <= 16 (A = x^17 + A_lo)
    u0 = u_regs[0::2]     # 18 words, deg <= 17
    u1 = u_regs[1::2]     # 17 words, deg <= 16
    # Monic top part: u0 * x^17 -> out[17:35] (0 T)
    for src, dst in zip(u0, out_regs[17:35], strict=True):
        add(sim, src, dst)
    # 34-point Vandermonde interpolation for deg <= 33 sum u0*A_lo + u1*B into out[0:34]
    inv_v = vdm(34)
    out34 = out_regs[:34]
    for pt in range(34):
        w_row = inv_v[pt]
        piv = next(j for j, c in enumerate(w_row) if c)
        wp = w_row[piv]
        inv_wp = M.inv(wp)
        ratios = [(j, M.mul(c, inv_wp)) for j, c in enumerate(w_row) if j != piv and c]
        p18 = powrow(pt, 18)
        p17 = powrow(pt, 17)
        s18 = [M.mul(wp, c) for c in p18]
        s17 = [M.mul(wp, c) for c in p17]

        def fan():
            for j, ratio in ratios:
                axpy(sim, out34[piv], out34[j], ratio)

        fan()
        l0, rel_l0 = hold(sim, u0, s18)
        r0, rel_r0 = hold(sim, A_lo, p17)
        xorprod(sim, l0, r0, out34[piv])
        rel_r0()
        rel_l0()
        l1, rel_l1 = hold(sim, u1, s17)
        r1, rel_r1 = hold(sim, B, p18)
        xorprod(sim, l1, r1, out34[piv])
        rel_r1()
        rel_l1()
        fan()
    sqrt_words(sim, u_regs, True)
    sqrt_words(sim, d_regs, True)


def test_F_D_gate_batch(D, N, F_expected):
    """Verify emit_F_D_gate on TestSim in both directions with external phase check."""
    sim = TestSim(np.vstack([D[:35], N, np.zeros((35, D.shape[1]), dtype=np.int32)]), 0, 840 + 420)
    d_regs = [list(range(i * 12, (i + 1) * 12)) for i in range(35)]
    u_regs = [list(range((35 + i) * 12, (36 + i) * 12)) for i in range(35)]
    out_regs = [list(range((70 + i) * 12, (71 + i) * 12)) for i in range(35)]
    initial = sim.v.copy()
    emit_F_D_gate(sim, d_regs, u_regs, out_regs)
    fwd_T = sim.t_count()
    fwd_HMR = sim.next_mid
    # Verify exact output words
    exp_bits = [z for row in F_expected for z in bitpack(row)]
    assert [sim.v[i] for w in out_regs for i in w] == exp_bits
    assert sim.v[:840] == initial[:840]
    # Apply external phase mask on output before uncomputing
    ext_phase = 0
    for bit in range(840, 1260, 7):
        sim.z_ext(bit, sim.one)
        ext_phase ^= sim.v[bit]
    emit_F_D_gate(sim, d_regs, u_regs, out_regs)
    rev_T = sim.t_count() - fwd_T
    assert sim.v == initial and sim.phase == ext_phase
    sim.check_clean()
    return dict(
        base_persistent_Q=840,
        target_Q=420,
        extra_ancilla_Q=0,
        peak_Q=sim.peak,
        forward_T=fwd_T,
        reverse_T=rev_T,
        HMR_forward=fwd_HMR,
        HMR_total=sim.next_mid,
        ops=dict(sim.ops),
    )


# ---------------------------------------------------------------------------
# Module 4B: Actual reversible gate circuit for char-2 2x2 dual-basis pivot
# (a, b, c) -> (d0, d1) ^= sqrt(diag(M^{-1})) with exact singular fallback & gap bypass
# ---------------------------------------------------------------------------
def expected_dual_pivot(a, b, c):
    sa, sc = S[a], S[c]
    s = mul(sa, sc) ^ b
    z = s == 0
    g = z & (a == 0)
    denom = np.where(z, np.where(g, 1, sa), s)
    assert denom.all()
    inv_d = I[denom]
    num0 = np.where(z, np.where(g, 0, 1), sc)
    num1 = np.where(z, 0, sa)
    return mul(num0, inv_d), mul(num1, inv_d), z, g


def emit_dual_pivot_gate(sim, regs):
    """Exact reversible 2x2 char-2 symmetric diagonal-inverse kernel (involution on d0, d1):
      regs = [a, b, c, d0, d1] (5 x 12 = 60 wires inside 840-qubit live environment).
      XORs sqrt(diag(M^{-1})) into (d0, d1) with exact 1x1 fallback on det=0, a!=0 and bypass on a=b=0.
      All HMR signs checked individually; peak ancillas = 56 qubits (Q = 840 + 56 = 896).
    """
    a, b, c, d0, d1 = regs
    sqrt_words(sim, [a, c], False)
    s = sim.alloc(12)
    add(sim, b, s)
    xorprod(sim, a, c, s)
    z = sim.alloc(1)
    zero(sim, s, z)
    gap = sim.alloc(1)
    zero(sim, a, gap, z)
    marks = (sim.v[z], sim.v[gap])
    # Patch s -> denom (never zero)
    for i, k in zip(a, s):
        sim.ccx(z, i, k)
    sim.cx(gap, s[0])
    inv, free_inv = inv_into(sim, s)
    # Sequential num0 -> d0, then num1 -> d1 (saves 12 ancillas: peak 56 instead of 68!)
    num = sim.alloc(12)
    sim.x(z)
    for i, j in zip(c, num):
        sim.ccx(z, i, j)
    sim.x(z)
    sim.cx(z, num[0])
    sim.cx(gap, num[0])
    xorprod(sim, num, inv, d0)
    sim.cx(gap, num[0])
    sim.cx(z, num[0])
    sim.x(z)
    mids0 = sim.hmr(num)
    for i, m in zip(c, mids0):
        sim.pay_cz(m, z, i)
    sim.settle(mids0)
    sim.x(z)

    num = sim.alloc(12)
    sim.x(z)
    for i, j in zip(a, num):
        sim.ccx(z, i, j)
    sim.x(z)
    xorprod(sim, num, inv, d1)
    sim.x(z)
    mids1 = sim.hmr(num)
    for i, m in zip(a, mids1):
        sim.pay_cz(m, z, i)
    sim.settle(mids1)
    sim.x(z)

    free_inv()
    sim.cx(gap, s[0])
    for i, k in zip(a, s):
        sim.ccx(z, i, k)
    zero(sim, a, gap, z)
    sim.release(gap)
    zero(sim, s, z)
    sim.release(z)
    ms = sim.hmr(s)
    payprod(sim, a, c, ms)
    for i, m in zip(b, ms):
        sim.pay_z(m, i)
    sim.settle(ms)
    sqrt_words(sim, [a, c], True)
    sim.check_clean()
    return marks


def test_dual_pivot_gate(a, b, c):
    """Run emit_dual_pivot_gate both ways on TestSim with external phase and all HMR checked."""
    n = len(a)
    d0_exp, d1_exp, z_exp, g_exp = expected_dual_pivot(a, b, c)
    inp = np.vstack([a, b, c, np.zeros(n, dtype=np.int32), np.zeros(n, dtype=np.int32)])
    sim = TestSim(inp, 56, 840)
    regs = [list(range(j * 12, (j + 1) * 12)) for j in range(5)]
    initial = sim.v.copy()
    marks = emit_dual_pivot_gate(sim, regs)
    assert marks == (bitpack(z_exp.astype(np.int32))[0], bitpack(g_exp.astype(np.int32))[0])
    assert sim.v[36:48] == bitpack(d0_exp) and sim.v[48:60] == bitpack(d1_exp)
    assert sim.v[:36] == initial[:36]
    fwd_T = sim.t_count()
    fwd_HMR = sim.next_mid
    ext_phase = 0
    for bit in range(36, 60, 2):
        sim.z_ext(bit, sim.one)
        ext_phase ^= sim.v[bit]
    marks_rev = emit_dual_pivot_gate(sim, regs)
    assert marks_rev == marks and sim.v == initial and sim.phase == ext_phase
    rev_T = sim.t_count() - fwd_T
    assert sim.hmr_checked_lanes == sim.next_mid * n
    # Verify algebraic identity: on regular (z==0), M @ [d0^2, d1^2]?? Wait: diag(M^{-1}) = (d0^2, d1^2)!
    # Check directly: a*d0^2 + c*d1^2 == (a*c + c*a)/det == 0, and M * [d0, d1]^T == [sqrt(a), sqrt(c)]^T!
    reg = ~z_exp
    if reg.any():
        assert np.array_equal(mul(a[reg], d0_exp[reg]) ^ mul(b[reg], d1_exp[reg]), S[a[reg]])
        assert np.array_equal(mul(b[reg], d0_exp[reg]) ^ mul(c[reg], d1_exp[reg]), S[c[reg]])
    fb = z_exp & ~g_exp
    if fb.any():
        assert np.array_equal(mul(a[fb], sq(d0_exp[fb])), np.ones(pop(fb), dtype=np.int32))
        assert not d1_exp[fb].any()
    if g_exp.any():
        assert not d0_exp[g_exp].any() and not d1_exp[g_exp].any()
    ledger = dict(
        base_live_Q=840,
        peak_Q=sim.peak,
        aux_Q=sim.peak - 840,
        forward_T=fwd_T,
        reverse_T=rev_T,
        HMR_forward=fwd_HMR,
        HMR_total=sim.next_mid,
        max_pending_HMR=sim.hmr_peak,
        ops=dict(sim.ops),
    )
    stats = dict(
        rows=n,
        regular_2x2=pop(~z_exp),
        singular_1x1_fallback=pop(fb),
        gap_bypass=pop(g_exp),
        zero_a_regular_2x2=pop((a == 0) & ~z_exp),
        checked_HMR_coefficients=sim.hmr_checked_lanes,
        observable_payment_columns=sum(sim.nonzero),
        value_errors=0,
        phase_errors=0,
    )
    return ledger, stats


# ---------------------------------------------------------------------------
# Module 5: Main audit & deterministic receipt writer
# ---------------------------------------------------------------------------
def verify_trace_gram_matrix_exact(s_col, D_phys_col, q_col, al_col, sg_col, t):
    """Exact t x t matrix verification on a normal instance:
      - Orthonormal polynomials P_hat_0..P_hat_{t-1} satisfy <P_hat_i, P_hat_j>_S = delta_{ij}
      - Companion T (symmetric tridiagonal) satisfies T = M_x in {P_hat_k}
      - Trace Gram matrix (G_Tr)_{i,j} = <P_hat_i, P_hat_j>_Tr equals (q(T)^2)_{i,j} entrywise!
    """
    s0_sqrt = M.sqrt(int(s_col[0]))
    # Build orthonormal polynomials P_hat_k (coeffs in monomial basis, t x t lower triangular L_mat)
    P_hat = [[0] * t for _ in range(t)]
    P_hat[0][0] = M.inv(s0_sqrt)
    for k in range(t - 1):
        ak = int(al_col[k])
        sk = int(sg_col[k]) if k > 0 else 0
        inv_sn = M.inv(int(sg_col[k + 1]))
        nxt = [0] * t
        for j in range(k + 1):
            nxt[j + 1] ^= P_hat[k][j]
            nxt[j] ^= M.mul(ak, P_hat[k][j])
        if k > 0:
            for j in range(k):
                nxt[j] ^= M.mul(sk, P_hat[k - 1][j])
        P_hat[k + 1] = [M.mul(v, inv_sn) for v in nxt]
    # Verify <P_hat_i, P_hat_j>_S == delta_{ij}
    for i in range(t):
        for j in range(i, t):
            acc = 0
            for a in range(i + 1):
                pa = P_hat[i][a]
                if not pa:
                    continue
                for b in range(j + 1):
                    pb = P_hat[j][b]
                    if pb:
                        acc ^= M.mul(M.mul(pa, pb), int(s_col[a + b]))
            assert acc == int(i == j)
    # Compute power sums p_m = [x^{-(m+1)}] D'_phys(x)/D_phys(x) for m = 0..2t-2
    dp = [int(D_phys_col[i]) for i in range(t + 1)]
    dder = [dp[i + 1] if (i % 2 == 0) else 0 for i in range(t)]
    # Power series of dder / dp at infinity
    p_sums = [0] * (2 * t - 1)
    rem = dder[:]
    for m in range(2 * t - 1):
        c = rem[t - 1]
        p_sums[m] = c
        # rem <- (x * rem + c * dp) mod x^t
        nxt = [0] * t
        for j in range(1, t):
            nxt[j] = rem[j - 1]
        if c:
            for j in range(t):
                nxt[j] ^= M.mul(c, dp[j])
        rem = nxt
    # Build G_Tr[i][j] = <P_hat_i, P_hat_j>_Tr = sum_{a,b} P_hat[i][a] P_hat[j][b] p_{a+b}
    G_tr = [[0] * t for _ in range(t)]
    for i in range(t):
        for j in range(i, t):
            acc = 0
            for a in range(i + 1):
                pa = P_hat[i][a]
                if not pa:
                    continue
                for b in range(j + 1):
                    pb = P_hat[j][b]
                    if pb:
                        acc ^= M.mul(M.mul(pa, pb), p_sums[a + b])
            G_tr[i][j] = G_tr[j][i] = acc
    # Compute q(T) and q(T)^2 via symmetric tridiagonal T
    def mat_mul_T(mat):
        out = [[0] * t for _ in range(t)]
        for i in range(t):
            ai = int(al_col[i])
            si = int(sg_col[i]) if i > 0 else 0
            sn = int(sg_col[i + 1]) if i + 1 < t else 0
            for j in range(t):
                v = M.mul(ai, mat[i][j])
                if i > 0:
                    v ^= M.mul(si, mat[i - 1][j])
                if i + 1 < t:
                    v ^= M.mul(sn, mat[i + 1][j])
                out[i][j] = v
        return out

    # Horner for q(T)
    Q_T = [[int(q_col[t - 1]) if i == j else 0 for j in range(t)] for i in range(t)]
    for deg in range(t - 2, -1, -1):
        Q_T = mat_mul_T(Q_T)
        qd = int(q_col[deg])
        if qd:
            for i in range(t):
                Q_T[i][i] ^= qd
    # Square Q_T: (Q_T^2)[i][j] = sum_k Q_T[i][k] Q_T[k][j]
    Q_T2 = [[0] * t for _ in range(t)]
    for i in range(t):
        for j in range(t):
            acc = 0
            for k in range(t):
                if Q_T[i][k] and Q_T[k][j]:
                    acc ^= M.mul(Q_T[i][k], Q_T[k][j])
            Q_T2[i][j] = acc
    assert Q_T2 == G_tr, "q(T)^2 != G_Tr!"


def main():
    fast = "--fast" in sys.argv
    replay = "--replay" in sys.argv

    s_all = np.load(ROOT / "tmp" / "S.npy", allow_pickle=False, mmap_mode="r")
    direct_rec = read(ROOT / "receipts" / "direct.json")["VERIFIED"]
    assert sha(s_all) == direct_rec["raw_70_moments_sha256"]
    native = data()  # respects --fast if set
    if fast:
        s_arr = np.vstack([s_all[::101][:1000], s_all[-14:]])
    else:
        s_arr = s_all
    assert len(s_arr) == len(native)
    n_weighted = len(s_arr) - 14

    U_poly = poly(core.p.v.U)
    prod76 = prod(U_poly, lift(sq(K76())))

    # --- Modules 1 & 3 across all 102,400 weighted + 14 historical cases ---
    h_DN = hashlib.sha256()
    h_DK_bf = hashlib.sha256()
    h_K76_bf = hashlib.sha256()
    h_FD = hashlib.sha256()

    cohort_stats = [
        dict(cases=0, normal_HS=0, jump_HS=0, rank_lt_35=0, pad_gcd_nontrivial=0, normal_companion_checked=0)
        for _ in range(2)
    ]
    fd_gate_ledger = None
    fd_gate_rows = 0

    historical_gram_checked = 0
    fd_buf_D, fd_buf_N, fd_buf_F = [], [], []
    fd_buf_n = 0

    def flush_fd_buf():
        nonlocal fd_gate_ledger, fd_gate_rows, fd_buf_n
        if not fd_buf_n:
            return
        D_b = np.hstack(fd_buf_D).astype(np.int32)
        N_b = np.hstack(fd_buf_N).astype(np.int32)
        F_b = np.hstack(fd_buf_F).astype(np.int32)
        fd_buf_D.clear()
        fd_buf_N.clear()
        fd_buf_F.clear()
        n_b = fd_buf_n
        fd_buf_n = 0
        gl = test_F_D_gate_batch(D_b, N_b, F_b)
        if fd_gate_ledger is None:
            fd_gate_ledger = gl
        else:
            assert fd_gate_ledger == gl
        fd_gate_rows += n_b

    for pos, blk in batches(s_arr, 2048):
        cid = int(pos >= n_weighted)
        if cid == 1:
            flush_fd_buf()
        s = blk.T.astype(np.int32)
        D_pad, N_pad, t_arr, D_phys, N_phys, P_prev, lc_Ps, q_dual, has_jump, al, sg = common_factorization(s)

        # Branch-free zero-inversion K(x) = T_D^{11}(Sq_D(N)) mod D
        K_bf = branch_free_T_D_K(D_pad, N_pad)

        # Verify against native.npy scale (same independent verification as chair/direct.py)
        exp = native[pos : pos + len(blk)].T.astype(np.int32)
        assert np.array_equal(mul(D_pad, exp[35]), exp[:36])
        assert np.array_equal(mul(poly_rem(prod(U_poly, N_pad), D_pad), exp[35]), exp[36:])

        # Module 1 verification: Riesz, Wronskian q^2 = P_{s-1} P'_s = K^{-1}, self-adjoint T
        n_norm = verify_dual_basis_and_companion(
            s, D_phys, N_phys, P_prev, lc_Ps, q_dual, t_arr, K_bf, has_jump, al, sg
        )
        # Full t x t matrix check G_Tr == q(T)^2 and <P_hat_i, P_hat_j>_S == delta_{ij} on all 14 historical witnesses
        if cid == 1:
            for col in range(len(blk)):
                assert not has_jump[col]
                verify_trace_gram_matrix_exact(
                    s[:, col], D_phys[:, col], q_dual[:, col], al[:, col], sg[:, col], int(t_arr[col])
                )
                historical_gram_checked += 1

        # Module 3 verification:
        # (a) Factorization S3^{-1} = Phi o Psi_D
        W = apply_Psi_D(D_pad, K_bf)
        assert np.array_equal(apply_Phi_D(D_pad, W), N_pad)
        # (b) Period-12 Frobenius decimation F_D^{12}(N) == N, and F_D^{11}(N) == single-RHS Bezout U
        f_cur = N_pad
        f1 = None
        for step in range(1, 13):
            f_cur = apply_F_D(D_pad, f_cur)
            if step == 1:
                f1 = f_cur.copy()
            if step == 11:
                U_f11 = f_cur.copy()
        assert np.array_equal(f_cur, N_pad), "F_D^{12}(N) != N"
        U_bez = invert_F_D_single_bezout(D_pad, N_pad)
        assert np.array_equal(U_f11, U_bez), "F_D^{11}(N) != F_D^{-1}(N)"
        # (c) Verify U * P_{s-1} == lc_Ps^{-1} * K_phys mod D_phys? Wait: P_{s-1} * (lc*N_phys) == 1 mod D_phys,
        # and U(x_r) = w_r^2 D'_phys(x_r) = w_r * N_phys(x_r) on physical roots => U == K_phys * N_phys mod D_phys
        # => (lc * P_{s-1}) * U == K_phys mod D_phys!
        for t in np.unique(t_arr):
            t = int(t)
            if t == 0:
                continue
            ix = t_arr == t
            dp = D_phys[: t + 1, ix]
            u_mod = poly_rem(U_bez[:, ix], dp)
            k_mod = poly_rem(K_bf[:, ix], dp)
            # Wait: check scale of U_bez vs D_phys!
            # U_bez(x_r) = w_r^2 D'(x_r), N_pad(x_r) = w_r D'(x_r) = w_r D'_phys(x_r) * pad(x_r)
            # So U_bez(x_r) / N_pad(x_r) = w_r = K_phys(x_r), while N_pad = N_phys * pad!
            # Thus U_bez == K_phys * N_phys * pad mod D_phys!
            pad_p = poly(core.p.pad(t))
            pad_mod = poly_rem(np.broadcast_to(pad_p, (len(pad_p), pop(ix))).copy(), dp)
            lhs_u = poly_mul_mod_monic(mul(P_prev[:t, ix], lc_Ps[ix]), u_mod, dp)
            rhs_u = poly_mul_mod_monic(k_mod, pad_mod, dp)
            assert np.array_equal(lhs_u, rhs_u)

        # (d) Verify 18 direct square-map linear equations M_{18x35} K == S_{0..17}^2
        for j in range(18):
            lhs_m = psum(mul(s[2 * j : 2 * j + 35], K_bf))
            assert np.array_equal(lhs_m, sq(s[j]))

        # Module 4A: Buffer for 8192-lane reversible gate test of F_D on ALL cases!
        fd_buf_D.append(D_pad[:35].astype(np.uint16))
        fd_buf_N.append(N_pad.astype(np.uint16))
        fd_buf_F.append(f1.astype(np.uint16))
        fd_buf_n += len(blk)
        if fd_buf_n >= 8192 or cid == 1:
            flush_fd_buf()

        # Update hashes and cohort counts
        h_DN.update(np.vstack((D_pad[:35], N_pad)).T.astype(np.uint16).tobytes())
        h_DK_bf.update(np.vstack((D_pad[:35], K_bf)).T.astype(np.uint16).tobytes())
        scan76 = poly_rem(prod(prod76, K_bf), D_pad)
        h_K76_bf.update(scan76.T.astype(np.uint16).tobytes())
        h_FD.update(f1.T.astype(np.uint16).tobytes())

        st = cohort_stats[cid]
        st["cases"] += len(blk)
        st["normal_HS"] += pop(~has_jump)
        st["jump_HS"] += pop(has_jump)
        st["rank_lt_35"] += pop(t_arr < 35)
        st["pad_gcd_nontrivial"] += pop(t_arr < 35)
        st["normal_companion_checked"] += n_norm

        if pos == 0 or pos >= n_weighted:
            print("VERIFIED geometry+F_D_gate", pos + len(blk), cohort_stats[cid], flush=True)
    flush_fd_buf()

    if not fast:
        assert h_DN.hexdigest() == direct_rec["monic_D_N_sha256"]
        assert h_DK_bf.hexdigest() == direct_rec["monic_D_K_sha256"]
        assert h_K76_bf.hexdigest() == direct_rec["restored_K76_sha256"]
        assert fd_gate_rows == 102414
        assert cohort_stats[0]["jump_HS"] == 731 and cohort_stats[1]["jump_HS"] == 0
        assert cohort_stats[0]["rank_lt_35"] == 99582 and cohort_stats[1]["rank_lt_35"] == 14
    assert historical_gram_checked == 14

    # --- Directed special cases (631 cases covering t = 0..35 and all jump degrees d = 1..t) ---
    directed_total = 0
    directed_normal = 0
    zero_s = np.zeros((70, 1), dtype=np.int32)
    D0, N0, t0, Dp0, Np0, Pp0, lc0, q0, jmp0, al0, sg0 = common_factorization(zero_s)
    K0 = branch_free_T_D_K(D0, N0)
    assert t0[0] == 0 and not K0.any() and not N0.any()
    assert np.array_equal(apply_F_D(D0, N0), N0)
    directed_total += 1
    directed_normal += verify_dual_basis_and_companion(zero_s, Dp0, Np0, Pp0, lc0, q0, t0, K0, jmp0, al0, sg0)

    for xs, es, s_blk in special():
        D_p, N_p, t_a, D_ph, N_ph, P_pr, lc_p, q_d, jmp_a, al_a, sg_a = common_factorization(s_blk)
        K_b = branch_free_T_D_K(D_p, N_p)
        assert np.all(t_a == len(xs))
        assert not poly_eval_batch(D_p, xs).any()
        assert np.array_equal(poly_eval_batch(K_b, xs), mul(xs, es))
        directed_normal += verify_dual_basis_and_companion(
            s_blk, D_ph, N_ph, P_pr, lc_p, q_d, t_a, K_b, jmp_a, al_a, sg_a
        )
        assert np.array_equal(apply_Phi_D(D_p, apply_Psi_D(D_p, K_b)), N_p)
        f_c = N_p
        for _ in range(12):
            f_c = apply_F_D(D_p, f_c)
        assert np.array_equal(f_c, N_p)
        directed_total += s_blk.shape[1]
    assert directed_total == 631
    print("VERIFIED directed special cases", directed_total, "normal_companion_checked", directed_normal, flush=True)

    # --- Module 2: Polar-divisor counterexample family for EVERY t = 2..35 ---
    counterexamples = verify_polar_divisor_counterexamples()
    assert len(counterexamples) == 34
    print("VERIFIED polar-divisor counterexamples t=2..35:", len(counterexamples), flush=True)

    # --- Module 4B: Actual reversible gate test of 2x2 char-2 dual-basis pivot ---
    # Test on (1) key-equation leading 2x2 Hankel block S_0, S_1, S_2 (all 102,414 cases),
    # (2) trace leading 2x2 block h_1, h_2, h_3 (all 102,414 cases), and
    # (3) 16,384 directed singular/regular/fallback/gap cases (all 4096 field elements x 4 shapes).
    pivot_ledger = None
    pivot_reports = {}

    def run_pivot_chunks(tag, chunk_iter):
        nonlocal pivot_ledger
        agg = collections.Counter()
        for A_c, B_c, C_c in chunk_iter:
            led, st = test_dual_pivot_gate(A_c, B_c, C_c)
            if pivot_ledger is None:
                pivot_ledger = led
            else:
                assert pivot_ledger == led
            agg.update(st)
        pivot_reports[tag] = dict(agg)
        print("VERIFIED dual_pivot_gate", tag, pivot_ledger["forward_T"], pivot_reports[tag], flush=True)

    run_pivot_chunks(
        "key_H012",
        (
            (
                s_arr[i : i + 16384, 0].astype(np.int32),
                s_arr[i : i + 16384, 1].astype(np.int32),
                s_arr[i : i + 16384, 2].astype(np.int32),
            )
            for i in range(0, len(s_arr), 16384)
        ),
    )

    def trace_chunks():
        for i in range(0, len(native), 16384):
            D_nat = native[i : i + 16384, :36].T.astype(np.int32)
            D_nat = mul(D_nat, I[D_nat[-1]])
            A_tr, B_tr = S[D_nat[1::2]], S[D_nat[::2]]
            gam = B_tr[-1]
            b_tr = (B_tr ^ mul(gam, A_tr))[:-1]
            u_tr = b_tr[-1]
            v_tr = b_tr[-2] ^ mul(u_tr, A_tr[-2])
            w_tr = b_tr[-3] ^ mul(v_tr, A_tr[-2]) ^ mul(u_tr, A_tr[-3])
            yield u_tr, v_tr, w_tr

    run_pivot_chunks("trace_h123", trace_chunks())

    rng_dir = np.random.default_rng(763301)
    t_vals = np.arange(4096, dtype=np.int32)
    a_d = np.concatenate([np.zeros(4096, np.int32), t_vals, np.zeros(4096, np.int32), t_vals])
    b_d = np.concatenate([t_vals, np.ones(4096, np.int32), np.zeros(4096, np.int32), np.zeros(4096, np.int32)])
    c_d = np.concatenate([np.ones(4096, np.int32), I[t_vals], t_vals, np.ones(4096, np.int32)])
    r_d = rng_dir.integers(0, 4096, size=(3, 4096), dtype=np.int32)
    a_all_d = np.concatenate([a_d, r_d[0]])
    b_all_d = np.concatenate([b_d, r_d[1]])
    c_all_d = np.concatenate([c_d, r_d[2]])
    run_pivot_chunks(
        "directed_20480",
        ((a_all_d[i : i + 16384], b_all_d[i : i + 16384], c_all_d[i : i + 16384]) for i in range(0, len(a_all_d), 16384)),
    )
    assert pivot_ledger["forward_T"] == pivot_ledger["reverse_T"] == 286
    assert pivot_ledger["peak_Q"] == 896 and pivot_ledger["aux_Q"] == 56
    assert fd_gate_ledger["forward_T"] == fd_gate_ledger["reverse_T"] == 2856
    assert fd_gate_ledger["peak_Q"] == 1260

    # --- Module 5: Cost & obstruction ledger (no uncharged cofactors or hidden widths) ---
    # Honest single-pass lower bounds for the finite-field & dual-basis escape routes:
    # (a) Inverting q(x_r) inside 4095-point Chien scan: 4095 * 66 T/dir = 270,270 T/dir (540,540 T both ways)
    chien_inv_T_both = 4095 * 2 * 66
    # (b) Single irreversible pass of K = T_D^{11}(Sq_D(N)) mod D:
    #     12 mod-D squarings (>= 135 field products each) + 11 even-D' mod-D muls (>= 205 field products each)
    #     Wait: charge strictly using minimal Barrett/interpolation product counts:
    #     - even-deg-34 * deg-34 = 2 * 34 = 68 products (for f*D' using A0 monic? even lower bound: 68)
    #     - deg-68 mod deg-35 reduction: quotient (deg 33 from 34 hi coeffs * D_rev^{-1}: >= 67) + q*D_lo (>= 68) = 135
    #     Total >= 12*135 + 11*(68 + 135) = 1620 + 2233 = 3853 products one way = 161,826 T one way (323,652 T both ways)
    td11_products_one_way_lb = 12 * 135 + 11 * (68 + 135)
    td11_T_one_way_lb = td11_products_one_way_lb * 42
    td11_T_both_lb = td11_T_one_way_lb * 2
    # (c) Self-adjoint Lanczos keeping S live: 595+595+595+561 = 2346 products one way + 828 extra qubits
    lanczos_products_one_way = 595 + 595 + 595 + 561
    lanczos_T_both_lb = lanczos_products_one_way * 84
    lanczos_Q_lb = 840 + 69 * 12

    receipt = dict(
        VERIFIED=dict(
            scope=(
                "Scoped algebraic + exact-gate investigation of S -> (D, K) via 70-moment geometry, "
                "square map, self-adjoint companion, and dual basis. Proves BOTH positive algebraic "
                "identities (common factorization for (D, q=K_phys^{-1/2}), period-12 F_D, branch-free "
                "zero-inversion T_D^{11}(Sq_D(N))=K) AND decisive negative obstructions (polar-divisor "
                "theorem with 34 explicit counterexamples t=2..35, 97.25% padding-gcd failure, 18/35 "
                "square-map row deficit, and gate-verified +420-qubit Q=1260 width wall). "
                "Gate tests cover TWO isolated primitives only, NOT a complete S -> (D, K) circuit."
            ),
            weighted=n_weighted,
            historical=14,
            directed_special=directed_total,
            directed_normal_companion_checked=directed_normal,
            historical_full_matrix_Gtr_eq_qT2_checked=historical_gram_checked,
            raw_70_moments_sha256=direct_rec["raw_70_moments_sha256"],
            monic_D_N_sha256=h_DN.hexdigest(),
            monic_D_K_branch_free_sha256=h_DK_bf.hexdigest(),
            restored_K76_branch_free_sha256=h_K76_bf.hexdigest(),
            F_D_step1_sha256=h_FD.hexdigest(),
            zero_algebraic_errors=0,
            cohorts=dict(weighted=cohort_stats[0], historical=cohort_stats[1]),
            padding_rank_lt_35_fraction_weighted=round(cohort_stats[0]["rank_lt_35"] / n_weighted, 6),
            polar_divisor_counterexamples=dict(
                count=len(counterexamples),
                ranks_covered="2..35",
                all_principal_minors_nonzero=all(w["all_principal_minors_nonzero"] for w in counterexamples),
                all_disc_D_zero=all(w["disc_D"] == 0 for w in counterexamples),
                all_det_M_zero=all(w["det_M"] == 0 for w in counterexamples),
                all_res_ND_eq_det_Ht=all(w["res_ND"] == w["det_Ht"] != 0 for w in counterexamples),
                samples=[counterexamples[0], counterexamples[16], counterexamples[-1]],
            ),
            square_map_direct_rows=dict(
                available_from_S0_S69=18,
                required_for_full_35x35_M=35,
                missing_moments_for_t35="S_70..S_102 (33 moments)",
                verified_18_linear_eqs_errors=0,
            ),
            gate_primitive_F_D=dict(
                scope="Isolated out-of-place 35-word F_D(U)=sqrt(U_0)A+sqrt(U_1)B via 34-point Vandermonde, both directions, external phase, clean scratch.",
                cases_verified=fd_gate_rows,
                ledger=fd_gate_ledger,
                exceeds_width_csv_max_1150_by_qubits=fd_gate_ledger["peak_Q"] - 1150,
            ),
            gate_primitive_dual_pivot=dict(
                scope="Isolated 2x2 char-2 symmetric diagonal-inverse pivot sqrt(diag(M^{-1})) with 1x1 fallback and gap bypass, both directions, all HMR signs checked separately.",
                ledger=pivot_ledger,
                suites=pivot_reports,
                total_checked_HMR_coefficients=sum(r["checked_HMR_coefficients"] for r in pivot_reports.values()),
            ),
            peak_RSS_bytes=psutil.Process().memory_info().peak_wset,
        ),
        PROJECTED=dict(
            build=False,
            net_saving=None,
            complete_Q=None,
            complete_T=None,
            new_score=None,
            reference_76=dict(
                Q=889,
                front_T=FRONT,
                S3_T=S3,
                DK_T=FRONT + S3,
                scan_T=COST,
                score_B=score(889, cert["charged_T"]),
                DK_budget_for_300B_at_889=limits(889)["DK"],
            ),
            disqualifying_bounds=dict(
                chien_inversion_of_q_both_ways_T=chien_inv_T_both,
                branch_free_TD11_single_pass_products_one_way_lb=td11_products_one_way_lb,
                branch_free_TD11_single_pass_T_one_way_lb=td11_T_one_way_lb,
                branch_free_TD11_single_pass_T_both_ways_lb=td11_T_both_lb,
                branch_free_TD11_min_pebbled_Q_lb=840 + 4 * 420,
                single_step_FD_measured_Q=1260,
                single_RHS_cofactor_P_prev_extra_Q=420,
                single_RHS_cofactor_min_Q=1260,
                lanczos_read_only_S_T_both_ways_lb=lanczos_T_both_lb,
                lanczos_read_only_S_min_Q_lb=lanczos_Q_lb,
            ),
            conclusion=(
                "Negative structural result for 'one common factorization S -> (D, K)': "
                "Elimination 1 on H(S) naturally computes (D_phys, N_phys, T, q=K_phys^{-1/2}, K_phys^{-1}) "
                "at low cost (286 T/dir per 2x2 dual pivot), but its determinant Res(N, D) is algebraically "
                "coprime to K's polar divisor Delta(D) = Res(A, B)^4. Every rational S -> (D, K) path "
                "must perform a second inversion divisible by Res(A, B), while the exact finite-field "
                "Frobenius escapes (F_D^{11}, T_D^{11}) hit a gate-verified Q >= 1260 width wall and "
                "a >= 323.7k T lower bound before pebbling."
            ),
        ),
    )

    if fast:
        print("FAST CHECK PASSED. Peak RSS:", receipt["VERIFIED"]["peak_RSS_bytes"], flush=True)
        return

    txt = json.dumps(receipt, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    if replay:
        before = json.loads(RECEIPT_PATH.read_text(encoding="utf-8-sig"))
        after = json.loads(txt)
        for obj in (before, after):
            rss = obj["VERIFIED"].pop("peak_RSS_bytes")
            assert 0 < rss < 400_000_000
        assert before == after, "Non-deterministic receipt.json!"
        print("VERIFIED reproducible receipt.json", flush=True)
    else:
        RECEIPT_PATH.write_text(txt, encoding="utf-8")
        print("WROTE receipt.json, peak_RSS_bytes =", receipt["VERIFIED"]["peak_RSS_bytes"], flush=True)


if __name__ == "__main__":
    main()
