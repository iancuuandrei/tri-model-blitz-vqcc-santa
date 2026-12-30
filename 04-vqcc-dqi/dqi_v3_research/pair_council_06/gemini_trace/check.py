# SPDX-License-Identifier: Apache-2.0
"""Runda 6 · gemini_trace: affine subspace collapse, Cartier-Niederreiter operator,
deferred-N in-place leaf extraction, additive folding, normal basis analysis, and
falsification witnesses W1-W7 on GF(2^12) (modulus 0x1053).
"""
import hashlib
import json
import math
import sys
import time
from pathlib import Path
import numpy as np
import psutil

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
R5 = BASE.parent / "pair_council_05"
R3 = BASE.parent / "pair_council_03"
R2 = BASE.parent / "pair_council_02"

MOD = 0x1053
R0 = 1.1912604648115832
TARGET_SCORE = 290e9


# ---------------------------------------------------------------------------
# 1. Exact GF(2^12) arithmetic (modulus 0x1053)
# ---------------------------------------------------------------------------
def _mul_raw(a: int, b: int) -> int:
    r = 0
    while b:
        if b & 1:
            r ^= a
        b >>= 1
        a <<= 1
        if a & 0x1000:
            a ^= MOD
    return r


EXP = [0] * 8192
LOG = [0] * 4096
INV = [0] * 4096
SQ = [0] * 4096
SQRT = [0] * 4096
TRACE = [0] * 4096

_x = 1
for _i in range(4095):
    EXP[_i] = _x
    EXP[_i + 4095] = _x
    LOG[_x] = _i
    _x = _mul_raw(_x, 2)
assert len(set(EXP[:4095])) == 4095

for _a in range(1, 4096):
    INV[_a] = EXP[4095 - LOG[_a]]
for _a in range(4096):
    SQ[_a] = _mul_raw(_a, _a)
    SQRT[SQ[_a]] = _a
for _a in range(4096):
    _t = 0
    _v = _a
    for _ in range(12):
        _t ^= _v
        _v = SQ[_v]
    assert _t in (0, 1)
    TRACE[_a] = _t


def gmul(a: int, b: int) -> int:
    if a == 0 or b == 0:
        return 0
    return EXP[LOG[a] + LOG[b]]


def gpow2(a: int, k: int) -> int:
    """Compute a^(2^k) in GF(2^12) for any integer k (positive or negative)."""
    k %= 12
    for _ in range(k):
        a = SQ[a]
    return a


def gf_solve_linear(A, b):
    """Exact Gaussian elimination over GF(2^12) for n x n system A x = b."""
    n = len(A)
    M = [list(A[i]) + [b[i]] for i in range(n)]
    for col in range(n):
        piv = None
        for r in range(col, n):
            if M[r][col] != 0:
                piv = r
                break
        assert piv is not None, "Singular matrix"
        if piv != col:
            M[col], M[piv] = M[piv], M[col]
        inv_p = INV[M[col][col]]
        for j in range(col, n + 1):
            M[col][j] = gmul(M[col][j], inv_p)
        for r in range(n):
            if r != col and M[r][col] != 0:
                f = M[r][col]
                for j in range(col, n + 1):
                    M[r][j] ^= gmul(f, M[col][j])
    return [M[i][n] for i in range(n)]


# Dual basis alpha_j: Tr(alpha_j * x) == (x >> j) & 1
DUAL = [0] * 12
for _x in range(1, 4096):
    _v = 0
    for _j in range(12):
        _v |= TRACE[gmul(_x, 1 << _j)] << _j
    for _j in range(12):
        if _v == (1 << _j):
            DUAL[_j] = _x
for _j in range(12):
    assert DUAL[_j] != 0
    for _x in range(4096):
        assert TRACE[gmul(DUAL[_j], _x)] == ((_x >> _j) & 1)


# ---------------------------------------------------------------------------
# 2. Polynomial arithmetic over GF(2^12)[X] (ascending coefficients)
# ---------------------------------------------------------------------------
def ptrim(p):
    p = list(p)
    while p and p[-1] == 0:
        p.pop()
    return p


def pdeg(p):
    i = len(p) - 1
    while i >= 0 and p[i] == 0:
        i -= 1
    return i


def padd(a, b):
    n = max(len(a), len(b))
    out = [0] * n
    for i, v in enumerate(a):
        out[i] ^= v
    for i, v in enumerate(b):
        out[i] ^= v
    return ptrim(out)


def pscale(a, s):
    if s == 0:
        return []
    return ptrim([gmul(v, s) for v in a])


def pmul(a, b):
    a = ptrim(a)
    b = ptrim(b)
    if not a or not b:
        return []
    out = [0] * (len(a) + len(b) - 1)
    for i, va in enumerate(a):
        if va:
            la = LOG[va]
            for j, vb in enumerate(b):
                if vb:
                    out[i + j] ^= EXP[la + LOG[vb]]
    return ptrim(out)


def psq(a):
    a = ptrim(a)
    if not a:
        return []
    out = [0] * (2 * len(a) - 1)
    for i, v in enumerate(a):
        out[2 * i] = SQ[v]
    return ptrim(out)


def pderiv(a):
    # Formal derivative in char 2: d/dX (sum a_i X^i) = sum a_{2j+1} X^{2j}
    if len(a) <= 1:
        return []
    out = [0] * (len(a) - 1)
    for i in range(1, len(a), 2):
        out[i - 1] = a[i]
    return ptrim(out)


def pdivmod(a, b):
    a = list(a)
    db = pdeg(b)
    assert db >= 0
    inv_lead = INV[b[db]]
    da = pdeg(a)
    if da < db:
        return [], ptrim(a)
    q = [0] * (da - db + 1)
    for j in range(da, db - 1, -1):
        c = a[j]
        if c:
            f = gmul(c, inv_lead)
            q[j - db] = f
            lf = LOG[f]
            for i in range(db + 1):
                bi = b[i]
                if bi:
                    a[j - db + i] ^= EXP[lf + LOG[bi]]
    return ptrim(q), ptrim(a)


def pmod(a, b):
    return pdivmod(a, b)[1]


def pgcd_monic(a, b):
    a = ptrim(a)
    b = ptrim(b)
    while b:
        a, b = b, pmod(a, b)
    if not a:
        return []
    return pscale(a, INV[a[-1]])


def pegcd(a, b):
    """Return (g, u, v) with g monic and u*a + v*b == g."""
    r0, r1 = ptrim(a), ptrim(b)
    s0, s1 = [1], []
    t0, t1 = [], [1]
    while r1:
        q, r2 = pdivmod(r0, r1)
        s2 = padd(s0, pmul(q, s1))
        t2 = padd(t0, pmul(q, t1))
        r0, r1 = r1, r2
        s0, s1 = s1, s2
        t0, t1 = t1, t2
    if not r0:
        return [], [], []
    inv_lead = INV[r0[-1]]
    return pscale(r0, inv_lead), pscale(s0, inv_lead), pscale(t0, inv_lead)


def peval(p, x):
    acc = 0
    for c in reversed(p):
        acc = gmul(acc, x) ^ c
    return acc


def poly_from_roots_and_g(xs, gs):
    """Build monic D = prod(X + x_i) and N = D * sum_{x_i != 0} g_i / (X + x_i)."""
    D = [1]
    for x in xs:
        # multiply by (X + x)
        nxt = [0] * (len(D) + 1)
        for i, c in enumerate(D):
            if c:
                nxt[i] ^= gmul(c, x)
                nxt[i + 1] ^= c
        D = nxt
    r = len(xs)
    N = [0] * r
    for x, g in zip(xs, gs):
        if x == 0:
            assert g == 0
            continue
        # synthetic division of D by (X + x)
        q = [0] * r
        cur = 0
        for i in range(r, 0, -1):
            cur = D[i] ^ gmul(cur, x)
            q[i - 1] = cur
        assert (D[0] ^ gmul(cur, x)) == 0
        for i in range(r):
            if q[i]:
                N[i] ^= gmul(g, q[i])
    return D, ptrim(N)


# ---------------------------------------------------------------------------
# 3. Subspace polynomials, Half-Trace, and Cartier coefficients
# ---------------------------------------------------------------------------
def build_subspace_tables():
    """Precompute Ore/Cantor subspace polynomials s_0..s_11, eta_k,
    affine trace collapse coefficients, Half-Trace split, and Cartier coefficients.
    """
    # s_k(X) = sum_{i=0}^k lam[k][i] X^(2^i), monic of 2-degree k, roots = span{1..2^(k-1)}
    s_lin = [[1]]  # s_0(X) = X
    eta = []
    for k in range(11):
        # evaluate s_k at theta^k = 1<<k
        v = 1 << k
        val = 0
        for i, c in enumerate(s_lin[k]):
            val ^= gmul(c, gpow2(v, i))
        assert val != 0
        eta.append(val)
        # s_{k+1}(X) = s_k(X)^2 + eta_k * s_k(X)
        nxt = [0] * (k + 2)
        for i, c in enumerate(s_lin[k]):
            nxt[i + 1] ^= SQ[c]
            nxt[i] ^= gmul(val, c)
        assert nxt[k + 1] == 1
        s_lin.append(nxt)
    # eta_11 = s_11(theta^11)
    val11 = 0
    for i, c in enumerate(s_lin[11]):
        val11 ^= gmul(c, gpow2(1 << 11, i))
    assert val11 != 0
    eta.append(val11)

    # For each depth h=0..11, d = 12 - h, splitting bit j = d - 1 = 11 - h:
    levels = []
    for h in range(12):
        d = 12 - h
        bit = d - 1
        alpha = DUAL[bit]
        inv_eta = INV[eta[d - 1]]
        # Positive-power linearized coeffs beta[i] for X^(2^i), i=0..d-1
        beta = [gmul(c, inv_eta) for c in s_lin[d - 1]]
        # Half-trace split s = max(0, 6 - h)
        s_half = max(0, 6 - h)
        low_pos = beta[: min(6, d)]
        hi_pos = []  # list of (exp_2_idx, coeff) for L_hi(X) whose 2^s power is beta[6..d-1]
        if s_half > 0:
            for i in range(6, d):
                hi_pos.append((i - s_half, gpow2(beta[i], -s_half)))

        # Cartier-Horner inverted-Moore coeffs mu[k] for x^(2^-k), k=0..d-1
        # Solve sum_{k=0}^{d-1} mu[k] * (theta^m)^(2^-k) = [m == d-1] for m=0..d-1
        A_neg = [[gpow2(1 << m, -k) for k in range(d)] for m in range(d)]
        rhs = [1 if m == d - 1 else 0 for m in range(d)]
        mu = gf_solve_linear(A_neg, rhs)

        # Half-trace Cartier coeffs: basis {x^(2^0)..x^(2^min(5,d-1))} union {x^(2^-1)..x^(2^-s)}
        if s_half > 0:
            exps = list(range(6)) + [-k for k in range(1, s_half + 1)]
            A_ht = [[gpow2(1 << m, e) for e in exps] for m in range(d)]
            sol_ht = gf_solve_linear(A_ht, rhs)
            nu_low = sol_ht[:6]  # for x^(2^0..2^5)
            gam_neg = sol_ht[6:]  # for x^(2^-1..2^-s)
            # M_hi(X) = sum_{j=0}^{s-1} (gam_neg[s-1-j])^(2^s) X^(2^j), so M_hi(x)^(2^-s) = sum_{k=1}^s gam_neg[k-1] x^(2^-k)
            m_hi_coeffs = [gpow2(gam_neg[s_half - 1 - j], s_half) for j in range(s_half)]
        else:
            nu_low = beta[:]
            gam_neg = []
            m_hi_coeffs = []

        # Linear maps for kappa(c) on the h top bits of c (c = id << d)
        kappa_basis_pos = []
        kappa_basis_neg = []
        kappa_basis_ht = []
        for t in range(h):
            bt = 1 << (d + t)
            kp = 0
            for i, c_i in enumerate(beta):
                kp ^= gmul(c_i, gpow2(bt, i))
            kappa_basis_pos.append(kp)
            kn = 0
            for k, c_k in enumerate(mu):
                kn ^= gmul(c_k, gpow2(bt, -k))
            kappa_basis_neg.append(kn)
            kh = 0
            for i, c_i in enumerate(nu_low):
                kh ^= gmul(c_i, gpow2(bt, i))
            for k, c_k in enumerate(gam_neg):
                kh ^= gmul(c_k, gpow2(bt, -(k + 1)))
            kappa_basis_ht.append(kh)

        levels.append(
            dict(
                h=h,
                d=d,
                bit=bit,
                alpha=alpha,
                eta=eta[d - 1],
                beta=beta,
                s_half=s_half,
                low_pos=low_pos,
                hi_pos=hi_pos,
                mu=mu,
                nu_low=nu_low,
                gam_neg=gam_neg,
                m_hi_coeffs=m_hi_coeffs,
                kappa_basis_pos=kappa_basis_pos,
                kappa_basis_neg=kappa_basis_neg,
                kappa_basis_ht=kappa_basis_ht,
            )
        )
    return s_lin, eta, levels


def lin_eval_basis(basis, ident):
    v = 0
    for t, b in enumerate(basis):
        if (ident >> t) & 1:
            v ^= b
    return v


# ---------------------------------------------------------------------------
# 4. Cartier operator C_1, r-point evaluation, Sylvester-Bezout inverse
# ---------------------------------------------------------------------------
def split_even_odd_sqrt(p, length):
    """Write p(X) = p0(X)^2 + X * p1(X)^2 over GF(2^12) (Clifford / 0 T)."""
    p0 = [SQRT[p[i]] if i < len(p) else 0 for i in range(0, length, 2)]
    p1 = [SQRT[p[i]] if i < len(p) else 0 for i in range(1, length, 2)]
    return ptrim(p0), ptrim(p1)


def cartier_c1(M, D, r):
    """Compute C_1(M) = M0 * D1 + M1 * D0 (NO modular reduction!)."""
    D0, D1 = split_even_odd_sqrt(D, r + 1)
    M0, M1 = split_even_odd_sqrt(M, r)
    out = padd(pmul(M0, D1), pmul(M1, D0))
    assert pdeg(out) < r
    return out


def cartier_c1_eval_points(M, D, r):
    """Compute C_1(M) via r-point evaluation at public points 0..r-1 (2r mul12!)."""
    D0, D1 = split_even_odd_sqrt(D, r + 1)
    M0, M1 = split_even_odd_sqrt(M, r)
    # Evaluate at x = 0, 1, ..., r-1 (all distinct in GF(2^12))
    ys = [
        gmul(peval(M0, xi), peval(D1, xi)) ^ gmul(peval(M1, xi), peval(D0, xi))
        for xi in range(r)
    ]
    # Interpolate unique poly of degree < r (fixed Clifford linear map for public r)
    # Use Lagrange interpolation over 0..r-1
    pts = list(range(r))
    res = [0] * r
    for i, xi in enumerate(pts):
        yi = ys[i]
        if yi == 0:
            continue
        denom = 1
        num = [1]
        for j, xj in enumerate(pts):
            if i == j:
                continue
            denom = gmul(denom, xi ^ xj)
            # multiply num by (X + xj)
            nxt = [0] * (len(num) + 1)
            for k, c in enumerate(num):
                if c:
                    nxt[k] ^= gmul(c, xj)
                    nxt[k + 1] ^= c
            num = nxt
        scale = gmul(yi, INV[denom])
        for k, c in enumerate(num):
            if c:
                res[k] ^= gmul(c, scale)
    return ptrim(res)


def z0_from_D(D, r):
    """Z_0(X) = X D'(X) + (r mod 2) D(X) (0 T-gates, degree < r, X^m | Z_0)."""
    out = [0] * r
    if r & 1:
        for i in range(0, r, 2):
            out[i] = D[i]
    else:
        for i in range(1, r, 2):
            out[i] = D[i]
    return ptrim(out)


def cartier_horner_Q(D, r, lv, ident):
    """Compute Q(X) = D_L(X) D_R'(X) with ZERO modular reductions via Cartier-Horner."""
    d = lv["d"]
    mu = lv["mu"]
    Z0 = z0_from_D(D, r)
    if d == 1:
        W = pscale(Z0, mu[0])
    else:
        D0, D1 = split_even_odd_sqrt(D, r + 1)
        Z1 = pmul(D0, D1)
        # W_{d-2} = mu[d-1]^(2^(d-2)) * Z1 + mu[d-2]^(2^(d-2)) * Z0
        W = padd(
            pscale(Z1, gpow2(mu[d - 1], d - 2)),
            pscale(Z0, gpow2(mu[d - 2], d - 2)),
        )
        for j in range(d - 3, -1, -1):
            W = padd(cartier_c1(W, D, r), pscale(Z0, gpow2(mu[j], j)))
    kappa = lin_eval_basis(lv["kappa_basis_neg"], ident)
    if kappa:
        W = padd(W, pscale(pderiv(D), kappa))
    return W


def cartier_halftrace_Q(D, r, lv, ident):
    """Compute Q(X) = D_L(X) D_R'(X) with sequential Cartier depth s = max(0, 6-h)."""
    Dp = pderiv(D)
    s = lv["s_half"]
    # Build M_low(X) D'(X) mod D(X)
    M_low = []
    for i, c in enumerate(lv["nu_low"]):
        if c:
            deg = 1 << i
            if len(M_low) <= deg:
                M_low.extend([0] * (deg + 1 - len(M_low)))
            M_low[deg] ^= c
    U_low = pmod(pmul(M_low, Dp), D)
    if s == 0:
        Q = U_low
    elif lv["h"] == 0:
        # At h=0, M_hi == M_low == H_6, so U_hi == U_low!
        W = U_low
        for _ in range(6):
            W = cartier_c1(W, D, r)
        Q = padd(U_low, W)
    else:
        M_hi = []
        for j, c in enumerate(lv["m_hi_coeffs"]):
            if c:
                deg = 1 << j
                if len(M_hi) <= deg:
                    M_hi.extend([0] * (deg + 1 - len(M_hi)))
                M_hi[deg] ^= c
        W = pmod(pmul(M_hi, Dp), D)
        for _ in range(s):
            W = cartier_c1(W, D, r)
        Q = padd(U_low, W)
    kappa = lin_eval_basis(lv["kappa_basis_ht"], ident)
    if kappa:
        Q = padd(Q, pscale(Dp, kappa))
    return Q


def cartier_c1_inverse_physical(A, D, r):
    """Exact local inverse C_1^(-1)(A) on the physical subspace {M: deg M < r, X^m | M}
    via half-size Sylvester-Bezout u P_1 + v P_0 = 1, valid for ALL 0 <= m <= r.
    """
    # Factor out X^m from D
    m = 0
    while m < r and D[m] == 0:
        m += 1
    k = r - m
    if k == 0:
        assert not ptrim(A)
        return []
    # Check X^m | A
    for i in range(min(m, len(A))):
        assert A[i] == 0
    P = D[m:]
    At = A[m:] if len(A) > m else []
    P0, P1 = split_even_odd_sqrt(P, k + 1)
    g, u, v = pegcd(P1, P0)
    assert g == [1], f"P not square-free? gcd={g}"
    if k % 2 == 0:
        M0t = pmod(pmul(At, u), P0)
        M1t, rem = pdivmod(padd(At, pmul(M0t, P1)), P0)
        assert not rem
    else:
        M1t = pmod(pmul(At, v), P1)
        M0t, rem = pdivmod(padd(At, pmul(M1t, P0)), P1)
        assert not rem
    Mt = padd(psq(M0t), [0] + psq(M1t))
    return ptrim([0] * m + Mt)


def mask_naive(N, D, r, bit):
    """Exact replica of tree.cpp mask(): 11 squarings mod D + N*T mod D."""
    if r == 1:
        return N if ((D[0] >> bit) & 1) else []
    alpha = DUAL[bit]
    Xpow = [0, 1]
    T = []
    a = alpha
    for i in range(12):
        T = padd(T, pscale(Xpow, a))
        if i == 11:
            break
        Xpow = pmod(psq(Xpow), D)
        a = SQ[a]
    return pmod(pmul(N, T), D)


def mask_affine_halftrace(N, D, r, lv, ident):
    """Identity 1: Affine Subspace Collapse + Half-Trace Doubling (s = max(0, 6-h))."""
    kappa = lin_eval_basis(lv["kappa_basis_pos"], ident)
    s = lv["s_half"]
    # Build sparse public-constant L_low(X)
    L_low = []
    for i, c in enumerate(lv["low_pos"]):
        if c:
            deg = 1 << i
            if len(L_low) <= deg:
                L_low.extend([0] * (deg + 1 - len(L_low)))
            L_low[deg] ^= c
    if s == 0:
        # ZERO squarings, ZERO T register: direct sparse reduction of (L_low * N) mod D + kappa * N
        B = pmod(pmul(N, L_low), D)
        if kappa:
            B = padd(B, pscale(N, kappa))
        return B
    # Build sparse public-constant L_hi(X) (degree <= 32)
    L_hi = []
    for idx, c in lv["hi_pos"]:
        if c:
            deg = 1 << idx
            if len(L_hi) <= deg:
                L_hi.extend([0] * (deg + 1 - len(L_hi)))
            L_hi[deg] ^= c
    P = pmod(L_hi, D)
    for _ in range(s):
        P = pmod(psq(P), D)
    T = padd(P, pmod(L_low, D))
    if kappa:
        T = padd(T, [kappa])
    return pmod(pmul(N, T), D)


# ---------------------------------------------------------------------------
# 5. Deferred-N In-Place Newton + Partial-Fraction Leaf Extraction
# ---------------------------------------------------------------------------
def deferred_N_to_g_inplace(N_coeffs, xs):
    """Convert N(X) -> (g_1, ..., g_r) 100% IN-PLACE on r words given ordered xs."""
    r = len(xs)
    a = [N_coeffs[i] if i < len(N_coeffs) else 0 for i in range(r)]
    # Step 1: Monomial -> Newton basis at xs (r*(r-1)/2 mul12, 0 inversions)
    for t in range(r - 1):
        xt = xs[t]
        for j in range(r - 2, t - 1, -1):
            a[j] ^= gmul(xt, a[j + 1])
    # Step 2: Newton -> Partial-fraction residues g_i (r*(r-1)/2 in-place divisions)
    # Zero-safe denominator check: since zeros are sorted left, x[k]^x[j]==0 iff x[k]==0.
    for k in range(1, r):
        xk = xs[k]
        zk = 1 if xk == 0 else 0
        for j in range(k):
            delta_safe = (xk ^ xs[j]) ^ zk
            assert delta_safe != 0
            # When zk==1, a[j] is already 0, so dividing by delta_safe==1 leaves a[j]==0!
            if zk:
                assert a[j] == 0
            a[j] = gmul(a[j], INV[delta_safe])
            a[k] ^= a[j]
    return a


def deferred_g_to_N_inplace(gs, xs):
    """Exact inverse (g_1, ..., g_r) -> N(X), 100% IN-PLACE, ZERO field inversions!"""
    r = len(xs)
    a = list(gs)
    # Inverse Step 2 (ZERO inversions, only mul12!)
    for k in range(r - 1, 0, -1):
        xk = xs[k]
        for j in range(k - 1, -1, -1):
            a[k] ^= a[j]
            a[j] = gmul(a[j], xk ^ xs[j])
    # Inverse Step 1
    for t in range(r - 2, -1, -1):
        xt = xs[t]
        for j in range(t, r - 1):
            a[j] ^= gmul(xt, a[j + 1])
    return ptrim(a)


# ---------------------------------------------------------------------------
# 6. Additive Folding Tower F_{k+1}(Z) = A_k^2 + eta_k A_k B_k + Z B_k^2
# ---------------------------------------------------------------------------
def decompose_AB(F, eta_k):
    """Express F(Y) = A(Z) + Y * B(Z) where Z = Y^2 + eta_k Y (0 T-gates / Clifford!)."""
    F = ptrim(F)
    if not F:
        return [], []
    # Repeated division by (Y^2 + eta_k Y) -> Taylor expansion in Z = Y^2 + eta_k Y
    A = []
    B = []
    cur = list(F)
    while cur:
        # Divide cur by Z = Y^2 + eta_k Y: cur = q * (Y^2 + eta_k Y) + (a0 + b0 * Y)
        d = len(cur) - 1
        if d <= 1:
            A.append(cur[0] if len(cur) > 0 else 0)
            B.append(cur[1] if len(cur) > 1 else 0)
            break
        q = [0] * (d - 1)
        for j in range(d, 1, -1):
            c = cur[j]
            if c:
                q[j - 2] = c
                cur[j - 1] ^= gmul(c, eta_k)
                cur[j] = 0
        A.append(cur[0])
        B.append(cur[1])
        cur = ptrim(q)
    return ptrim(A), ptrim(B)


def recompose_AB(A, B, eta_k):
    """Inverse Clifford map (A(Z), B(Z)) -> F(Y) = A(Y^2 + eta_k Y) + Y B(Y^2 + eta_k Y)."""
    Zpoly = [0, eta_k, 1]
    res = []
    Zpow = [1]
    m = max(len(A), len(B))
    for i in range(m):
        if i < len(A) and A[i]:
            res = padd(res, pscale(Zpow, A[i]))
        if i < len(B) and B[i]:
            res = padd(res, pscale([0] + Zpow, B[i]))
        if i + 1 < m:
            Zpow = pmul(Zpow, Zpoly)
    return ptrim(res)


def fold_step(F, eta_k):
    """Compute F_{k+1}(Z) = A(Z)^2 + eta_k A(Z) B(Z) + Z B(Z)^2 (ONE half-size product!)."""
    A, B = decompose_AB(F, eta_k)
    AB = pmul(A, B)
    F_next = padd(padd(psq(A), pscale(AB, eta_k)), [0] + psq(B))
    return F_next, A, B


def unfold_split_step(F_k, L_next, eta_k):
    """Recover L_k(Y) = P(Z) + Y Q(Z) from F_k(Y) = A + Y B and L_{k+1}(Z)
    via exact rational reconstruction B*P == A*Q (mod L_{k+1}) after stripping matched pairs.
    """
    A, B = decompose_AB(F_k, eta_k)
    # Strip matched pairs G(Z) = gcd(A, B, L_next)
    G = pgcd_monic(pgcd_monic(A, B), L_next)
    degG = pdeg(G)
    L_rem, rem0 = pdivmod(L_next, G)
    assert not rem0
    # Note: matched pair (Y+y)(Y+y+eta_k) = Z+z contributes (Z+z)^2 to L_next!
    # Wait: if a matched pair appears in L_k, G divides L_k, so G^2 divides L_next!
    L_rem, rem1 = pdivmod(L_rem, G)
    assert not rem1, "Matched pair must divide L_next twice"
    A_rem, rA = pdivmod(A, G)
    B_rem, rB = pdivmod(B, G)
    assert not rA and not rB

    r_rem = pdeg(L_rem)
    if r_rem == 0:
        return recompose_AB(G, [], eta_k)

    # Now gcd(B_rem, L_rem) == 1, solve B_rem * P_rem == A_rem * Q_rem (mod L_rem)
    # with deg P_rem <= floor(r_rem/2), deg Q_rem <= floor((r_rem-1)/2)
    g_b, inv_B, _ = pegcd(B_rem, L_rem)
    assert g_b == [1]
    H = pmod(pmul(A_rem, inv_B), L_rem)
    # Half-EEA rational reconstruction of H mod L_rem:
    # Find (P_rem, Q_rem) with P_rem == H * Q_rem (mod L_rem), deg P_rem <= r_rem//2
    bound_P = r_rem // 2
    r0, r1 = L_rem, H
    t0, t1 = [], [1]
    while pdeg(r1) > bound_P:
        q, r2 = pdivmod(r0, r1)
        t2 = padd(t0, pmul(q, t1))
        r0, r1 = r1, r2
        t0, t1 = t1, t2
    P_rem, Q_rem = r1, t1
    L_rem_Y = recompose_AB(P_rem, Q_rem, eta_k)
    # Make monic and multiply back by G(Z)
    L_rem_Y = pscale(L_rem_Y, INV[L_rem_Y[-1]])
    G_Y = recompose_AB(G, [], eta_k)
    return pmul(L_rem_Y, G_Y)


# ---------------------------------------------------------------------------
# 7. Type I Optimal Normal Basis in GF(2^12) (Mullin et al. 1988)
# ---------------------------------------------------------------------------
def build_type1_onb():
    # 13 | 4095 -> primitive 13th root of unity zeta = theta^315
    zeta = EXP[315]
    assert gmul(zeta, EXP[315 * 12]) == 1 and zeta != 1
    basis = [gpow2(zeta, i) for i in range(12)]
    assert len(set(basis)) == 12
    # Verify linear independence (rank 12 over GF(2))
    rows = list(basis)
    rank = 0
    for bit in range(12):
        piv = None
        for r in range(rank, 12):
            if (rows[r] >> bit) & 1:
                piv = r
                break
        assert piv is not None
        rows[rank], rows[piv] = rows[piv], rows[rank]
        for r in range(12):
            if r != rank and ((rows[r] >> bit) & 1):
                rows[r] ^= rows[rank]
        rank += 1
    assert rank == 12
    # Dual normal basis delta = 1 + zeta^(-1)
    delta = 1 ^ INV[zeta]
    dual_nb = [gpow2(delta, j) for j in range(12)]
    for i in range(12):
        for j in range(12):
            assert TRACE[gmul(basis[i], dual_nb[j])] == (1 if i == j else 0)
    # Multiplication complexity C_N: number of 1s in multiplication table of basis[0]*basis[j]
    # Express basis[0]*basis[j] in basis via trace with dual_nb
    ones = 0
    for i in range(12):
        for j in range(12):
            prod = gmul(basis[i], basis[j])
            # coordinate of basis[0] is Tr(dual_nb[0] * prod)
            if TRACE[gmul(dual_nb[0], prod)]:
                ones += 1
    assert ones == 2 * 12 - 1 == 23
    return zeta, basis, delta, dual_nb, ones


# ---------------------------------------------------------------------------
# 8. Exact mul12 / T-count / width models
# ---------------------------------------------------------------------------
def schoolbook_mod_mul12(deg_in, r):
    """Number of GF(2^12) multiplications to reduce poly of degree deg_in mod monic deg r."""
    if deg_in < r:
        return 0
    return (deg_in - r + 1) * r


def count_tree_costs(levels, cohort_xs):
    """Measure exact mul12 counts across all 12 levels on real tree partitions AND worst case."""
    # Theoretical worst-case single degree-35 path across all 12 levels
    r = 35
    wc_naive = 12 * (11 * r * (r - 1) + 2 * r * r - r)
    wc_subspace_only = sum(
        (11 - h) * r * (r - 1) + 2 * r * r - r for h in range(12)
    )
    wc_halftrace_B = 0
    for h in range(12):
        s = max(0, 6 - h)
        d = 12 - h
        if s > 0:
            # First step at h=0,5 reduces degree 64 -> 30*r; other s-1 steps -> (r-1)*r; plus N*T mod D -> 2r^2-r
            first = (64 - r + 1) * r if h in (0, 5) else r * (r - 1)
            wc_halftrace_B += first + (s - 1) * r * (r - 1) + (2 * r * r - r)
        else:
            # Direct sparse reduction of deg (r-1+2^(d-1)) mod D, plus kappa*N (<= r mul12)
            wc_halftrace_B += (1 << (d - 1)) * r + r
    wc_cartier_horner_Q = sum(((2 * (12 - h) - 3) * r if (12 - h) >= 2 else 0) for h in range(12))
    wc_cartier_halftrace_Q = 0
    for h in range(12):
        s = max(0, 6 - h)
        d = 12 - h
        if h == 0:
            wc_cartier_halftrace_Q += 32 * r + 6 * 2 * r
        elif s > 0:
            wc_cartier_halftrace_Q += (32 + (1 << (s - 1)) + 2 * s) * r
        else:
            wc_cartier_halftrace_Q += (1 << (d - 1)) * r

    # Empirical mean & max over cohort_xs (using actual node degrees r_i at each depth h)
    emp = {
        k: []
        for k in [
            "naive_B",
            "halftrace_B_schoolbook",
            "cartier_horner_Q_eval",
            "cartier_halftrace_Q_eval",
            "folding_tower_rL_rR_h0",
        ]
    }
    for xs in cohort_xs:
        tot_naive = tot_htB = tot_chQ = tot_chtQ = 0
        for h in range(12):
            d = 12 - h
            s = max(0, 6 - h)
            # Group roots by prefix = x >> d
            counts = {}
            for x in xs:
                pref = int(x) >> d
                counts[pref] = counts.get(pref, 0) + 1
            for pref, ri in counts.items():
                if ri <= 1:
                    continue
                tot_naive += 11 * ri * (ri - 1) + 2 * ri * ri - ri
                if s > 0:
                    # sparse init L_hi mod D (deg <= 32)
                    init_mod = max(0, 32 - ri + 1) * ri if ri <= 32 else 0
                    init_low = max(0, 32 - ri + 1) * ri if ri <= 32 else 0
                    tot_htB += init_mod + init_low + s * ri * (ri - 1) + (2 * ri * ri - ri)
                else:
                    tot_htB += (1 << (d - 1)) * ri + (ri if pref != 0 else 0)
                # Cartier-Horner Q (r-point eval: (2d-3)*ri for d>=2, 0 for d=1)
                tot_chQ += (2 * d - 3) * ri if d >= 2 else 0
                # Half-trace Cartier Q
                if h == 0:
                    tot_chtQ += 32 * ri + 12 * ri
                elif s > 0:
                    tot_chtQ += (32 + (1 << (s - 1)) + 2 * s) * ri
                else:
                    tot_chtQ += (1 << (d - 1)) * ri
        emp["naive_B"].append(tot_naive)
        emp["halftrace_B_schoolbook"].append(tot_htB)
        emp["cartier_horner_Q_eval"].append(tot_chQ)
        emp["cartier_halftrace_Q_eval"].append(tot_chtQ)
        emp["folding_tower_rL_rR_h0"].append(11 * 35)

    emp_summary = {
        k: dict(
            mean_mul12=round(float(np.mean(v)), 2),
            max_mul12=int(np.max(v)),
            min_mul12=int(np.min(v)),
            mean_T_at_42=round(float(np.mean(v)) * 42, 1),
            max_T_at_42=int(np.max(v)) * 42,
        )
        for k, v in emp.items()
    }
    # Per-depth worst-case r=35 table
    per_depth_r35 = []
    for h in range(12):
        d = 12 - h
        s = max(0, 6 - h)
        m_naive = 11 * r * (r - 1) + 2 * r * r - r
        if s > 0:
            first = (64 - r + 1) * r if h in (0, 5) else r * (r - 1)
            m_htB = first + (s - 1) * r * (r - 1) + (2 * r * r - r)
        else:
            m_htB = (1 << (d - 1)) * r + r
        m_chQ = (2 * d - 3) * r if d >= 2 else 0
        if h == 0:
            m_chtQ = 32 * r + 12 * r
        elif s > 0:
            m_chtQ = (32 + (1 << (s - 1)) + 2 * s) * r
        else:
            m_chtQ = (1 << (d - 1)) * r
        per_depth_r35.append(
            dict(
                h=h,
                d=d,
                s_half=s,
                naive_B_mul12=m_naive,
                halftrace_B_mul12=m_htB,
                cartier_halftrace_Q_mul12=m_chtQ,
                cartier_horner_Q_mul12=m_chQ,
            )
        )
    return dict(
        per_depth_r35=per_depth_r35,
        worst_case_deg35_path_mul12=dict(
            naive_tree_cpp=wc_naive,
            subspace_collapse_only=wc_subspace_only,
            affine_halftrace_B=wc_halftrace_B,
            cartier_horner_Q_eval=wc_cartier_horner_Q,
            cartier_halftrace_Q_eval=wc_cartier_halftrace_Q,
            ratio_naive_over_cartier_horner=round(wc_naive / wc_cartier_horner_Q, 3),
            ratio_naive_over_halftrace_B=round(wc_naive / wc_halftrace_B, 3),
        ),
        root_h0_deg35_mul12=dict(
            naive_tree_cpp=11 * 35 * 34 + 2 * 35 * 35 - 35,
            affine_halftrace_B_schoolbook=30 * 35 + 5 * 35 * 34 + 2 * 35 * 35 - 35,
            cartier_horner_Q_eval=21 * 35,
            cartier_halftrace_Q_eval_schoolbook_U6=32 * 35 + 12 * 35,
            folding_tower_degrees_only=11 * 35,
            deferred_N_leaf_backward_mul12=2 * (35 * 34 // 2),
            deferred_N_leaf_forward_mul12_plus_34_inv=35 * 34 // 2 + 3 * (35 * 34 // 2),
        ),
        empirical_cohort=emp_summary,
    )


# ---------------------------------------------------------------------------
# 9. Main verification runner
# ---------------------------------------------------------------------------
def load_inputs():
    sys.path.insert(0, str(R3 / "chair"))
    sys.path.insert(0, str(R2 / "chair"))
    import dual  # noqa: E402

    arr = dual.inputs()
    sha_common = hashlib.sha256(arr[:102440].tobytes()).hexdigest()
    assert sha_common == "2e53884691117029329a84b7117068e43311840ba445466137b46a9b2bc8e51c"
    return arr, sha_common


def main():
    t0 = time.monotonic()

    # ----- SUITE 1: Field, Subspace Polynomials, Affine Trace & Half-Trace (exhaustive 4096) -----
    s_lin, eta, levels = build_subspace_tables()
    for h in range(12):
        lv = levels[h]
        d = lv["d"]
        bit = lv["bit"]
        s = lv["s_half"]
        for x in range(4096):
            ident = x >> d
            want = (x >> bit) & 1
            # (1a) Positive-power affine subspace collapse
            val_pos = lin_eval_basis(lv["kappa_basis_pos"], ident)
            for i, c in enumerate(lv["beta"]):
                val_pos ^= gmul(c, gpow2(x, i))
            assert val_pos == want, (h, x, val_pos, want)
            # (1b) Half-trace positive form
            val_ht = lin_eval_basis(lv["kappa_basis_pos"], ident)
            for i, c in enumerate(lv["low_pos"]):
                val_ht ^= gmul(c, gpow2(x, i))
            if s > 0:
                hi_v = 0
                for idx, c in lv["hi_pos"]:
                    hi_v ^= gmul(c, gpow2(x, idx))
                val_ht ^= gpow2(hi_v, s)
            assert val_ht == want
            # (1c) Cartier inverted-Moore form
            val_neg = lin_eval_basis(lv["kappa_basis_neg"], ident)
            for k, c in enumerate(lv["mu"]):
                val_neg ^= gmul(c, gpow2(x, -k))
            assert val_neg == want
            # (1d) Half-trace Cartier form
            val_cht = lin_eval_basis(lv["kappa_basis_ht"], ident)
            for i, c in enumerate(lv["nu_low"]):
                val_cht ^= gmul(c, gpow2(x, i))
            if s > 0:
                hi_c = 0
                for j, c in enumerate(lv["m_hi_coeffs"]):
                    hi_c ^= gmul(c, gpow2(x, j))
                val_cht ^= gpow2(hi_c, -s)
            assert val_cht == want
        # Verify kappa(0) == 0
        assert lin_eval_basis(lv["kappa_basis_pos"], 0) == 0
        assert lin_eval_basis(lv["kappa_basis_neg"], 0) == 0
        assert lin_eval_basis(lv["kappa_basis_ht"], 0) == 0
    # Verify H_6 self-duality at h=0
    assert levels[0]["low_pos"] == [c for _, c in levels[0]["hi_pos"]]
    suite1 = dict(
        status="VERIFIED",
        field_modulus_hex=hex(MOD),
        exhaustive_field_elements=4096,
        depths_checked=12,
        total_evaluations=4096 * 12 * 4,
        h0_H6_self_dual=True,
        eta_hex=[hex(v) for v in eta],
        errors=0,
    )
    print("Suite 1 OK", round(time.monotonic() - t0, 2), flush=True)

    # ----- Load verified R2/R3/R5 inputs -----
    all_inputs, sha_common = load_inputs()
    directed_rows = all_inputs[102400:]  # 154 directed cases (40 common + 114 extra)
    assert len(directed_rows) == 154
    # Deterministic subsample of 500 weighted cases (stride 204 covers 0..101796 uniformly)
    weighted_idx = [i * 204 for i in range(500)]
    weighted_rows = all_inputs[weighted_idx]
    cohort = np.vstack([directed_rows, weighted_rows])  # 654 cases total

    # ----- SUITE 2 & SUITE 3: Full 12-level tree verification (Affine Half-Trace B, Cartier-Horner Q,
    #       Half-Trace Cartier Q, Niederreiter fixed point, Sylvester-Bezout C_1^-1, & Deferred-N In-Place) -----
    nodes_checked = 0
    eval_points_checked = 0
    c1_inverses_checked = 0
    c1_order12_checked = 0
    niederreiter_checked = 0
    deferred_N_checked = 0

    for case_i, row in enumerate(cohort):
        xs = [int(v) for v in row[:35]]
        gs = [int(v) for v in row[35:]]
        D_root, N_root = poly_from_roots_and_g(xs, gs)

        # (a) Full 12-level tree via Cartier-Horner Q (and cross-check every node on directed + first 60 weighted)
        full_cross = case_i < 214  # all 154 directed + 60 weighted
        cur_nodes = [(0, 35, D_root, N_root)]
        for h in range(12):
            lv = levels[h]
            bit = lv["bit"]
            nxt_nodes = []
            for ident, r, D, N in cur_nodes:
                nodes_checked += 1
                # Compute Q via Cartier-Horner (ZERO modular reductions!)
                Q_ch = cartier_horner_Q(D, r, lv, ident)
                DL = pgcd_monic(D, Q_ch)
                m_L = pdeg(DL)
                DR, remD = pdivmod(D, DL)
                assert not remD and pdeg(DR) == r - m_L
                # Verify Q_ch == DL * DR'
                assert Q_ch == pmul(DL, pderiv(DR))

                if full_cross:
                    # Cross-check Half-Trace Cartier Q
                    Q_ht = cartier_halftrace_Q(D, r, lv, ident)
                    assert Q_ht == Q_ch
                    # Cross-check Niederreiter differential equation: C_1(Q) == Q and Q'D + QD' == Q^2
                    assert cartier_c1(Q_ch, D, r) == Q_ch
                    assert padd(pmul(pderiv(Q_ch), D), pmul(Q_ch, pderiv(D))) == psq(Q_ch)
                    niederreiter_checked += 1
                    # Cross-check r-point evaluation of C_1 on Z_0 (and on Q_ch)
                    if r >= 2 and h in (0, 1, 5, 6, 10):
                        Z0 = z0_from_D(D, r)
                        assert cartier_c1_eval_points(Z0, D, r) == cartier_c1(Z0, D, r)
                        eval_points_checked += 1
                    # Cross-check Sylvester-Bezout exact local inverse C_1^(-1) on N and Z_0
                    if h in (0, 1, 4, 8):
                        Z0 = z0_from_D(D, r)
                        Z1 = cartier_c1(Z0, D, r)
                        assert cartier_c1_inverse_physical(Z1, D, r) == Z0
                        CN = cartier_c1(N, D, r)
                        assert cartier_c1_inverse_physical(CN, D, r) == N
                        c1_inverses_checked += 2
                    # Cross-check C_1^12 == id on Z_0 and N at root h=0
                    if h == 0:
                        Z0 = z0_from_D(D, r)
                        W = Z0
                        for _ in range(12):
                            W = cartier_c1(W, D, r)
                        assert W == Z0
                        Wn = N
                        for _ in range(12):
                            Wn = cartier_c1(Wn, D, r)
                        assert Wn == N
                        c1_order12_checked += 2
                    # Cross-check Identity 1 (Affine Half-Trace B) vs naive tree.cpp B
                    B_ht = mask_affine_halftrace(N, D, r, lv, ident)
                    B_naive = mask_naive(N, D, r, bit)
                    assert B_ht == B_naive
                    assert pgcd_monic(D, B_ht) == DL
                    # Split N via B_ht
                    if m_L > 0:
                        NL, remL = pdivmod(padd(N, B_ht), DR)
                        assert not remL
                    else:
                        NL = []
                    if r - m_L > 0:
                        NR, remR = pdivmod(B_ht, DL)
                        assert not remR
                    else:
                        NR = []
                else:
                    # D-only tree! (N deferred to leaves)
                    NL = []
                    NR = []
                if m_L > 0:
                    nxt_nodes.append((2 * ident, m_L, DL, NL))
                if r - m_L > 0:
                    nxt_nodes.append((2 * ident + 1, r - m_L, DR, NR))
            cur_nodes = nxt_nodes

        # Extract sorted roots from D-tree leaves and verify exact match with xs (and gs if full_cross)
        rec_xs = []
        rec_gs_tree = []
        for ident, r, D, N in cur_nodes:
            if ident == 0:
                assert D == [0] * r + [1]
                rec_xs.extend([0] * r)
                if full_cross:
                    assert N == []
                    rec_gs_tree.extend([0] * r)
            else:
                assert r == 1 and D == [ident, 1]
                rec_xs.append(ident)
                if full_cross:
                    assert len(N) == 1 and N[0] != 0
                    rec_gs_tree.append(N[0])
        assert rec_xs == xs
        if full_cross:
            assert rec_gs_tree == gs

        # (b) Suite 3: Deferred-N In-Place Newton + Partial-Fraction Leaf Extraction (ALL 654 cases!)
        g_out = deferred_N_to_g_inplace(N_root, rec_xs)
        assert g_out == gs, (case_i, g_out[:5], gs[:5])
        N_back = deferred_g_to_N_inplace(g_out, rec_xs)
        assert N_back == N_root
        deferred_N_checked += 1

    suite2_3 = dict(
        status="VERIFIED",
        cohort_cases=len(cohort),
        directed_cases=len(directed_rows),
        weighted_cases=len(weighted_rows),
        full_cross_cases=214,
        nodes_split_via_cartier=nodes_checked,
        niederreiter_fixed_points_checked=niederreiter_checked,
        r_point_eval_checked=eval_points_checked,
        sylvester_bezout_inverses_checked=c1_inverses_checked,
        cartier_order12_checked=c1_order12_checked,
        deferred_N_inplace_roundtrips=deferred_N_checked,
        errors=0,
    )
    print("Suites 2 & 3 OK", round(time.monotonic() - t0, 2), flush=True)

    # ----- SUITE 4: Additive Folding Tower & Exact Pullback Rational Reconstruction -----
    folding_checked = 0
    matched_pair_cases = 0
    for case_i in range(len(directed_rows) + 50):
        row = cohort[case_i]
        xs = [int(v) for v in row[:35]]
        gs = [int(v) for v in row[35:]]
        D_root, _ = poly_from_roots_and_g(xs, gs)
        rL_true = sum(1 for x in xs if ((x >> 11) & 1) == 0)
        rR_true = 35 - rL_true

        # Forward tower F_0 -> F_1 -> ... -> F_11
        Fs = [D_root]
        for k in range(11):
            F_next, A_k, B_k = fold_step(Fs[-1], eta[k])
            if case_i < 20:
                assert recompose_AB(A_k, B_k, eta[k]) == Fs[-1]
            Fs.append(F_next)
        # Check F_11(Y_11) == Y_11^rL * (Y_11 + eta_11)^rR
        want_F11 = [0] * rL_true + [1]
        for _ in range(rR_true):
            want_F11 = pmul(want_F11, [eta[11], 1])
        assert Fs[11] == want_F11

        # Pullback L_11 -> L_10 -> ... -> L_0 on first 75 cases (all k=0..35 patterns + shifts)
        if case_i < 75:
            L_cur = [0] * rL_true + [1]
            for k in range(10, -1, -1):
                A_k, B_k = decompose_AB(Fs[k], eta[k])
                if pdeg(pgcd_monic(pgcd_monic(A_k, B_k), L_cur)) > 0:
                    matched_pair_cases += 1
                L_cur = unfold_split_step(Fs[k], L_cur, eta[k])
            # Compare L_cur against true D_L
            DL_exact = [1]
            for x in xs:
                if ((x >> 11) & 1) == 0:
                    DL_exact = pmul(DL_exact, [x, 1])
            assert L_cur == DL_exact
        folding_checked += 1

    suite4 = dict(
        status="VERIFIED",
        folding_towers_checked=folding_checked,
        full_11step_pullbacks_checked=75,
        matched_pair_stripping_events=matched_pair_cases,
        errors=0,
    )
    print("Suite 4 OK", round(time.monotonic() - t0, 2), flush=True)

    # ----- SUITE 5: Type I ONB & Basis-Invariance / Modular Composition Comparison -----
    zeta13, onb, delta_nb, dual_nb, cn_val = build_type1_onb()
    suite5 = dict(
        status="VERIFIED",
        type1_onb_zeta13_hex=hex(zeta13),
        dual_nb_delta_hex=hex(delta_nb),
        multiplication_complexity_CN=cn_val,
        degree_doubling_lower_bound_h0=math.ceil(math.log2(2048 / 34)),
        brent_kung_modcomp_r35_min_modmuls=11,
        brent_kung_modcomp_r35_matrix_mul12=6 * 6 * 35,
        errors=0,
    )

    # ----- SUITE 6: All 7 Explicit Falsification Witnesses W1-W7 -----
    # W1: Naive gcd(D, T) fails at m >= 2
    x_right = 2048  # bit 11 == 1
    assert TRACE[gmul(DUAL[11], x_right)] == 1
    D_w1 = pmul([0, 0, 1], [x_right, 1])  # X^2 (X + 2048)
    T_w1 = pmod([0] + [DUAL[11]] + [0], D_w1)  # compute exact Tr(alpha_11 X) mod D_w1
    Xpow = [0, 1]
    T_full_w1 = []
    a = DUAL[11]
    for i in range(12):
        T_full_w1 = padd(T_full_w1, pscale(Xpow, a))
        if i < 11:
            Xpow = pmod(psq(Xpow), D_w1)
            a = SQ[a]
    gcd_DT_w1 = pgcd_monic(D_w1, T_full_w1)
    Q_w1 = cartier_horner_Q(D_w1, 3, levels[0], 0)
    gcd_DQ_w1 = pgcd_monic(D_w1, Q_w1)
    assert gcd_DT_w1 == [0, 1]  # only X, NOT X^2!
    assert gcd_DQ_w1 == [0, 0, 1]  # exact X^2!

    # W2: Squaring P -> P^2 mod D is non-injective at m >= 2
    D_w2 = pmul([0, 0, 1], [1, 1])  # X^2 (X + 1)
    Pa_w2 = [0, 1, 1]  # X (X + 1) != 0
    Pb_w2 = []  # 0
    assert pmod(psq(Pa_w2), D_w2) == [] == pmod(psq(Pb_w2), D_w2)

    # W3: Sylvester matrix S_D of (D_0, D_1) is singular off physical subspace at m >= 2
    M_off_w3 = [1, 1]  # 1 + X (not divisible by X^2)
    assert cartier_c1(M_off_w3, D_w2, 3) == []
    # Yet on physical subspace {c X^2}: C_1(c X^2) = sqrt(c) X^2 != 0
    assert cartier_c1([0, 0, 5], D_w2, 3) == [0, 0, SQRT[5]]

    # W4: Non-zero constant term kappa(0) != 0 breaks zero-padding at odd m = 1
    D_w4 = pmul([0, 1], [x_right, 1])  # X (X + 2048), m = 1 odd
    Q_good_w4 = cartier_horner_Q(D_w4, 2, levels[0], 0)
    Q_bad1_w4 = padd(Q_good_w4, pderiv(D_w4))          # kappa = 1 flips X <-> X+2048!
    Q_bad2_w4 = padd(Q_good_w4, pscale(pderiv(D_w4), 2))  # kappa = 2 loses all roots!
    assert pgcd_monic(D_w4, Q_good_w4) == [0, 1]       # exact X
    assert pgcd_monic(D_w4, Q_bad1_w4) == [x_right, 1] # flipped to X + 2048, lost X!
    assert pgcd_monic(D_w4, Q_bad2_w4) == [1]          # gcd = 1, lost X!

    # W5: Extended GCD of (D, Q) gives Bezout for (D_R, D_R'), NOT (D_L, D_R)
    D_w5 = pmul(pmul([1, 1], [2, 1]), pmul([2048, 1], [2049, 1]))  # DL=(X+1)(X+2), DR=(X+2048)(X+2049)
    Q_w5 = cartier_horner_Q(D_w5, 4, levels[0], 0)
    DL_w5, a_w5, b_w5 = pegcd(D_w5, Q_w5)
    DR_w5, _ = pdivmod(D_w5, DL_w5)
    assert pmod(padd(pmul(a_w5, DR_w5), pmul(b_w5, pderiv(DR_w5))), DR_w5) == [1]
    assert pmod(pmul(b_w5, DL_w5), DR_w5) != [1]  # b_w5 is NOT DL^(-1) mod DR!

    # W6: Additive folding F_k -> F_{k+1} is 2^(unmatched)-to-1 (non-injective)
    # Roots {2, 4} vs {3, 4} have identical s_1(x) = x^2 + x since s_1(2)==s_1(3)!
    Da_w6 = pmul([2, 1], [4, 1])
    Db_w6 = pmul([3, 1], [4, 1])
    assert Da_w6 != Db_w6
    assert fold_step(Da_w6, eta[0])[0] == fold_step(Db_w6, eta[0])[0]

    # W7: Normal-basis dual Frobenius does NOT transfer T_0 mod D -> T_1 mod D
    # Pick x1, x2 with Tr(dual_nb[0]*x) == 0 for both, but Tr(dual_nb[1]*x1)==0, Tr(dual_nb[1]*x2)==1
    x1_w7 = onb[2]  # nb coord 0 is 0, coord 1 is 0
    x2_w7 = onb[1]  # nb coord 0 is 0, coord 1 is 1
    assert TRACE[gmul(dual_nb[0], x1_w7)] == 0 and TRACE[gmul(dual_nb[0], x2_w7)] == 0
    assert TRACE[gmul(dual_nb[1], x1_w7)] == 0 and TRACE[gmul(dual_nb[1], x2_w7)] == 1
    D_w7 = pmul([x1_w7, 1], [x2_w7, 1])

    def trace_poly_mod(alpha_elem, D_poly):
        Xp = [0, 1]
        T = []
        aa = alpha_elem
        for i in range(12):
            T = padd(T, pscale(Xp, aa))
            if i < 11:
                Xp = pmod(psq(Xp), D_poly)
                aa = SQ[aa]
        return T

    T0_w7 = trace_poly_mod(dual_nb[0], D_w7)
    T1_w7 = trace_poly_mod(dual_nb[1], D_w7)
    assert T0_w7 == [] and T1_w7 != []
    # Also verify coefficient-Frobenius sigma(X^2 mod D_w7) != X^2 mod D_w7
    X2_mod = pmod([0, 0, 1], D_w7)
    sigma_X2_mod = [SQ[c] for c in X2_mod]
    assert sigma_X2_mod != X2_mod

    suite6 = dict(
        status="VERIFIED",
        W1_naive_gcd_DT_fails_at_m2=dict(D_roots=[0, 0, x_right], gcd_DT=gcd_DT_w1, gcd_DQ=gcd_DQ_w1),
        W2_squaring_non_injective_at_m2=dict(D=D_w2, Pa=Pa_w2, Pb=Pb_w2, common_square=[]),
        W3_sylvester_singular_off_physical=dict(D=D_w2, M_off=M_off_w3, C1_M_off=[]),
        W4_nonzero_kappa0_breaks_odd_m=dict(
            D=D_w4,
            gcd_good=pgcd_monic(D_w4, Q_good_w4),
            gcd_bad_kappa1=pgcd_monic(D_w4, Q_bad1_w4),
            gcd_bad_kappa2=pgcd_monic(D_w4, Q_bad2_w4),
        ),
        W5_egcd_DQ_bezout_mismatch=dict(DL=DL_w5, DR=DR_w5, b_times_DL_mod_DR=pmod(pmul(b_w5, DL_w5), DR_w5)),
        W6_folding_collision=dict(Da=Da_w6, Db=Db_w6, common_F1=fold_step(Da_w6, eta[0])[0]),
        W7_normal_basis_non_transfer=dict(
            x1=x1_w7, x2=x2_w7, D=D_w7, T0_mod_D=T0_w7, T1_mod_D=T1_w7, sigma_X2_ne_X2=True
        ),
        errors=0,
    )
    print("Suites 5 & 6 OK", round(time.monotonic() - t0, 2), flush=True)

    # ----- SUITE 7: Cost Accounting & VQCC Width/Budget Table -----
    cohort_xs = [row[:35] for row in cohort]
    costs = count_tree_costs(levels, cohort_xs)
    budgets = {
        str(Q): round(TARGET_SCORE / (R0 * Q * Q), 6)
        for Q in (876, 1000, 1260, 1271, 1691, 2111, 2520)
    }
    suite7 = dict(
        status="PROJECTED_ARITHMETIC_MODEL_ONLY",
        note="Word-level mul12 counts and VQCC Q^2 budgets. Does NOT include routing, reversible GCD, header encode/decode, H/H^-1, or HMR gate synthesis.",
        T_per_mul12_ref=42,
        vqcc_290B_T_budget_by_Q=budgets,
        costs=costs,
    )

    peak_rss = psutil.Process().memory_info().peak_wset
    elapsed = round(time.monotonic() - t0, 3)

    receipt = dict(
        track="gemini_trace",
        scope="Algebraic/structural identities, exact finite-field verification, and falsification witnesses W1-W7. No full gate-level tree circuit, no HMR test, no KMB/verifier/upload.",
        common_shots_sha256=sha_common,
        runtime_s=elapsed,
        peak_RSS_bytes=peak_rss,
        VERIFIED=dict(
            suite1_affine_and_halftrace=suite1,
            suite2_3_cartier_and_deferred_N=suite2_3,
            suite4_additive_folding=suite4,
            suite5_normal_basis=suite5,
            suite6_witnesses_W1_W7=suite6,
        ),
        PROJECTED=suite7,
        CERTIFIED=dict(
            archive="#76",
            Q=889,
            score_B=306.231705418,
            errors=0,
            official_shots=307200,
            not_rerun=True,
        ),
    )

    (HERE / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print("ALL SUITES VERIFIED", "elapsed_s=", elapsed, "peak_RSS=", peak_rss, flush=True)
    print(json.dumps(costs["worst_case_deg35_path_mul12"], indent=2))
    print(json.dumps(costs["root_h0_deg35_mul12"], indent=2))
    print(json.dumps(costs["empirical_cohort"], indent=2))


if __name__ == "__main__":
    main()
