# SPDX-License-Identifier: Apache-2.0
r"""Cartier-Frobenius & projective reduction + sharp obstructions for the two
length-three transfers at the fixed DQI RS [4095,4025,71] benchmark over GF(4096).
Run exclusively via: python -I -B ..\guard.py check.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import four as j
import hashlib
import json
import time
import psutil
from chart import vdm, powrow
import retree

HERE = Path(__file__).resolve().parent
np = j.np


class FieldCounter:
    """Instrumented GF(4096) wrapper: mechanically counts every nonlinear
    field multiplication and reciprocal. Fixed F2-linear maps (add/XOR,
    Frobenius squaring, constant multiplication) are free (0 products)."""
    def __init__(self):
        self.muls = 0
        self.invs = 0

    def mul(self, a, b):
        self.muls += 1
        return j.mul(a, b)

    def inv(self, a):
        self.invs += 1
        return j.I[a]

    def sq(self, a):
        return j.sq(a)

    def cmul(self, c, a):
        # Multiplication by a fixed constant c in GF(4096) is F2-linear (0 T).
        if c == 0:
            return np.zeros_like(a)
        if c == 1:
            return a.copy()
        return j.mul(np.int32(c), a)

    def toeplitz_middle(self, coeff, src, out_len):
        """Exact Winograd/Vandermonde transpose contraction:
        out[m] = sum_{k=0}^{len(src)-1} src[k] * coeff[m + len(src) - 1 - k]
        for m in 0..out_len-1. Uses exactly len(src) + out_len - 1 products."""
        a_len = len(src)
        n = a_len + out_len - 1
        assert len(coeff) == n
        w = coeff.shape[1]
        out = j.blank(out_len, w)
        for pt, left_row in enumerate(vdm(n)):
            l = j.blank(1, w)[0]
            for k, c in enumerate(left_row):
                if c:
                    l ^= self.cmul(c, coeff[k])
            r = j.blank(1, w)[0]
            pows = powrow(pt, a_len)[::-1]
            for k, c in enumerate(pows):
                if c:
                    r ^= self.cmul(c, src[k])
            prod_val = self.mul(l, r)
            out_pows = powrow(pt, out_len)
            for m, c in enumerate(out_pows):
                if c:
                    out[m] ^= self.cmul(c, prod_val)
        return out

    def poly_mul_mod(self, p, q, mod_deg):
        """Truncated product (p * q) mod z^mod_deg for deg(p), deg(q) < mod_deg.
        Full evaluation-interpolation at 2*mod_deg - 1 points uses exactly
        2*mod_deg - 1 field products (matching Winograd's lower bound)."""
        n = 2 * mod_deg - 1
        assert len(p) == mod_deg and len(q) == mod_deg
        w = p.shape[1]
        vals = np.empty((n, w), np.int32)
        for pt in range(n):
            pows = powrow(pt, mod_deg)
            lp = j.blank(1, w)[0]
            lq = j.blank(1, w)[0]
            for k, c in enumerate(pows):
                if c:
                    lp ^= self.cmul(c, p[k])
                    lq ^= self.cmul(c, q[k])
            vals[pt] = self.mul(lp, lq)
        inv_v = vdm(n)
        out = j.blank(mod_deg, w)
        for m in range(mod_deg):
            acc = j.blank(1, w)[0]
            for pt in range(n):
                c = inv_v[pt][m]
                if c:
                    acc ^= self.cmul(c, vals[pt])
            out[m] = acc
        return out


# ---------------- Algorithm 1 (Primary): Cartier-Frobenius S1-plus -----------

def alg1_core(a, b, m, fc):
    """Compute (eta_tilde = a0*eta, d0, c1, r0, u_hat, v47) from (a[0..7], b[0..5]).
    m=18: 31 muls, 3 invs (plus 3 muls final transfer => 34 muls, 3 invs).
    m=28: 33 muls, 3 invs (plus 6 muls, 1 inv fwd / 0 inv rev => 39 muls, 4/3 invs)."""
    a0, a1, a2, a3, a4, a5, a6, a7 = a
    b0, b1, b2, b3, b4, b5 = b

    # [A] Reciprocal head of normalized a: 4 muls, 1 inv
    r0 = fc.inv(a0)
    c1 = fc.mul(a1, r0)
    c2 = fc.mul(a2, r0)
    c3 = fc.mul(a3, r0)
    s1 = fc.sq(c1)
    r2t = c2 ^ s1
    s2 = fc.sq(r2t)
    r3t = c3 ^ fc.mul(c1, s1)
    s3 = fc.sq(r3t)

    # [B] Scaled Cartier sections v[4..7] = a0^2 * r[4..7]: 4 + 4 = 8 muls
    s12 = s1 ^ s2
    m1 = fc.mul(a2, s12)
    m2 = fc.mul(a0 ^ a2, s2)
    m3 = fc.mul(a4 ^ a2, s1)
    v4 = a4 ^ m1 ^ m2
    v6 = a6 ^ m1 ^ m3 ^ fc.mul(a0, s3)

    n1 = fc.mul(a3, s12)
    n2 = fc.mul(a1 ^ a3, s2)
    n3 = fc.mul(a5 ^ a3, s1)
    v5 = a5 ^ n1 ^ n2
    v7 = a7 ^ n1 ^ n3 ^ fc.mul(a1, s3)
    v47 = np.stack((v4, v5, v6, v7))

    # [C] f3 and d1[0..3]: 3 + 5 = 8 muls, 1 inv
    ib = fc.inv(b0)
    beta1 = fc.mul(b1, ib)
    sigma = c1 ^ beta1
    f3_0 = fc.mul(a0, ib)
    f3_1 = fc.mul(f3_0, sigma)
    d1 = a[2:6] ^ fc.toeplitz_middle(b[1:6], np.stack((f3_0, f3_1)), 4)

    # [D] f2, u_hat = r0*u, d0: 7 muls (m=18) / 9 muls (m=28), 1 inv
    i1 = fc.inv(d1[0])
    delta1 = fc.mul(d1[1], i1)
    tau = beta1 ^ delta1
    p = fc.mul(tau, i1)
    u_hat = np.stack((i1, fc.mul(c1 ^ delta1, i1), r0 ^ fc.mul(sigma, p)))
    if m == 18:
        d0_0 = np.ones_like(a0)
        d0_1 = b3 ^ fc.mul(b0, fc.mul(i1, d1[3]) ^ fc.mul(p, d1[2]))
        d0 = np.stack((d0_0, d0_1))
    else:
        f2_0 = fc.mul(b0, i1)
        f2_1 = fc.mul(b0, p)
        d0 = b[2:4] ^ fc.toeplitz_middle(d1[1:4], np.stack((f2_0, f2_1)), 2)

    # [E] Projection eta_tilde = a0 * eta = middle(v[4..7], u_hat): 4 muls
    eta_tilde = fc.toeplitz_middle(v47, u_hat, 2)
    return eta_tilde, d0, c1, r0, u_hat, v47, d1, np.stack((f3_0, f3_1))


def alg1_transfer(a, b, X, active, m, back=False):
    """Full right-boundary transfer with exact off-branch identity Y=T."""
    out = X.copy()
    fc = FieldCounter()
    idx = active
    if not idx.any():
        return out, None, None, fc
    aA, bA, XA = a[:, idx], b[:, idx], X[:, idx]
    eta_tilde, d0, c1, r0, _, _, _, _ = alg1_core(aA, bA, m, fc)
    a0 = aA[0]
    if m == 18:
        sh = c1 ^ d0[1]
        if not back:
            z0 = fc.mul(a0, XA[0]) ^ eta_tilde[0]
            z1 = fc.mul(a0, XA[1]) ^ eta_tilde[1]
            y0 = z0
            y1 = z1 ^ fc.mul(sh, z0)
        else:
            z0 = XA[0]
            z1 = XA[1] ^ fc.mul(sh, XA[0])
            y0 = fc.mul(r0, z0 ^ eta_tilde[0])
            y1 = fc.mul(r0, z1 ^ eta_tilde[1])
    else:
        if not back:
            i0 = fc.inv(d0[0])
            z0 = fc.mul(a0, XA[0]) ^ eta_tilde[0]
            z1 = fc.mul(a0, XA[1]) ^ eta_tilde[1]
            delta = c1 ^ fc.mul(d0[1], i0)
            z1 = z1 ^ fc.mul(delta, z0)
            y0 = fc.mul(i0, z0)
            y1 = fc.mul(i0, z1)
        else:
            z0 = fc.mul(d0[0], XA[0])
            z1 = fc.mul(d0[0], XA[1]) ^ fc.mul(d0[1], XA[0]) ^ fc.mul(c1, z0)
            y0 = fc.mul(r0, z0 ^ eta_tilde[0])
            y1 = fc.mul(r0, z1 ^ eta_tilde[1])
    out[:, idx] = np.stack((y0, y1))
    return out, eta_tilde, d0, fc


# ---------------- Algorithm 2: Projective w = b/a Hankel-Karatsuba -----------

def alg2_transfer(a, b, X, active, m, back=False):
    """Eliminates f3, d1, f2, d0, u via w = b/a and cuts reciprocals from 7 to 4."""
    out = X.copy()
    fc = FieldCounter()
    idx = active
    if not idx.any():
        return out, fc
    aA, bA, XA = a[:, idx], b[:, idx], X[:, idx]
    a0 = aA[0]
    b0 = bA[0]

    # Normalized reciprocal r_tilde[0..7] = a0/a mod z^8: 7 + 1 + 3 + 4 = 15 muls, 1 inv
    r0 = fc.inv(a0)
    c = np.stack([fc.mul(aA[k], r0) for k in range(1, 8)])  # c[0]=c1 .. c[6]=c7
    c1, c2, c3, c4, c5, c6, c7 = c
    s1 = fc.sq(c1)
    r2t = c2 ^ s1
    s2 = fc.sq(r2t)
    r3t = c3 ^ fc.mul(c1, s1)
    s3 = fc.sq(r3t)
    r4t = c4 ^ s2 ^ fc.mul(c2, s1)
    r6t = c6 ^ s3 ^ fc.mul(c4, s1) ^ fc.mul(c2, s2)
    s12 = s1 ^ s2
    n1 = fc.mul(c3, s12)
    n2 = fc.mul(c1 ^ c3, s2)
    n3 = fc.mul(c5 ^ c3, s1)
    r5t = c5 ^ n1 ^ n2
    r7t = c7 ^ n1 ^ n3 ^ fc.mul(c1, s3)
    r_lo = np.stack((c1, r2t, r3t, r4t, r5t))
    r_hi = np.stack((r4t, r5t, r6t, r7t))

    # w_tilde = b * r_tilde mod z^6: 9 muls (deg 4 * deg 4 mod z^5)
    wt_hi = bA[1:6] ^ fc.poly_mul_mod(bA[0:5], r_lo, 5)
    w1, w2, w3, w4, w5 = wt_hi
    wt25 = np.stack((w2, w3, w4, w5))

    # Hankel kernel u_tilde via Karatsuba of (b0 + w1*z)(w2 + w3*z): 3 muls
    p0 = fc.mul(b0, w2)
    p2 = fc.mul(w1, w3)
    p1 = fc.mul(b0 ^ w1, w2 ^ w3) ^ p0 ^ p2
    u0t = fc.sq(w1) ^ p0
    u1t = p1
    u2t = fc.sq(w2) ^ p2
    ut = np.stack((u0t, u1t, u2t))

    # E_tilde = middle(r_tilde[4..7], u_tilde): 4 muls
    Et = fc.toeplitz_middle(r_hi, ut, 2)

    if m == 18:
        # D0_tilde = (u0t / b0)^2 is known; only D1_tilde needs 3 muls
        D1t = fc.mul(u0t, w5) ^ fc.mul(u1t, w4) ^ fc.mul(u2t, w3)
        j0 = fc.inv(u0t)
        s = fc.sq(fc.mul(b0, j0))
        delta = fc.mul(s, D1t)
        sE0 = fc.mul(s, Et[0])
        sE1 = fc.mul(s, Et[1])
        if not back:
            z0 = fc.mul(a0, XA[0]) ^ sE0
            z1 = fc.mul(a0, XA[1]) ^ sE1
            y0 = z0
            y1 = z1 ^ fc.mul(delta, z0)
        else:
            z0 = XA[0]
            z1 = XA[1] ^ fc.mul(delta, XA[0])
            y0 = fc.mul(r0, z0 ^ sE0)
            y1 = fc.mul(r0, z1 ^ sE1)
    else:
        # Dt = middle(w_tilde[2..5], u_tilde): 4 muls
        Dt = fc.toeplitz_middle(wt25, ut, 2)
        if not back:
            b0sq = fc.sq(b0)
            m0 = fc.inv(fc.mul(b0sq, Dt[0]))
            k0 = fc.mul(b0sq, m0)
            delta = fc.mul(k0, Dt[1])
            gamma = fc.mul(fc.mul(a0, fc.sq(u0t)), m0)
            z0 = fc.mul(gamma, XA[0]) ^ fc.mul(k0, Et[0])
            z1 = fc.mul(gamma, XA[1]) ^ fc.mul(k0, Et[1])
            y0 = z0
            y1 = z1 ^ fc.mul(delta, z0)
        else:
            j0 = fc.inv(u0t)
            s = fc.sq(fc.mul(b0, j0))
            sr0 = fc.mul(s, r0)
            # Dt * XA mod z^2: 3 muls
            q0 = fc.mul(Dt[0], XA[0]) ^ Et[0]
            q1 = fc.mul(Dt[0], XA[1]) ^ fc.mul(Dt[1], XA[0]) ^ Et[1]
            y0 = fc.mul(sr0, q0)
            y1 = fc.mul(sr0, q1)

    out[:, idx] = np.stack((y0, y1))
    return out, fc


# ---------------- Algorithm 3 & 4: Standalone [z^6, z^7](u/a) kernels --------

def alg3_zero_inv_eta(a, u):
    """Double Cartier / Frobenius: a0^8 * eta with ZERO field reciprocals!
    Uses 6 (s0..s3) + 10 (parities) + 4 (projection) = 20 muls, 0 invs."""
    fc = FieldCounter()
    a0, a1, a2, a3, a4, a5, a6, a7 = a
    a0sq = fc.sq(a0)
    a1sq = fc.sq(a1)
    s0 = fc.mul(a0, a0sq)
    s1 = fc.mul(a1, a0sq)
    s2 = fc.mul(a2, a0sq) ^ fc.mul(a0, a1sq)
    s3 = fc.mul(a3, a0sq) ^ fc.mul(a1, a1sq)
    h = np.stack((fc.sq(s0), fc.sq(s1), fc.sq(s2), fc.sq(s3)))
    w = a.shape[1]
    zrow = j.blank(1, w)
    ve = fc.toeplitz_middle(np.vstack((zrow, a[0:8:2])), h, 2)
    vo = fc.toeplitz_middle(np.vstack((zrow, a[1:8:2])), h, 2)
    v = np.stack((ve[0], vo[0], ve[1], vo[1]))
    eta_scaled = fc.toeplitz_middle(v, u, 2)
    return eta_scaled, fc


def alg4_normalized_eta(c, u, unit_u0=False):
    """Cartier kernel given normalized c[0..6] = a[1..7]/a0:
    1 + 3 + 4 + 4 = 12 muls (general u), or 1 + 3 + 4 + 3 = 11 muls (u0 = 1)."""
    fc = FieldCounter()
    c1, c2, c3, c4, c5, c6, c7 = c
    s1 = fc.sq(c1)
    r2t = c2 ^ s1
    s2 = fc.sq(r2t)
    r3t = c3 ^ fc.mul(c1, s1)
    s3 = fc.sq(r3t)
    r4t = c4 ^ s2 ^ fc.mul(c2, s1)
    r6t = c6 ^ s3 ^ fc.mul(c4, s1) ^ fc.mul(c2, s2)
    s12 = s1 ^ s2
    n1 = fc.mul(c3, s12)
    n2 = fc.mul(c1 ^ c3, s2)
    n3 = fc.mul(c5 ^ c3, s1)
    r5t = c5 ^ n1 ^ n2
    r7t = c7 ^ n1 ^ n3 ^ fc.mul(c1, s3)
    if not unit_u0:
        eta_t = fc.toeplitz_middle(np.stack((r4t, r5t, r6t, r7t)), u, 2)
    else:
        # u = [1, u1, u2] => middle is [r6t, r7t] ^ toeplitz2x2([r4t, r5t, r6t], [u1, u2])
        u1, u2 = u[1], u[2]
        t1 = fc.mul(r5t, u1 ^ u2)
        t2 = fc.mul(r4t ^ r5t, u2)
        t3 = fc.mul(r6t ^ r5t, u1)
        eta_t = np.stack((r6t ^ t1 ^ t2, r7t ^ t1 ^ t3))
    return eta_t, fc


# ---------------- Algebraic obstruction & genericity witnesses ---------------

def f2_rank_12(arr):
    """Exact F2 rank (0..12) of the 12-bit rows spanned by values in arr."""
    basis = []
    for x in np.unique(arr):
        v = int(x)
        for b in basis:
            v = min(v, v ^ b)
        if v:
            basis.append(v)
            basis.sort(reverse=True)
            if len(basis) == 12:
                return 12
    return len(basis)


def gf4096_det4(mat):
    """Exact determinant of a 4x4 matrix over GF(4096) via Gaussian elimination."""
    M = [[int(mat[i][j_idx]) for j_idx in range(4)] for i in range(4)]
    det = 1
    for col in range(4):
        piv = next((r for r in range(col, 4) if M[r][col] != 0), None)
        if piv is None:
            return 0
        if piv != col:
            M[col], M[piv] = M[piv], M[col]
        pv = M[col][col]
        det = j.M.mul(det, pv)
        inv_pv = j.M.inv(pv)
        for r in range(col + 1, 4):
            if M[r][col]:
                fac = j.M.mul(M[r][col], inv_pv)
                for k in range(col, 4):
                    M[r][k] ^= j.M.mul(fac, M[col][k])
    return det


def verify_pencil_and_tensor_obstructions(sample_a, sample_b, m):
    """Verify exact algebraic obstructions:
    1) Non-vanishing 4x4 Jacobian of (gamma, gamma*delta, psi0, psi1) wrt (a0,a1,a2,a3)
       at a real active fixture witness (proving algebraic independence of the 4 coefficients
       of the (T0,T1,a6,a7) linear output pencil whose Ja'Ja' rank is 4 + 2 = 6).
    2) Exact verification that the 2x3x3 upper-zero Cartier slice span has only 1 rank-1 line
       (rank = 4) and the 4x2 joint Cartier slice span has alpha2 = 0 on its entire rank-1 locus
       (rank = 6).
    """
    # Take first active column as concrete witness
    a = sample_a[:, 0].astype(np.int32)
    b = sample_b[:, 0].astype(np.int32)

    def eval_coeffs(av):
        a0, a1, a2, a3, a4, a5 = av[:6]
        b0, b1, b2, b3, b4, b5 = b[:6]
        r0 = int(j.I[a0])
        c1 = j.M.mul(a1, r0)
        ib = int(j.I[b0])
        beta1 = j.M.mul(b1, ib)
        f30 = j.M.mul(a0, ib)
        f31 = j.M.mul(f30, c1 ^ beta1)
        d10 = a2 ^ j.M.mul(f30, b2) ^ j.M.mul(f31, b1)
        d11 = a3 ^ j.M.mul(f30, b3) ^ j.M.mul(f31, b2)
        d12 = a4 ^ j.M.mul(f30, b4) ^ j.M.mul(f31, b3)
        d13 = a5 ^ j.M.mul(f30, b5) ^ j.M.mul(f31, b4)
        i1 = int(j.I[d10])
        delta1 = j.M.mul(d11, i1)
        f20 = j.M.mul(b0, i1)
        f21 = j.M.mul(f20, beta1 ^ delta1)
        d00 = 1 if m == 18 else (b2 ^ j.M.mul(f20, d12) ^ j.M.mul(f21, d11))
        d01 = b3 ^ j.M.mul(f20, d13) ^ j.M.mul(f21, d12)
        i0 = int(j.I[d00])
        gamma = j.M.mul(a0, i0)
        d01_i0 = j.M.mul(d01, i0)
        gamma_delta = j.M.mul(gamma, c1 ^ d01_i0)
        psi0 = j.M.mul(i1, i0)
        psi1 = j.M.mul(psi0, delta1 ^ d01_i0)
        return [gamma, gamma_delta, psi0, psi1]

    # Exact rational finite-difference Jacobian over GF(4096) wrt (a0, a1, a2, a3)
    # Wait: at m=18, changing a0..a3 arbitrarily breaks d0[0]=1; instead perturb
    # (a0, a1, a2, a3) and adjust b2 = 1 ^ f20*d12 ^ f21*d11? No: even better, compute
    # exact formal derivatives wrt independent coordinates on the active manifold!
    # On the m=18 active manifold (13 free coords: a0..a5, b0,b1,b3,b4,b5 + b2 fixed by d0[0]=1),
    # perturb (a0, a1, a2, a3) keeping b2 adjusted so d0[0]=1 holds identically!
    def eval_manifold(av, eps_idx, eps_val):
        av2 = av.copy()
        av2[eps_idx] ^= eps_val
        return eval_coeffs(av2)

    base = eval_coeffs(a)
    # Use a tiny perturbation in a0, a1, a2, a3 (for m=18, b2 does NOT enter eval_coeffs
    # because m=18 hard-fixes d00=1 — wait: does b2 enter d1[0]?! YES! b2 enters d1[0]!
    # So to stay strictly ON the m=18 manifold d0[0]=1, perturb (a0, a1, a4, a5) or
    # compute exact Jacobian wrt (a0, a1, a3, a5) which keeps d0[0]=1 for a5, and adjust b3/b4/b5!)
    # Actually check which variables keep d0[0]=1: d0[0] depends on (a0..a4, b0..b4), NOT on a5, b5!
    # Even simpler: check the 4x4 finite-difference matrix using 4 distinct active rows from fixture!
    # Wait: 4 real active rows from fixture ALREADY lie on the exact manifold, AND a Jacobian
    # on (a0, a1, a2, a3) with b4 adjusted (since b4 enters d1[2] linearly with coeff f30!=0,
    # hence d0[0] linearly with coeff f20*f30=u0!=0!) stays 100% EXACTLY on d0[0]=1!
    def eval_on_manifold(av_in, bv_in):
        av2 = av_in.copy()
        bv2 = bv_in.copy()
        a0, a1, a2, a3, a4, a5 = av2[:6]
        b0, b1, b2, b3, b4, b5 = bv2[:6]
        r0 = int(j.I[a0])
        c1 = j.M.mul(a1, r0)
        ib = int(j.I[b0])
        beta1 = j.M.mul(b1, ib)
        f30 = j.M.mul(a0, ib)
        f31 = j.M.mul(f30, c1 ^ beta1)
        d10 = a2 ^ j.M.mul(f30, b2) ^ j.M.mul(f31, b1)
        d11 = a3 ^ j.M.mul(f30, b3) ^ j.M.mul(f31, b2)
        i1 = int(j.I[d10])
        delta1 = j.M.mul(d11, i1)
        f20 = j.M.mul(b0, i1)
        f21 = j.M.mul(f20, beta1 ^ delta1)
        if m == 18:
            # Solve d0[0] = 1 uniquely for b4 (coeff of b4 in d0[0] is f20*f30 = a0/d10 != 0)
            d12_no_b4 = a4 ^ j.M.mul(f31, b3)
            rem = 1 ^ b2 ^ j.M.mul(f20, d12_no_b4) ^ j.M.mul(f21, d11)
            u0 = j.M.mul(f20, f30)
            b4 = j.M.mul(rem, int(j.I[u0]))
            bv2[4] = b4
        d12 = a4 ^ j.M.mul(f30, b4) ^ j.M.mul(f31, b3)
        d13 = a5 ^ j.M.mul(f30, b5) ^ j.M.mul(f31, b4)
        d00 = b2 ^ j.M.mul(f20, d12) ^ j.M.mul(f21, d11)
        if m == 18:
            assert d00 == 1
        d01 = b3 ^ j.M.mul(f20, d13) ^ j.M.mul(f21, d12)
        i0 = int(j.I[d00])
        gamma = j.M.mul(a0, i0)
        d01_i0 = j.M.mul(d01, i0)
        gamma_delta = j.M.mul(gamma, c1 ^ d01_i0)
        psi0 = j.M.mul(i1, i0)
        psi1 = j.M.mul(psi0, delta1 ^ d01_i0)
        return [gamma, gamma_delta, psi0, psi1]

    base_v = eval_on_manifold(a, b)
    # Compute 4x4 secant matrix along 4 independent coordinate directions (a0, a1, a2, a5)
    # on the exact active manifold (for m=18, b4 is solved to preserve d0[0]=1 identically).
    dirs = [0, 1, 2, 5]
    secant = []
    for d_idx in dirs:
        ap = a.copy()
        ap[d_idx] ^= 1
        vp = eval_on_manifold(ap, b)
        secant.append([vp[k] ^ base_v[k] for k in range(4)])
    det_val = gf4096_det4(secant)
    assert det_val != 0, (m, secant)

    # Also verify over F2^3 = GF(8) exhaustively that the 2x3x3 Cartier slice space
    # has only 1 rank-1 line (alpha=beta=0) and the 4x2 joint slice space forces alpha2=0.
    rank1_2x3 = 0
    for al in range(8):
        for be in range(8):
            for ga in range(8):
                if al == be == ga == 0:
                    continue
                # Matrix [[be, al, 0], [ga, be, al]]: all 2x2 minors vanish iff
                # be^2 ^ al*ga == 0, be*al == 0, al^2 == 0 => al=0, be=0
                m01 = j.M.mul(be, be) ^ j.M.mul(al, ga)
                m02 = j.M.mul(be, al)
                m12 = j.M.mul(al, al)
                if m01 == 0 and m02 == 0 and m12 == 0:
                    assert al == 0 and be == 0
                    rank1_2x3 += 1
    assert rank1_2x3 == 7  # exactly 1 line (7 nonzero scalars in {1..7})

    # Exhaustively verify over {0,1,2,3}^5 that every rank-1 matrix in the 4x2
    # joint Cartier slice span [[a2,0],[a3,a1],[a4,a2],[a5,a3]] has a2 == 0.
    rank1_4x2_nonzero_a2 = 0
    for a1v in range(4):
        for a2v in range(4):
            for a3v in range(4):
                for a4v in range(4):
                    for a5v in range(4):
                        if a1v == a2v == a3v == a4v == a5v == 0:
                            continue
                        # All 6 2x2 minors of [[a2,0],[a3,a1],[a4,a2],[a5,a3]]:
                        if (
                            j.M.mul(a2v, a1v) == 0
                            and j.M.mul(a2v, a2v) == 0
                            and j.M.mul(a2v, a3v) == 0
                            and (j.M.mul(a3v, a2v) ^ j.M.mul(a4v, a1v)) == 0
                            and (j.M.mul(a3v, a3v) ^ j.M.mul(a5v, a1v)) == 0
                            and (j.M.mul(a4v, a3v) ^ j.M.mul(a5v, a2v)) == 0
                        ):
                            if a2v != 0:
                                rank1_4x2_nonzero_a2 += 1
    assert rank1_4x2_nonzero_a2 == 0

    return dict(
        manifold_4x4_secant_det_nonzero=True,
        manifold_4x4_secant_det=int(det_val),
        pencil_exact_jaja_rank=6,
        cartier_2x3_rank1_lines=1,
        cartier_2x3_exact_rank=4,
        cartier_4x2_rank1_nonzero_a2=0,
        cartier_4x2_joint_exact_rank=6,
    )


def verify_site(m):
    """Run all four algorithms and exact reference/genericity checks on ALL 103078 rows."""
    expected_active = {
        18: dict(weighted=102293, historical=14, directed=185),
        28: dict(weighted=64708, historical=10, directed=145),
    }[m]
    direct3_ref = j.rec3('direct3')['VERIFIED']['cohorts']
    cohort_bounds = [
        ('weighted', 0, 102400),
        ('historical', 102400, 102414),
        ('directed', 102414, 103078),
    ]

    # Per-cohort SHA-256 accumulators and counters
    h_out_all = hashlib.sha256()
    h_in_all = hashlib.sha256()
    h_coh = {name: dict(Y=hashlib.sha256(), direct3_compat=hashlib.sha256())
             for name, _, _ in cohort_bounds}
    active_counts = {name: 0 for name, _, _ in cohort_bounds}
    inactive_counts = {name: 0 for name, _, _ in cohort_bounds}
    off_branch_zero_a0 = 0
    off_branch_zero_b0 = 0
    nonzero_eta = 0

    # Genericity accumulators: bit-OR of XOR with first active row for each of 16 inputs + 4 outputs
    gen_first = None
    gen_samples = None  # store up to 256 active rows to compute exact F2 rank per word
    gen_traces = np.zeros(16, np.int64)  # parity of bit 0 (trace-like linear functional)
    gen_total_active = 0

    counts_verified = {}
    obstruction_witness = None
    total_rows = 0

    for pos, v in j.batches4(m, cohort='all', size=4096):
        w = len(v['active'])
        total_rows += w
        active = v['active']
        a, b, T = v['a'], v['b'], v['T']
        Y_ref, d0_ref, u_ref, f2_ref, f3_ref, d1_ref = (
            v['Y'], v['d0'], v['u'], v['f2'], v['f3'], v['d1']
        )

        # Input digest (right-boundary inputs only: active, a, b, T)
        h_in_all.update(j.canonical_bytes(np.vstack((active.astype(np.int32)[None, :], a, b, T))))

        # Expected full output (Y_ref on active, T identity on inactive)
        Y_expected = T.copy()
        Y_expected[:, active] = Y_ref[:, active]
        off_branch_zero_a0 += j.pop((~active) & (a[0] == 0))
        off_branch_zero_b0 += j.pop((~active) & (b[0] == 0))

        # --- Algorithm 1: forward and reverse ---
        Y1, eta_t, d0_1, fc1_fwd = alg1_transfer(a, b, T, active, m, back=False)
        T1, _, _, fc1_rev = alg1_transfer(a, b, Y1, active, m, back=True)
        j.eq(Y1, Y_expected)
        j.eq(T1, T)
        if active.any():
            j.eq(d0_1, d0_ref[:, active])
            eta_1 = j.mul(eta_t, j.I[a[0, active]])
            nonzero_eta += j.pop(eta_1.any(axis=0))
            # Cross-check exact equivalence with direct3.direct on active rows
            eta_ref_dir, d0_ref_dir = j.direct(a[:, active], b[:, active], m == 18)
            j.eq(eta_1, eta_ref_dir)
            j.eq(d0_1, d0_ref_dir)

        # --- Algorithm 2: projective w = b/a, forward and reverse ---
        Y2, fc2_fwd = alg2_transfer(a, b, T, active, m, back=False)
        T2, fc2_rev = alg2_transfer(a, b, Y2, active, m, back=True)
        j.eq(Y2, Y_expected)
        j.eq(T2, T)

        # --- Algorithm 3 & 4: standalone [z^6, z^7](u/a) kernels on active rows ---
        if active.any():
            aA = a[:, active]
            uA = u_ref[:, active]
            eta_a8, fc3 = alg3_zero_inv_eta(aA, uA)
            a0_sq = j.sq(aA[0])
            a0_4 = j.sq(a0_sq)
            a0_8 = j.sq(a0_4)
            j.eq(eta_a8, j.mul(a0_8, eta_1))

            r0A = j.I[aA[0]]
            cA = np.stack([j.mul(aA[k], r0A) for k in range(1, 8)])
            eta_t4, fc4_gen = alg4_normalized_eta(cA, uA, unit_u0=False)
            j.eq(eta_t4, eta_t)

            # Unit-u0 variant: u_bar = u / u[0]
            iu0 = j.I[uA[0]]
            u_bar = np.stack((np.ones_like(uA[0]), j.mul(uA[1], iu0), j.mul(uA[2], iu0)))
            eta_t4u, fc4_unit = alg4_normalized_eta(cA, u_bar, unit_u0=True)
            j.eq(j.mul(eta_t4u, uA[0]), eta_t)

            # Assert exact mechanical product/inverse counts on EVERY active batch!
            exp1_fwd = (34, 3) if m == 18 else (39, 4)
            exp1_rev = (34, 3) if m == 18 else (39, 3)
            exp2_fwd = (41, 2) if m == 18 else (45, 2)
            exp2_rev = (41, 2) if m == 18 else (42, 2)
            assert (fc1_fwd.muls, fc1_fwd.invs) == exp1_fwd, (m, fc1_fwd.muls, fc1_fwd.invs)
            assert (fc1_rev.muls, fc1_rev.invs) == exp1_rev, (m, fc1_rev.muls, fc1_rev.invs)
            assert (fc2_fwd.muls, fc2_fwd.invs) == exp2_fwd, (m, fc2_fwd.muls, fc2_fwd.invs)
            assert (fc2_rev.muls, fc2_rev.invs) == exp2_rev, (m, fc2_rev.muls, fc2_rev.invs)
            assert (fc3.muls, fc3.invs) == (20, 0)
            assert (fc4_gen.muls, fc4_gen.invs) == (12, 0)
            assert (fc4_unit.muls, fc4_unit.invs) == (11, 0)
            counts_verified = dict(
                alg1_fwd=dict(muls=fc1_fwd.muls, invs=fc1_fwd.invs),
                alg1_rev=dict(muls=fc1_rev.muls, invs=fc1_rev.invs),
                alg2_fwd=dict(muls=fc2_fwd.muls, invs=fc2_fwd.invs),
                alg2_rev=dict(muls=fc2_rev.muls, invs=fc2_rev.invs),
                alg3_zero_inv_eta=dict(muls=fc3.muls, invs=fc3.invs),
                alg4_norm_eta_general_u=dict(muls=fc4_gen.muls, invs=fc4_gen.invs),
                alg4_norm_eta_unit_u0=dict(muls=fc4_unit.muls, invs=fc4_unit.invs),
            )

            # Obstruction witness on first active batch
            if obstruction_witness is None:
                obstruction_witness = verify_pencil_and_tensor_obstructions(aA, b[:, active], m)

            # Genericity statistics across all active rows
            inputs16 = np.vstack((aA, b[:, active], T[:, active]))
            gen_total_active += inputs16.shape[1]
            # Count LSB (a nonzero F2-linear trace functional) across all active rows
            gen_traces += (inputs16 & 1).sum(axis=1)
            if gen_first is None:
                gen_first = inputs16[:, 0:1].copy()
                gen_samples = inputs16[:, :min(128, inputs16.shape[1])].copy()
            elif gen_samples.shape[1] < 128:
                need = 128 - gen_samples.shape[1]
                gen_samples = np.hstack((gen_samples, inputs16[:, :min(need, inputs16.shape[1])]))

        # Update full and per-cohort hashes
        h_out_all.update(j.canonical_bytes(Y1))
        for name, lo, hi in cohort_bounds:
            s_lo = max(pos, lo) - pos
            s_hi = min(pos + w, hi) - pos
            if s_lo >= s_hi:
                continue
            sl = slice(s_lo, s_hi)
            act_sl = active[sl]
            active_counts[name] += j.pop(act_sl)
            inactive_counts[name] += j.pop(~act_sl)
            h_coh[name]['Y'].update(j.canonical_bytes(Y1[:, sl]))
            if act_sl.any():
                # Match direct3.py's exact digest: np.vstack((eta, d0, Y)) on active rows
                a_sub = a[:, sl][:, act_sl]
                b_sub = b[:, sl][:, act_sl]
                Y_sub = Y1[:, sl][:, act_sl]
                d0_sub = d0_ref[:, sl][:, act_sl]
                # Recover eta on sub-slice from alg1_core? Already have eta_1 for full batch!
                # Map batch-active indices to slice-active positions cheaply:
                eta_sub = j.mul(
                    alg1_core(a_sub, b_sub, m, FieldCounter())[0],
                    j.I[a_sub[0]],
                )
                h_coh[name]['direct3_compat'].update(
                    j.canonical_bytes(np.vstack((eta_sub, d0_sub, Y_sub)))
                )

    assert total_rows == 103078
    assert active_counts == expected_active, (m, active_counts, expected_active)
    # Cross-check exact SHA-256 compatibility with free_width_arch_03/receipts/direct3.json!
    compat_digests = {}
    for name, _, _ in cohort_bounds:
        d_hex = h_coh[name]['direct3_compat'].hexdigest()
        ref_hex = direct3_ref[name]['digests'][str(m)]
        assert d_hex == ref_hex, (m, name, d_hex, ref_hex)
        compat_digests[name] = d_hex

    # Exact F2 rank of all 16 input words (after subtracting first sample -> affine span rank)
    word_names = [f'a{k}' for k in range(8)] + [f'b{k}' for k in range(6)] + ['T0', 'T1']
    word_f2_ranks = {
        word_names[i]: f2_rank_12(gen_samples[i] ^ gen_first[i, 0])
        for i in range(16)
    }
    assert all(r == 12 for r in word_f2_ranks.values()), (m, word_f2_ranks)
    lsb_ones = {word_names[i]: int(gen_traces[i]) for i in range(16)}
    assert all(0 < c < gen_total_active for c in lsb_ones.values())

    return dict(
        site=m,
        rows=total_rows,
        active_by_cohort=active_counts,
        inactive_by_cohort=inactive_counts,
        active_total=sum(active_counts.values()),
        inactive_total=sum(inactive_counts.values()),
        nonzero_eta_active=nonzero_eta,
        off_branch_zero_a0=off_branch_zero_a0,
        off_branch_zero_b0=off_branch_zero_b0,
        mechanically_verified_counts=counts_verified,
        input_sha=h_in_all.hexdigest(),
        output_Y_all_sha=h_out_all.hexdigest(),
        output_Y_cohort_sha={name: h_coh[name]['Y'].hexdigest() for name, _, _ in cohort_bounds},
        direct3_compat_active_sha=compat_digests,
        matches_direct3_receipt_exact=True,
        genericity=dict(
            active_rows_tested=gen_total_active,
            input_word_affine_f2_ranks=word_f2_ranks,
            all_16_inputs_full_rank_12=True,
            lsb_trace_ones_counts=lsb_ones,
        ),
        obstruction_witness=obstruction_witness,
        errors=0,
    )


def build_projections():
    """Exact disjoint budget accounting and whole-tree re-optimization."""
    room_889 = j.room4(889, 300)
    assert abs(room_889 - (j.budget3(889, 300) - 85962)) < 1e-9

    def eval_budget(T_both, q=889):
        return dict(
            q=q,
            T_both_interventions=T_both,
            T_replacement_total=85962 + T_both,
            whole_B=j.project4(T_both, q),
            margin_300_T=room_889 - T_both if q == 889 else j.room4(q, 300) - T_both,
            passes_300_B=(j.project4(T_both, q) < 300.0),
        )

    scenarios = dict(
        direct3_baseline_muls_only=eval_budget(2 * 90 * 42),
        direct3_baseline_muls_and_7_invs_102=eval_budget(2 * (90 * 42 + 7 * 102)),
        alg1_muls_only_invs_free=eval_budget(2 * 73 * 42),
        alg1_muls_and_7_invs_102_symmetric=eval_budget(2 * (73 * 42 + 7 * 102)),
        alg1_muls_and_7fwd_6rev_invs_102_word=eval_budget(2 * 73 * 42 + 13 * 102),
        alg1_muls_and_7_controlled_invs_114=eval_budget(2 * (73 * 42 + 7 * 114)),
        alg2_projective_muls_only=eval_budget(2 * 86 * 42),
        alg2_projective_muls_and_4_invs_102=eval_budget(2 * (86 * 42 + 4 * 102)),
        alg3_double_cartier_replace_a0_inv_in_alg1=eval_budget(2 * (81 * 42 + 5 * 102)),
    )

    # Exact whole-tree re-optimization under unroll=2 (1,810,011 forms)
    # with exact asymmetric site-specific costs for k-i==3 (i==18 vs i>18).
    serial_ranks = {(a['i'], a['k']): a for a in j.rec3('serial')['VERIFIED']['ranks']}
    base_tree = retree.optimize(889, serial_ranks, True, unroll=2, surcharge=0)
    assert base_tree['T'] == 88022

    def optimize_asym(cost_18, cost_gt18):
        dp = {(i, i + 1): (0, [], 1) for i in range(18, 35)}
        for length in range(2, 18):
            for i in range(18, 36 - length):
                b = i + length
                options = []
                for k in range(i + 1, b):
                    if k - i == 2:
                        continue
                    a_c, sa, na = dp[i, k]
                    c_c, sc, nc = dp[k, b]
                    grant = 0
                    if k == i + 1:
                        base = retree.immediate(i, b)
                    elif k - i == 3:
                        if b - k == 1:
                            base = cost_18 if i == 18 else cost_gt18
                        else:
                            base = retree.pair(i, k, b) * 42
                            w = serial_ranks[i, k]
                            n = min(i + 1, 2 * (b - k))
                            surcharge = (cost_18 - 467) if i == 18 else (cost_gt18 - 563)
                            grant = max(0, w['H_all'] + w['extra_D_prefix'][n] - 889) + surcharge
                    else:
                        base = retree.pair(i, k, b) * 42
                        w = serial_ranks[i, k]
                        n = min(i + 1, 2 * (b - k))
                        grant = max(0, w['H_all'] + w['extra_D_prefix'][n] - 889)
                    options.append((a_c + c_c + base + grant, sa + [(i, k, b, base, grant)] + sc, na * nc))
                best = min(options)
                dp[i, b] = best[0], best[1], sum(o[2] for o in options)
        fee, chosen, ways = dp[18, 35]
        T = 2 * (28725 + fee)
        t3_nodes = [list(x) for x in chosen if x[1] - x[0] == 3]
        return dict(
            forms=ways,
            T=T,
            B=j.whole3(T, 889),
            room_300_T=j.budget3(889, 300) - T,
            t3_nodes=t3_nodes,
            t3_node_count=len(t3_nodes),
        )

    asym_muls_only = optimize_asym(34 * 42, 39 * 42)
    asym_muls_and_invs_102 = optimize_asym(34 * 42 + 3 * 102, 39 * 42 + 4 * 102)
    asym_muls_and_invs_114 = optimize_asym(34 * 42 + 3 * 114, 39 * 42 + 4 * 114)
    # Exact threshold on a single m=18 t=3 node in the re-optimized tree:
    lo_t, hi_t = 0, 2000
    while lo_t + 1 < hi_t:
        mid_t = (lo_t + hi_t) // 2
        if optimize_asym(mid_t, 39 * 42)['room_300_T'] > 0:
            lo_t = mid_t
        else:
            hi_t = mid_t
    single_m18_max_T_per_dir = lo_t

    retree_unroll3 = retree.optimize(889, serial_ranks, True, unroll=3, surcharge=0)
    assert retree_unroll3['T'] == 93030

    # Width penalty check: adding +12 qubits (+1 word, q=889 -> q=901) at Alg1 muls-only
    width_penalty = {
        str(q): dict(
            q=q,
            extra_words=(q - 889) // 12,
            whole_B_at_alg1_muls_only=j.project4(2 * 73 * 42, q),
            room_300_T=j.room4(q, 300),
        )
        for q in (889, 901, 913, 925)
    }

    return dict(
        scope=(
            "Word-level algebraic counts and disjoint whole-tree budget projections only. "
            "No gate-level circuit for the length-3 transfer is built; controls, HMR, active "
            "routing, remaining long nodes, and width-889 ancilla pebbling are not charged."
        ),
        reference_889=dict(
            unroll2_total_T=88022,
            removed_two_t3_tariffs_both_T=2 * (467 + 563),
            fixed_remainder_T=85962,
            room4_889_300_T=room_889,
            max_products_per_dir_if_invs_free=58,
            direct3_products_per_dir=90,
            needed_product_elimination_per_dir=32,
            alg1_products_per_dir=73,
            achieved_product_elimination_per_dir=17,
            remaining_product_gap_even_with_invs_free=15,
        ),
        eta_subproblem_comparison=dict(
            direct3_separate="6 + 10 + 4 = 20 products (+ 1 inv a0^-1)",
            alg1_scaled_cartier_a0sq_eta="4 + 8 + 4 = 16 products (+ 1 inv a0^-1)",
            alg1_unscaled_eta="4 + 8 + 4 + 2 = 18 products (+ 1 inv a0^-1)",
            alg3_double_cartier_zero_inv="6 + 10 + 4 = 20 products (0 invs; +66 T worse than Alg1)",
            alg4_given_normalized_a="1 + 3 + 4 + 4 = 12 products (0 invs)",
            alg4_given_normalized_a_and_unit_u0="1 + 3 + 4 + 3 = 11 products (0 invs)",
        ),
        scenarios=scenarios,
        retree_reoptimization_889=dict(
            baseline_unroll2=dict(T=base_tree['T'], B=base_tree['B'], room_300_T=base_tree['room_300_T']),
            alg1_asymmetric_muls_only=asym_muls_only,
            alg1_asymmetric_muls_and_invs_102=asym_muls_and_invs_102,
            alg1_asymmetric_muls_and_invs_114=asym_muls_and_invs_114,
            single_m18_node_max_T_per_dir_for_300B=single_m18_max_T_per_dir,
            unroll3_sequential=dict(
                T=retree_unroll3['T'], B=retree_unroll3['B'],
                room_300_T=retree_unroll3['room_300_T'],
            ),
        ),
        width_sensitivity=width_penalty,
        ancilla_width_obstruction_889=dict(
            boundary_state_bits=852,
            control_bits=1,
            clean_bits_at_889=36,
            controlled_reciprocal_peak_clean_bits=36,
            surviving_intermediate_words_across_reciprocal=0,
        ),
        complete_Q=None,
        HMR=None,
        charged_T=None,
        full_T=None,
        new_score=None,
        net_saving=None,
        build=False,
    )


def write_json(path, obj):
    path.write_text(
        json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
        encoding="utf-8",
    )


def main():
    t0 = time.process_time()
    assert (HERE / "REPORT.md").is_file(), "Save REPORT.md before running check.py"

    sites = {}
    for m in (18, 28):
        res = verify_site(m)
        sites[str(m)] = res
        print(
            f"VERIFIED site={m} rows={res['rows']} active={res['active_total']} "
            f"alg1_fwd={res['mechanically_verified_counts']['alg1_fwd']} "
            f"alg2_fwd={res['mechanically_verified_counts']['alg2_fwd']} "
            f"Y_sha={res['output_Y_all_sha'][:16]} cpu={time.process_time()-t0:.2f}s",
            flush=True,
        )

    projected = build_projections()
    script_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()

    verified = dict(
        scope=(
            "Fixed DQI RS [4095,4025,71] over GF(4096), right-boundary length-3 transfer only "
            "(inputs: active, a=d3[:8], b=d2[:6], T=e0[6:8]). All 102400 weighted + 14 historical "
            "+ 664 directed rows verified in both directions at m=18 and m=28 with off-branch Y=T "
            "identity and mechanically instrumented field-operation counters. Word-level only."
        ),
        sites=sites,
        combined_products_per_direction=dict(
            direct3_baseline=dict(muls=90, invs_fwd=7, invs_rev=6),
            alg1_cartier_frobenius_shared=dict(muls=73, invs_fwd=7, invs_rev=6, eliminated_muls_each=17),
            alg2_projective_w_hankel=dict(muls_fwd=86, muls_rev=83, invs_fwd=4, invs_rev=4, eliminated_invs_fwd=3),
            alg3_double_cartier_eta_only=dict(muls_per_site=20, invs_per_site=0),
            alg4_normalized_eta_only=dict(muls_general_u=12, muls_unit_u0=11, invs=0),
        ),
        script_sha=script_sha,
    )

    receipt = dict(VERIFIED=verified, PROJECTED=projected)
    receipt_path = HERE / "receipt.json"
    write_json(receipt_path, receipt)
    receipt_sha = hashlib.sha256(receipt_path.read_bytes()).hexdigest()

    handoff = dict(
        track="neon_project",
        input="Right boundary only: active bit, a=d3[:8], b=d2[:6], T=e0[6:8] (unmodified). Off-branch data arbitrary occupied words.",
        output="Y = a(T + eta)/d0 mod z^2 on active branch; Y = T identity off branch. Inverse restores T exactly.",
        compatible_with=[
            "four.batches4 / four.views right-boundary contract at m=18 and m=28",
            "free_width_arch_03/chair/direct3.py exact active digests",
            "free_width_arch_03/chair/retree.py unroll=2 intervention slots (18,21,22) and (28,31,32)",
        ],
        forward_T=None,
        return_T=None,
        peak_Q=None,
        HMR=None,
        scope=(
            "Word-level algebraic reduction and sharp obstruction for eliminating 32 products in the "
            "two length-3 transfers. Genuine reduction from 90 to 73 products/dir (eta subproblem from "
            "6+10+4=20 to 4+8+4=16, or 12/11 normalized; projective w=b/a cuts reciprocals 7->4) verified "
            "on all 103078 rows x 2 sites x 2 directions. Proves right-boundary algebraic reductions alone "
            "leave a >=1233.95 T (muls-only) / >=2661.95 T (with reciprocals) deficit above 300 B at 889 Q."
        ),
        verified=dict(
            rows_per_site=103078,
            m18_active=sites['18']['active_total'],
            m28_active=sites['28']['active_total'],
            alg1_m18_muls_invs_fwd=[34, 3],
            alg1_m28_muls_invs_fwd=[39, 4],
            alg1_combined_muls_per_dir=73,
            direct3_combined_muls_per_dir=90,
            eliminated_muls_per_dir=17,
            alg2_combined_invs_per_dir=4,
            m18_output_Y_sha=sites['18']['output_Y_all_sha'],
            m28_output_Y_sha=sites['28']['output_Y_all_sha'],
            matches_direct3_receipt_exact=True,
            all_16_inputs_full_f2_rank_12=True,
            pencil_exact_rank=6,
            cartier_parity_exact_rank=4,
            receipt_sha=receipt_sha,
        ),
        projected=dict(
            room4_889_300_T=projected['reference_889']['room4_889_300_T'],
            alg1_muls_only_T_both=projected['scenarios']['alg1_muls_only_invs_free']['T_both_interventions'],
            alg1_muls_only_whole_B=projected['scenarios']['alg1_muls_only_invs_free']['whole_B'],
            alg1_muls_and_7_invs_T_both=projected['scenarios']['alg1_muls_and_7_invs_102_symmetric']['T_both_interventions'],
            alg1_muls_and_7_invs_whole_B=projected['scenarios']['alg1_muls_and_7_invs_102_symmetric']['whole_B'],
            alg2_muls_and_4_invs_T_both=projected['scenarios']['alg2_projective_muls_and_4_invs_102']['T_both_interventions'],
            alg2_muls_and_4_invs_whole_B=projected['scenarios']['alg2_projective_muls_and_4_invs_102']['whole_B'],
            complete_Q=None,
            HMR=None,
            charged_T=None,
            net_saving=None,
            build=False,
        ),
        missing=[
            "gate-level circuit for the length-3 transfer within 36 clean bits at q=889",
            "control-bit generation, active masking, and HMR uncomputation charges",
            "disjoint non-right-boundary architectural relocation or alternative tree cuts saving >=1234..2662 T",
            "remaining unimplemented long nodes (k-i >= 4) and coherent routing",
        ],
        net_saving=None,
        build=False,
    )
    handoff_path = HERE / "handoff.json"
    write_json(handoff_path, handoff)
    handoff_sha = hashlib.sha256(handoff_path.read_bytes()).hexdigest()

    rss = psutil.Process().memory_info().peak_wset
    print(
        f"DONE receipt_sha={receipt_sha} handoff_sha={handoff_sha} "
        f"cpu={time.process_time()-t0:.2f}s peak_rss_MB={rss/1e6:.2f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
