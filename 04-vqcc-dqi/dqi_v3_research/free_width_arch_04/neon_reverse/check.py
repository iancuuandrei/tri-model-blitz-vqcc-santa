# SPDX-License-Identifier: Apache-2.0
r"""Fraction-free, minimal Pade, shifted-minor, and monic-coupled reverse
reconstruction for the length-three DQI RS transfer (m=18 and m=28).

Run solely via: python -I -B ..\guard.py check.py
Word-level algebraic verification and instrumented disjoint product/reciprocal
accounting on all 103,078 fixture rows in both directions. No gate build.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import four as j

import collections
import hashlib
import json
import time
from functools import lru_cache
from retree import immediate, pair

HERE = Path(__file__).resolve().parent
np = j.np

COHORT_RANGES = (
    ("weighted", 0, 102400),
    ("historical", 102400, 102414),
    ("directed", 102414, 103078),
)

T_PER_PROD = 42
T_PER_INV_UNCTRL = 102
T_PER_INV_CTRL = 114


@lru_cache(None)
def pow_vec(p0, length):
    """[1, p0, p0^2, ..., p0^(length-1)] over GF(4096)."""
    out = [1]
    val = 1
    for _ in range(1, length):
        val = int(j.mul(val, p0))
        out.append(val)
    return tuple(out)


@lru_cache(None)
def inv_vdm_T(n):
    """Return W = (V^{-1})^T over GF(4096) for points 0..n-1, so
    sum_p W[p, m] * p^q == delta_{m, q} for all 0 <= m, q < n."""
    # Build V^T where (V^T)[q, p] = p^q, and invert via Gauss-Jordan over GF(4096).
    A = [[pow_vec(p, n)[q] for p in range(n)] for q in range(n)]
    B = [[1 if r == c else 0 for c in range(n)] for r in range(n)]
    for col in range(n):
        piv = next(r for r in range(col, n) if A[r][col] != 0)
        if piv != col:
            A[col], A[piv] = A[piv], A[col]
            B[col], B[piv] = B[piv], B[col]
        inv_p = int(j.I[A[col][col]])
        A[col] = [int(j.mul(x, inv_p)) for x in A[col]]
        B[col] = [int(j.mul(x, inv_p)) for x in B[col]]
        for r in range(n):
            if r != col and A[r][col] != 0:
                f = A[r][col]
                A[r] = [A[r][c] ^ int(j.mul(f, A[col][c])) for c in range(n)]
                B[r] = [B[r][c] ^ int(j.mul(f, B[col][c])) for c in range(n)]
    # B = A_orig^{-1}, where A_orig[q, p] = p^q.
    # Thus (A_orig @ B)[q, m] = sum_p p^q * B[p, m] == delta_{q, m}, so W = B directly.
    W = tuple(tuple(row) for row in B)
    for q in range(n):
        for m in range(n):
            acc = 0
            for p in range(n):
                acc ^= int(j.mul(W[p][m], pow_vec(p, n)[q]))
            assert acc == (1 if q == m else 0)
    return W


class CounterGF:
    """Instrumented GF(4096) arithmetic counter. Every data multiplication and
    data inversion is logged under a disjoint tag. Fixed-constant scalar maps,
    Frobenius squaring, and XOR are F2-linear and billed 0 data products."""

    def __init__(self, active):
        self.active = active
        self.muls = collections.Counter()
        self.invs = collections.Counter()

    def mul(self, x, y, tag):
        self.muls[tag] += 1
        return j.mul(x, y)

    def inv(self, x, tag):
        assert x[self.active].all(), f"Zero denominator on active lane in {tag}"
        self.invs[tag] += 1
        return j.I[x]

    @staticmethod
    def sq(x):
        return j.sq(x)

    @staticmethod
    def cmul(c, x):
        assert isinstance(c, int)
        if c == 0:
            return np.zeros_like(x)
        if c == 1:
            return x
        return j.mul(c, x)

    def lincomb(self, coeffs, arr):
        acc = np.zeros_like(arr[0])
        for c, row in zip(coeffs, arr):
            if c == 1:
                acc ^= row
            elif c != 0:
                acc ^= j.mul(c, row)
        return acc

    def middle(self, x, y, k, tag):
        """Return prod(x, y)[L-1 : L-1+k] where L = len(y), len(x) = L + k - 1,
        in exactly L + k - 1 data multiplications via Vandermonde transposition."""
        ell = len(y)
        n = ell + k - 1
        assert len(x) == n
        W = inv_vdm_T(n)
        out = [np.zeros_like(x[0]) for _ in range(k)]
        for p0 in range(n):
            lx = self.lincomb(W[p0], x)
            ry = self.lincomb(pow_vec(p0, ell)[::-1], y)
            v = self.mul(lx, ry, tag)
            pows = pow_vec(p0, k)
            for t in range(k):
                c = pows[t]
                if c == 1:
                    out[t] ^= v
                elif c != 0:
                    out[t] ^= j.mul(c, v)
        return np.stack(out)

    def trunc_mul(self, x, y, n, tag):
        """Return prod(x[:n], y[:n])[:n] in exactly 2*n - 1 data multiplications
        via Vandermonde evaluation/interpolation."""
        assert len(x) >= n and len(y) >= n
        pts = 2 * n - 1
        W = inv_vdm_T(pts)
        out = [np.zeros_like(x[0]) for _ in range(n)]
        for p0 in range(pts):
            pows = pow_vec(p0, n)
            lx = self.lincomb(pows, x[:n])
            ry = self.lincomb(pows, y[:n])
            v = self.mul(lx, ry, tag)
            row = W[p0]
            for k in range(n):
                c = row[k]
                if c == 1:
                    out[k] ^= v
                elif c != 0:
                    out[k] ^= j.mul(c, v)
        return np.stack(out)

    def snapshot(self):
        return dict(
            products=sum(self.muls.values()),
            reciprocals=sum(self.invs.values()),
            parts=dict(self.muls),
            inv_parts=dict(self.invs),
        )


def apply_mask(active, val, passthrough):
    return np.where(active[None, :], val, passthrough)


# ---------------- Algorithm 0: Baseline direct3.py (instrumented) ----------------

def alg_baseline_direct3(a, b, inp, active, m, back):
    c = CounterGF(active)
    n0 = m == 18
    # f3 = a / b mod z^2
    inv_b0 = c.inv(b[0], "inv_b0")
    f30 = c.mul(a[0], inv_b0, "ratios")
    f31 = c.mul(a[1] ^ c.mul(f30, b[1], "ratios"), inv_b0, "ratios")
    # d1 = (a + b*f3)/z^2 mod z^4 (8 explicit products as in direct3.py)
    d1 = np.stack([
        a[k + 2] ^ c.mul(f30, b[k + 2], "d1") ^ c.mul(f31, b[k + 1], "d1")
        for k in range(4)
    ])
    # f2 = b / d1 mod z^2
    inv_d10 = c.inv(d1[0], "inv_d10")
    f20 = c.mul(b[0], inv_d10, "ratios")
    f21 = c.mul(b[1] ^ c.mul(f20, d1[1], "ratios"), inv_d10, "ratios")
    # d0 = (b + d1*f2)/z^2 mod z^2
    if n0:
        d00 = np.ones_like(a[0])
        d01 = b[3] ^ c.mul(f20, d1[3], "d0") ^ c.mul(f21, d1[2], "d0")
    else:
        d00 = b[2] ^ c.mul(f20, d1[2], "d0") ^ c.mul(f21, d1[1], "d0")
        d01 = b[3] ^ c.mul(f20, d1[3], "d0") ^ c.mul(f21, d1[2], "d0")
    d0 = np.stack((d00, d01))
    # u = f3*f2 + z^2 (Karatsuba 3 products)
    p = c.mul(f30, f20, "numerator")
    q = c.mul(f31, f21, "numerator")
    u = np.stack((p, p ^ q ^ c.mul(f30 ^ f31, f20 ^ f21, "numerator"), q ^ 1))
    # r = 1/a through z^7 (exact direct3.py schedule: 6 + 10 = 16 products)
    r0 = c.inv(a[0], "inv_a0")
    r0_sq = c.sq(r0)
    r1 = c.mul(a[1], r0_sq, "initial_reciprocal_coefficients")
    r2 = c.mul(a[2], r0_sq, "initial_reciprocal_coefficients") ^ c.mul(
        c.mul(a[1], r0, "initial_reciprocal_coefficients"),
        r1,
        "initial_reciprocal_coefficients",
    )
    r3 = c.mul(a[3], r0_sq, "initial_reciprocal_coefficients") ^ c.mul(
        a[1], c.sq(r1), "initial_reciprocal_coefficients"
    )
    h = np.stack((r0_sq, c.sq(r1), c.sq(r2), c.sq(r3)))
    z0 = np.zeros_like(a[0])
    even_v = c.middle(np.stack((z0, a[0], a[2], a[4], a[6])), h, 2, "two_parities")
    odd_v = c.middle(np.stack((z0, a[1], a[3], a[5], a[7])), h, 2, "two_parities")
    v = np.stack((even_v[0], odd_v[0], even_v[1], odd_v[1]))
    eta = c.middle(v, u, 2, "final_projection")
    # Transfer
    if not back:
        x0, x1 = inp[0] ^ eta[0], inp[1] ^ eta[1]
        num0 = c.mul(a[0], x0, "multiply")
        num1 = c.mul(a[0], x1, "multiply") ^ c.mul(a[1], x0, "multiply")
        if n0:
            y0 = num0
            y1 = num1 ^ c.mul(y0, d01, "divide")
        else:
            inv_d00 = c.inv(d00, "inv_d00")
            y0 = c.mul(num0, inv_d00, "divide")
            y1 = c.mul(num1 ^ c.mul(y0, d01, "divide"), inv_d00, "divide")
        out = np.stack((y0, y1))
    else:
        if n0:
            num0 = inp[0]
            num1 = inp[1] ^ c.mul(d01, inp[0], "multiply")
            # Keep direct3 symmetric tariff comparison note; actual backward
            # divides by a using r0 already computed (3 prods) and multiplies by d0 (1 or 3).
            t0 = c.mul(num0, r0, "divide") ^ eta[0]
            t1 = c.mul(num1 ^ c.mul(t0 ^ eta[0], a[1], "divide"), r0, "divide") ^ eta[1]
        else:
            num0 = c.mul(d00, inp[0], "multiply")
            num1 = c.mul(d00, inp[1], "multiply") ^ c.mul(d01, inp[0], "multiply")
            q0_out = c.mul(num0, r0, "divide")
            q1_out = c.mul(num1 ^ c.mul(q0_out, a[1], "divide"), r0, "divide")
            t0, t1 = q0_out ^ eta[0], q1_out ^ eta[1]
        out = np.stack((t0, t1))
    return apply_mask(active, out, inp), c.snapshot(), dict(eta=eta, d0=d0, u=u, d1=d1, f2=np.stack((f20, f21)), f3=np.stack((f30, f31)))


# ---------------- Algorithm 1: Monic-a Coupled Direct (Best product count) ----------------

def compute_r_hat(c, a):
    """Compute r0 = 1/a0, a_hat[1..7] = r0*a[1..7], and r_hat[1..7] = (a0/a)[1..7]
    in exactly 15 products and 1 reciprocal."""
    r0 = c.inv(a[0], "inv_a0")
    ah = [np.ones_like(a[0])] + [c.mul(r0, a[k], "scale_a") for k in range(1, 8)]
    r1 = ah[1]
    r2 = ah[2] ^ c.sq(r1)
    s1, s2 = c.sq(r1), c.sq(r2)
    r3 = ah[3] ^ c.mul(ah[1], s1, "r_hat_series")
    s3 = c.sq(r3)
    r4 = ah[4] ^ s2 ^ c.mul(ah[2], s1, "r_hat_series")
    r6 = ah[6] ^ s3 ^ c.mul(ah[4], s1, "r_hat_series") ^ c.mul(ah[2], s2, "r_hat_series")
    odd_mid = c.middle(np.stack((ah[1], ah[3], ah[5])), np.stack((s1, s2)), 2, "r_hat_series")
    r5 = ah[5] ^ odd_mid[0]
    r7 = ah[7] ^ odd_mid[1] ^ c.mul(ah[1], s3, "r_hat_series")
    r_hat = np.stack((np.ones_like(a[0]), r1, r2, r3, r4, r5, r6, r7))
    return r0, np.stack(ah), r_hat


def alg_monic_direct(a, b, inp, active, m, back):
    """36 products at m=18 (both dirs, 3 invs), 40 products at m=28 (4 fwd / 3 bwd invs)."""
    c = CounterGF(active)
    n0 = m == 18
    r0, ah, r_hat = compute_r_hat(c, a)
    # f3_hat = r0 * f3 = a_hat / b mod z^2 -> f3_hat[0] = q0 = 1/b0 is FREE!
    q0 = c.inv(b[0], "inv_b0")
    f3h0 = q0
    f3h1 = c.mul(ah[1] ^ c.mul(q0, b[1], "f3_hat"), q0, "f3_hat")
    # d1_hat = r0 * d1 = a_hat[2:6] + middle(b[1:6], f3_hat) -> 5 products!
    d1h = ah[2:6] ^ c.middle(b[1:6], np.stack((f3h0, f3h1)), 4, "d1_hat")
    # f2_hat = a0 * f2 = b / d1_hat mod z^2 -> 3 products + 1 inv
    q1h = c.inv(d1h[0], "inv_d1h0")
    f2h0 = c.mul(b[0], q1h, "f2_hat")
    f2h1 = c.mul(b[1] ^ c.mul(f2h0, d1h[1], "f2_hat"), q1h, "f2_hat")
    # d0 = (b + f2_hat * d1_hat) / z^2 mod z^2 -> 2 (m18) or 3 (m28) products!
    if n0:
        d00 = np.ones_like(a[0])
        d01 = b[3] ^ c.mul(f2h0, d1h[3], "d0") ^ c.mul(f2h1, d1h[2], "d0")
    else:
        d0_mid = c.middle(d1h[1:4], np.stack((f2h0, f2h1)), 2, "d0")
        d00 = b[2] ^ d0_mid[0]
        d01 = b[3] ^ d0_mid[1]
    d0 = np.stack((d00, d01))
    # u = f3_hat * f2_hat + z^2 -> p0 = f3h0 * f2h0 = q0 * (b0 * q1h) = q1h is FREE!
    p0 = q1h
    p2 = c.mul(f3h1, f2h1, "u")
    p1 = c.mul(f3h0 ^ f3h1, f2h0 ^ f2h1, "u")
    u = np.stack((p0, p0 ^ p1 ^ p2, p2 ^ 1))
    # eta_hat = a0 * eta = middle(r_hat[4:8], u) -> 4 products
    eta_hat = c.middle(r_hat[4:8], u, 2, "eta_hat")
    # Transfer T <-> Y
    if n0:
        slope = ah[1] ^ d01
        if not back:
            y0 = c.mul(a[0], inp[0], "transfer") ^ eta_hat[0]
            y1 = c.mul(a[0], inp[1], "transfer") ^ eta_hat[1] ^ c.mul(slope, y0, "transfer")
            out = np.stack((y0, y1))
        else:
            w0 = inp[0] ^ eta_hat[0]
            w1 = inp[1] ^ eta_hat[1] ^ c.mul(slope, inp[0], "transfer")
            out = np.stack((c.mul(r0, w0, "transfer"), c.mul(r0, w1, "transfer")))
    else:
        if not back:
            delta0 = c.inv(d00, "inv_d00")
            z0 = c.mul(a[0], inp[0], "transfer") ^ eta_hat[0]
            y0 = c.mul(delta0, z0, "transfer")
            z1 = c.mul(a[0], inp[1], "transfer") ^ eta_hat[1]
            y1 = c.mul(delta0, z1 ^ c.mul(d01, y0, "transfer"), "transfer") ^ c.mul(ah[1], y0, "transfer")
            out = np.stack((y0, y1))
        else:
            z0 = c.mul(d00, inp[0], "transfer")
            z1 = c.mul(d00, inp[1] ^ c.mul(ah[1], inp[0], "transfer"), "transfer") ^ c.mul(d01, inp[0], "transfer")
            t0 = c.mul(r0, z0 ^ eta_hat[0], "transfer")
            t1 = c.mul(r0, z1 ^ eta_hat[1], "transfer")
            out = np.stack((t0, t1))
    return apply_mask(active, out, inp), c.snapshot(), dict(
        eta_hat=eta_hat, r0=r0, d0=d0, u=u, q1h=q1h, d1h=d1h
    )


# ---------------- Algorithm 2: Pure Minimal [1/2] Pade / Shifted Hankel Minors ----------------

def alg_pure_pade(a, b, inp, active, m, back):
    """Completely eliminates f3, d1, f2, and d0! Only 2 reciprocals per site per direction.
    40 prods at m=18 (both dirs), 44 fwd / 42 bwd prods at m=28."""
    c = CounterGF(active)
    n0 = m == 18
    r0, ah, r_hat = compute_r_hat(c, a)
    # g_hat = b * r_hat mod z^6 -> g_hat[0] = b[0], g_hat[1..5] in 9 products
    g_tail = b[1:6] ^ c.trunc_mul(b[0:5], r_hat[1:6], 5, "g_hat")
    g_hat = np.vstack((b[0:1], g_tail))
    # Shifted 2x2 Hankel minors tu = lambda * u in 3 products (Karatsuba)
    p0 = c.mul(g_hat[0], g_hat[2], "hankel_u")
    p2 = c.mul(g_hat[1], g_hat[3], "hankel_u")
    p1 = c.mul(g_hat[0] ^ g_hat[1], g_hat[2] ^ g_hat[3], "hankel_u")
    tu = np.stack((c.sq(g_hat[1]) ^ p0, p0 ^ p1 ^ p2, c.sq(g_hat[2]) ^ p2))
    # Shifted 3x3 Hankel minors tw_hat = lambda * (d0 / a_hat) mod z^2 in 4 products
    tw_hat = c.middle(g_hat[2:6], tu, 2, "hankel_w")
    # teta_hat = lambda * a0 * eta in 4 products
    teta_hat = c.middle(r_hat[4:8], tu, 2, "teta_hat")
    if n0:
        # At m=18, d0[0]=1 => tw_hat[0] == lambda! Only 2nd reciprocal!
        mu = c.inv(tw_hat[0], "inv_lambda_m18")
        if not back:
            y0 = c.mul(a[0], inp[0], "transfer") ^ c.mul(mu, teta_hat[0], "transfer")
            y1 = c.mul(a[0], inp[1], "transfer") ^ c.mul(
                mu, teta_hat[1] ^ c.mul(tw_hat[1], y0, "transfer"), "transfer"
            )
            out = np.stack((y0, y1))
        else:
            t0 = c.mul(r0, inp[0] ^ c.mul(mu, teta_hat[0], "transfer"), "transfer")
            t1 = c.mul(
                r0,
                inp[1] ^ c.mul(mu, teta_hat[1] ^ c.mul(tw_hat[1], inp[0], "transfer"), "transfer"),
                "transfer",
            )
            out = np.stack((t0, t1))
    else:
        sb = c.sq(b[0])
        if not back:
            su = c.sq(tu[0])
            D0 = c.mul(sb, tw_hat[0], "transfer")
            delta = c.inv(D0, "inv_D0_m28")
            mu = c.mul(sb, delta, "transfer")
            gamma = c.mul(a[0], c.mul(su, delta, "transfer"), "transfer")
            y0 = c.mul(gamma, inp[0], "transfer") ^ c.mul(mu, teta_hat[0], "transfer")
            y1 = c.mul(gamma, inp[1], "transfer") ^ c.mul(
                mu, teta_hat[1] ^ c.mul(tw_hat[1], y0, "transfer"), "transfer"
            )
            out = np.stack((y0, y1))
        else:
            tau = c.inv(tu[0], "inv_tu0_m28")
            alpha = c.mul(c.mul(r0, sb, "transfer"), c.sq(tau), "transfer")
            W = c.trunc_mul(tw_hat, inp, 2, "transfer")
            t0 = c.mul(alpha, W[0] ^ teta_hat[0], "transfer")
            t1 = c.mul(alpha, W[1] ^ teta_hat[1], "transfer")
            out = np.stack((t0, t1))
    return apply_mask(active, out, inp), c.snapshot(), dict(
        tu=tu, tw_hat=tw_hat, teta_hat=teta_hat, g_hat=g_hat
    )


# ---------------- Algorithm 3: Monic-Pade (U0 = 1, skips g_hat[4..5] and f3, d1) ----------------

def compute_r_star(c, a):
    """Compute r0 = 1/a0, a_hat[1..3], r_hat[1..3], and r_star[4..7] = a0^2 * r[4..7]
    in exactly 12 products and 1 reciprocal."""
    r0 = c.inv(a[0], "inv_a0")
    ah1 = c.mul(r0, a[1], "scale_a_head")
    ah2 = c.mul(r0, a[2], "scale_a_head")
    ah3 = c.mul(r0, a[3], "scale_a_head")
    r1 = ah1
    r2 = ah2 ^ c.sq(r1)
    s1, s2 = c.sq(r1), c.sq(r2)
    r3 = ah3 ^ c.mul(ah1, s1, "r_hat_head")
    s3 = c.sq(r3)
    svec = np.stack((s1, s2, s3))
    z0 = np.zeros_like(a[0])
    even_m = c.middle(np.stack((z0, a[0], a[2], a[4])), svec, 2, "r_star_parities")
    odd_m = c.middle(np.stack((z0, a[1], a[3], a[5])), svec, 2, "r_star_parities")
    r_star = np.stack((a[4] ^ even_m[0], a[5] ^ odd_m[0], a[6] ^ even_m[1], a[7] ^ odd_m[1]))
    return r0, ah1, np.stack((r1, r2, r3)), r_star


def alg_monic_pade(a, b, inp, active, m, back):
    """Monic Pade U = 1 + U1*z + U2*z^2. Avoids f3, d1, and g_hat[4..5].
    39 prods + 2 invs at m=18; 45/44 prods + 3/2 invs at m=28."""
    c = CounterGF(active)
    n0 = m == 18
    r0, ah1, r_head, r_star = compute_r_star(c, a)
    # g_hat[0..3] in 5 products
    g_tail = b[1:4] ^ c.trunc_mul(b[0:3], r_head, 3, "g_hat_head")
    g0, g1, g2, g3 = b[0], g_tail[0], g_tail[1], g_tail[2]
    # Shifted 2x2 Hankel minors tu in 3 products
    p0 = c.mul(g0, g2, "hankel_u")
    p2 = c.mul(g1, g3, "hankel_u")
    p1 = c.mul(g0 ^ g1, g2 ^ g3, "hankel_u")
    tu0, tu1, tu2 = c.sq(g1) ^ p0, p0 ^ p1 ^ p2, c.sq(g2) ^ p2
    # Monic normalization U = [1, U1, U2] in 2 products + 1 inv
    tau = c.inv(tu0, "inv_tu0")
    U1 = c.mul(tau, tu1, "monic_U")
    U2 = c.mul(tau, tu2, "monic_U")
    # F2 = [b0, g1 + b0*U1], D0 = d0 / u0
    F21 = g1 ^ c.mul(b[0], U1, "D0")
    if n0:
        D00 = None
        D01 = (
            b[5]
            ^ c.mul(b[4], U1, "D0")
            ^ c.mul(b[3], U2, "D0")
            ^ c.mul(r0, c.mul(a[5], b[0], "D0") ^ c.mul(a[4], F21, "D0"), "D0")
        )
    else:
        mb = c.middle(b[2:5], np.stack((U1, U2)), 2, "D0")
        ma = c.middle(a[3:6], np.stack((b[0], F21)), 2, "D0")
        D00 = b[4] ^ mb[0] ^ c.mul(r0, ma[0], "D0")
        D01 = b[5] ^ mb[1] ^ c.mul(r0, ma[1], "D0")
    # eta_U_star = a0^2 * eta / u0 in ONLY 3 products (since U0 = 1)!
    eta_m = c.middle(r_star[0:3], np.stack((U1, U2)), 2, "eta_U_star")
    eU0, eU1 = r_star[2] ^ eta_m[0], r_star[3] ^ eta_m[1]
    u0 = c.mul(c.sq(b[0]), tau, "transfer")
    if n0:
        d01 = c.mul(u0, D01, "transfer")
        sigma = c.mul(r0, u0, "transfer")
        slope = ah1 ^ d01
        if not back:
            z0 = c.mul(a[0], inp[0], "transfer") ^ c.mul(sigma, eU0, "transfer")
            z1 = c.mul(a[0], inp[1], "transfer") ^ c.mul(sigma, eU1, "transfer")
            out = np.stack((z0, z1 ^ c.mul(slope, z0, "transfer")))
        else:
            w0 = inp[0] ^ c.mul(sigma, eU0, "transfer")
            w1 = inp[1] ^ c.mul(slope, inp[0], "transfer") ^ c.mul(sigma, eU1, "transfer")
            out = np.stack((c.mul(r0, w0, "transfer"), c.mul(r0, w1, "transfer")))
    else:
        if not back:
            d00 = c.mul(u0, D00, "transfer")
            delta = c.inv(d00, "inv_d00")
            delta_D = c.mul(u0, delta, "transfer")
            alpha = c.mul(a[0], delta, "transfer")
            beta = c.mul(r0, delta_D, "transfer")
            q1 = ah1 ^ c.mul(D01, delta_D, "transfer")
            y0 = c.mul(alpha, inp[0], "transfer") ^ c.mul(beta, eU0, "transfer")
            y1 = c.mul(alpha, inp[1], "transfer") ^ c.mul(beta, eU1, "transfer") ^ c.mul(q1, y0, "transfer")
            out = np.stack((y0, y1))
        else:
            sigma = c.mul(r0, u0, "transfer")
            W = c.trunc_mul(np.stack((D00, D01)), inp, 2, "transfer")
            v0 = W[0] ^ c.mul(r0, eU0, "transfer")
            v1 = W[1] ^ c.mul(ah1, W[0], "transfer") ^ c.mul(r0, eU1, "transfer")
            out = np.stack((c.mul(sigma, v0, "transfer"), c.mul(sigma, v1, "transfer")))
    return apply_mask(active, out, inp), c.snapshot(), dict(
        U=np.stack((np.ones_like(U1), U1, U2)), u0=u0, D00=D00, D01=D01
    )


# ---------------- Algorithm 4: Pure Fraction-Free 4x5 Sylvester / Plucker Minors ----------------

def alg_sylvester_ff(a, b, inp, active, m, back):
    """Pure fraction-free 4x5 Sylvester minors + Plucker identity, zero intermediate
    reciprocals for (m_u, m_f2, m_d0). Only 2 reciprocals total per site/direction."""
    c = CounterGF(active)
    n0 = m == 18
    r0, ah, r_hat = compute_r_hat(c, a)
    # Plucker 2x2 minors Delta_{0,1}, Delta_{0,2}, Delta_{0,3}, Delta_{1,2} (8 products)
    D01 = c.mul(a[0], b[1], "plucker") ^ c.mul(a[1], b[0], "plucker")
    D02 = c.mul(a[0], b[2], "plucker") ^ c.mul(a[2], b[0], "plucker")
    D03 = c.mul(a[0], b[3], "plucker") ^ c.mul(a[3], b[0], "plucker")
    D12 = c.mul(a[1], b[2], "plucker") ^ c.mul(a[2], b[1], "plucker")
    # Scaled d1 head: D10 = b0^2 d1[0], D11 = b0^2 d1[1] (4 products)
    D10 = c.mul(b[0], D02, "sylvester_D1") ^ c.mul(b[1], D01, "sylvester_D1")
    D11 = c.mul(b[0], D03, "sylvester_D1") ^ c.mul(b[2], D01, "sylvester_D1")
    # 5 maximal 4x4 minors (m_u, m_f2) = Lambda * (u, f2), Lambda = (D10/b0)^2 (7 products)
    mu0 = c.mul(a[0], D10, "sylvester_u")
    mu1 = c.mul(a[1], D10, "sylvester_u") ^ c.mul(a[0], D11, "sylvester_u")
    mu2 = c.sq(D02) ^ c.mul(D01, D03 ^ D12, "sylvester_u")
    mf20 = c.mul(b[0], D10, "sylvester_f2")
    mf21 = c.mul(b[1], D10, "sylvester_f2") ^ c.mul(b[0], D11, "sylvester_f2")
    m_u = np.stack((mu0, mu1, mu2))
    m_f2 = np.stack((mf20, mf21))
    # Shifted 5x5 minors m_d0 = Lambda * d0
    if n0:
        # At m=18, m_d00 = Lambda = (D10/b0)^2, only need m_d01 (5 products)
        md00 = None
        md01 = (
            c.mul(b[5], mu0, "sylvester_d0")
            ^ c.mul(b[4], mu1, "sylvester_d0")
            ^ c.mul(b[3], mu2, "sylvester_d0")
            ^ c.mul(a[5], mf20, "sylvester_d0")
            ^ c.mul(a[4], mf21, "sylvester_d0")
        )
    else:
        mb = c.middle(b[2:6], m_u, 2, "sylvester_d0")
        ma = c.middle(a[3:6], m_f2, 2, "sylvester_d0")
        md00 = mb[0] ^ ma[0]
        md01 = mb[1] ^ ma[1]
    # meta_hat = Lambda * a0 * eta (4 products)
    meta_hat = c.middle(r_hat[4:8], m_u, 2, "meta_hat")
    sb = c.sq(b[0])
    sD = c.sq(D10)
    if n0:
        # Lambda = sD / sb, so inv_Lambda = sb / sD -> invert D10 (2nd inv)!
        inv_D10 = c.inv(D10, "inv_D10_m18")
        inv_L = c.mul(sb, c.sq(inv_D10), "transfer")
        d01 = c.mul(inv_L, md01, "transfer")
        slope = ah[1] ^ d01
        if not back:
            y0 = c.mul(a[0], inp[0], "transfer") ^ c.mul(inv_L, meta_hat[0], "transfer")
            y1 = c.mul(a[0], inp[1], "transfer") ^ c.mul(inv_L, meta_hat[1], "transfer") ^ c.mul(slope, y0, "transfer")
            out = np.stack((y0, y1))
        else:
            w0 = inp[0] ^ c.mul(inv_L, meta_hat[0], "transfer")
            w1 = inp[1] ^ c.mul(inv_L, meta_hat[1], "transfer") ^ c.mul(slope, inp[0], "transfer")
            out = np.stack((c.mul(r0, w0, "transfer"), c.mul(r0, w1, "transfer")))
    else:
        if not back:
            # Y = (1 + ah1*z) * (Lambda*a0*T + meta_hat) / m_d0 = ... / (sb * md00)
            denom = c.mul(sb, md00, "transfer")
            delta = c.inv(denom, "inv_denom_m28")
            inv_md00 = c.mul(sb, delta, "transfer")
            alpha = c.mul(a[0], c.mul(sD, delta, "transfer"), "transfer")
            y0 = c.mul(alpha, inp[0], "transfer") ^ c.mul(inv_md00, meta_hat[0], "transfer")
            y1 = (
                c.mul(alpha, inp[1], "transfer")
                ^ c.mul(inv_md00, meta_hat[1] ^ c.mul(md01, y0, "transfer"), "transfer")
                ^ c.mul(ah[1], y0, "transfer")
            )
            out = np.stack((y0, y1))
        else:
            inv_D10 = c.inv(D10, "inv_D10_m28")
            # T = r0 * inv_Lambda * (m_d0 * (1 + ah1*z) * Y + meta_hat)
            coeff = c.mul(c.mul(r0, sb, "transfer"), c.sq(inv_D10), "transfer")
            z0 = c.mul(md00, inp[0], "transfer")
            z1 = c.mul(md00, inp[1] ^ c.mul(ah[1], inp[0], "transfer"), "transfer") ^ c.mul(md01, inp[0], "transfer")
            t0 = c.mul(coeff, z0 ^ meta_hat[0], "transfer")
            t1 = c.mul(coeff, z1 ^ meta_hat[1], "transfer")
            out = np.stack((t0, t1))
    return apply_mask(active, out, inp), c.snapshot(), dict(
        D10=D10, D11=D11, m_u=m_u, m_f2=m_f2, md00=md00, md01=md01
    )


ALGORITHMS = (
    ("baseline_direct3", alg_baseline_direct3),
    ("monic_direct", alg_monic_direct),
    ("pure_pade", alg_pure_pade),
    ("monic_pade", alg_monic_pade),
    ("sylvester_ff", alg_sylvester_ff),
)


# ---------------- Reoptimized Tree DP (consistent whole-budget check) ----------------

def reoptimize_dp(q, ranks, cost18, cost28, forbid_t3_wide=True):
    """Exact interval DP matching retree.py (unroll=2, separate_H_D) with
    site-specific cost for length-3, two-word-tail nodes (k-i==3, b-k==1)."""
    dp = {(i, i + 1): (0, [], 1) for i in range(18, 35)}
    for length in range(2, 18):
        for i in range(18, 36 - length):
            b = i + length
            options = []
            for k in range(i + 1, b):
                if k - i == 2:
                    continue
                if forbid_t3_wide and k - i == 3 and b - k > 1:
                    continue
                a_c, sa, na = dp[i, k]
                c_c, sc, nc = dp[k, b]
                grant = 0
                if k == i + 1:
                    base = immediate(i, b)
                elif k - i == 3 and b - k == 1:
                    base = cost18 if i == 18 else cost28
                else:
                    base = pair(i, k, b) * 42
                    w = ranks[i, k]
                    n = min(i + 1, 2 * (b - k))
                    grant = max(0, w["H_all"] + w["extra_D_prefix"][n] - q)
                options.append((a_c + c_c + base + grant, sa + [(i, k, b, base, grant)] + sc, na * nc))
            best = min(options)
            dp[i, b] = best[0], best[1], sum(o[2] for o in options)
    fee, chosen, ways = dp[18, 35]
    T = 2 * (28725 + fee)
    t3_sites = [(i, k, b, base) for i, k, b, base, _ in chosen if k - i == 3]
    return dict(
        q=q,
        forms=ways,
        t3_sites=t3_sites,
        T=T,
        B=j.whole3(T, q),
        room_300_T=j.budget3(q, 300) - T,
    )


def f2_rank_bits(mat_words):
    """Compute exact F2 rank of (n_words, n_samples) uint16/int32 array after
    subtracting sample 0 (affine -> linear rank)."""
    diff = mat_words[:, 1:] ^ mat_words[:, :1]
    n_words, n_cols = diff.shape
    rows = []
    for w in range(n_words):
        row_vals = diff[w]
        for bit in range(12):
            mask_bits = ((row_vals >> bit) & 1).tolist()
            val = 0
            for idx, b_val in enumerate(mask_bits):
                if b_val:
                    val |= 1 << idx
            rows.append(val)
    pivots = {}
    for r in rows:
        v = r
        while v:
            msb = v.bit_length() - 1
            if msb in pivots:
                v ^= pivots[msb]
            else:
                pivots[msb] = v
                break
    return len(pivots)


def sensitivity_audit(m):
    """Audit F2 affine rank of boundary (a,b) and nontrivial sensitivity of
    the affine transfer parameters (c0, c1, gamma0, gamma1) to every word
    a[0..7], b[0..5] on 256 active weighted samples."""
    a_parts, b_parts = [], []
    need = 256
    for _, v in j.batches4(m, cohort="weighted", size=4096):
        act_idx = np.flatnonzero(v["active"])
        if not len(act_idx):
            continue
        take = act_idx[:need]
        a_parts.append(v["a"][:, take])
        b_parts.append(v["b"][:, take])
        need -= len(take)
        if need <= 0:
            break
    assert need == 0
    a = np.hstack(a_parts)
    b = np.hstack(b_parts)
    ab = np.vstack((a, b))
    ab_rank = f2_rank_bits(ab)
    # Compute exact affine parameters (c0, c1, gamma0, gamma1) where Y = c*T + gamma mod z^2
    def params(a_in, b_in):
        ones = np.ones(a_in.shape[1], dtype=bool)
        z = j.blank(2, a_in.shape[1])
        e0 = j.blank(2, a_in.shape[1]); e0[0] = 1
        gamma, _, _ = alg_monic_direct(a_in, b_in, z, ones, m, False)
        y_e0, _, _ = alg_monic_direct(a_in, b_in, e0, ones, m, False)
        c_poly = y_e0 ^ gamma
        return np.vstack((c_poly, gamma))

    base_p = params(a, b)
    param_rank = f2_rank_bits(base_p)
    assert ab_rank == 168 and param_rank == 48

    def safe_ok_idx(a_in, b_in):
        ok0 = (a_in[0] != 0) & (b_in[0] != 0)
        idx0 = np.flatnonzero(ok0)
        f3 = j.ratio(a_in[:, idx0], b_in[:, idx0])
        d1 = a_in[2:6, idx0] ^ j.mul(f3[0], b_in[2:6, idx0]) ^ j.mul(f3[1], b_in[1:5, idx0])
        ok1 = d1[0] != 0
        idx1 = idx0[ok1]
        f2 = j.ratio(b_in[:, idx1], d1[:, ok1])
        d00 = b_in[2, idx1] ^ j.mul(f2[0], d1[2, ok1]) ^ j.mul(f2[1], d1[1, ok1])
        return idx1[d00 != 0]

    changed_counts = {}
    if m == 28:
        for k in range(8):
            a2 = a.copy(); a2[k] ^= 1
            ok_idx = safe_ok_idx(a2, b)
            diff = params(a2[:, ok_idx], b[:, ok_idx]) ^ base_p[:, ok_idx]
            changed_counts[f"a{k}"] = int(j.pop(diff.any(axis=0)))
            assert changed_counts[f"a{k}"] > 0
        for k in range(6):
            b2 = b.copy(); b2[k] ^= 1
            ok_idx = safe_ok_idx(a, b2)
            diff = params(a[:, ok_idx], b2[:, ok_idx]) ^ base_p[:, ok_idx]
            changed_counts[f"b{k}"] = int(j.pop(diff.any(axis=0)))
            assert changed_counts[f"b{k}"] > 0
    else:
        for name, arr, idx in (("a5", "a", 5), ("a6", "a", 6), ("a7", "a", 7), ("b5", "b", 5)):
            a2, b2 = a.copy(), b.copy()
            (a2 if arr == "a" else b2)[idx] ^= 1
            diff = params(a2, b2) ^ base_p
            changed_counts[name] = int(j.pop(diff.any(axis=0)))
            assert changed_counts[name] > 0
    return dict(
        sample_rows=int(a.shape[1]),
        boundary_ab_bits=168,
        boundary_ab_F2_rank=ab_rank,
        transfer_params_bits=48,
        transfer_params_F2_rank=param_rank,
        nonzero_perturbation_counts=changed_counts,
    )


def verify_site(m, direct3_ref):
    cohort_stats = {name: dict(rows=0, active=0, inactive=0) for name, _, _ in COHORT_RANGES}
    direct3_hashes = {name: hashlib.sha256() for name, _, _ in COHORT_RANGES}
    out_hashes = {
        alg_name: {
            "Y_all": hashlib.sha256(),
            "T_rec_all": hashlib.sha256(),
            "Y_active": hashlib.sha256(),
            "T_active": hashlib.sha256(),
        }
        for alg_name, _ in ALGORITHMS
    }
    cohort_out_hashes = {
        name: {"Y_all": hashlib.sha256(), "T_rec_all": hashlib.sha256()}
        for name, _, _ in COHORT_RANGES
    }
    ledgers = {}
    invariants = collections.Counter()

    for pos, v in j.batches4(m, cohort="all", size=4096):
        w = v["a"].shape[1]
        active = v["active"]
        a, b, T, Y_ref = v["a"], v["b"], v["T"], v["Y"]
        # Verify fixture off-branch identity invariant
        j.eq(Y_ref[:, ~active], T[:, ~active])

        # Record inactive zero-denominator counts to confirm arbitrary occupied off-branch words
        invariants["inactive_zero_a0"] += int(j.pop((~active) & (a[0] == 0)))
        invariants["inactive_zero_b0"] += int(j.pop((~active) & (b[0] == 0)))
        invariants["active_rows"] += int(j.pop(active))

        # Run all 5 algorithms in BOTH directions and cross-check
        alg_outputs = {}
        for alg_name, fn in ALGORITHMS:
            y_fwd, snap_fwd, aux_fwd = fn(a, b, T, active, m, False)
            t_bwd, snap_bwd, aux_bwd = fn(a, b, Y_ref, active, m, True)
            # Exact output test in BOTH senses on ALL lanes (active + inactive)
            j.eq(y_fwd, Y_ref)
            j.eq(t_bwd, T)
            # Explicit chained round-trip on first and last batches (all lanes already
            # satisfy y_fwd == Y_ref and t_bwd == T bit-for-bit, so deterministic chaining holds everywhere)
            if pos == 0 or pos >= 102400:
                t_rt, _, _ = fn(a, b, y_fwd, active, m, True)
                y_rt, _, _ = fn(a, b, t_bwd, active, m, False)
                j.eq(t_rt, T)
                j.eq(y_rt, Y_ref)

            if alg_name not in ledgers:
                ledgers[alg_name] = dict(forward=snap_fwd, backward=snap_bwd)
            else:
                assert ledgers[alg_name]["forward"] == snap_fwd
                assert ledgers[alg_name]["backward"] == snap_bwd

            out_hashes[alg_name]["Y_all"].update(j.canonical_bytes(y_fwd))
            out_hashes[alg_name]["T_rec_all"].update(j.canonical_bytes(t_bwd))
            if active.any():
                out_hashes[alg_name]["Y_active"].update(j.canonical_bytes(y_fwd[:, active]))
                out_hashes[alg_name]["T_active"].update(j.canonical_bytes(t_bwd[:, active]))
            alg_outputs[alg_name] = (y_fwd, t_bwd, aux_fwd)

        # Verify exact algebraic identities on active lanes against reference fields
        if active.any():
            act = active
            u_ref = v["u"][:, act]
            d0_ref = v["d0"][:, act]
            f2_ref = v["f2"][:, act]
            f3_ref = v["f3"][:, act]
            d1_ref = v["d1"][:, act]
            a_act = a[:, act]
            b_act = b[:, act]

            # 1. Exact inverse transfer matrix identity: u*b + f2*a == z^4 * d0 (mod z^6)
            lhs = j.prod(u_ref, b_act)[:6] ^ j.prod(f2_ref, a_act)[:6]
            assert not lhs[:4].any()
            j.eq(lhs[4:6], d0_ref)
            invariants["identity_ub_f2a_verified"] += int(a_act.shape[1])

            # 2. baseline_direct3 matches reference d0, u, d1, f2, f3
            b_aux = alg_outputs["baseline_direct3"][2]
            j.eq(b_aux["d0"][:, act], d0_ref)
            j.eq(b_aux["u"][:, act], u_ref)
            j.eq(b_aux["d1"][:, act], d1_ref)
            j.eq(b_aux["f2"][:, act], f2_ref)
            j.eq(b_aux["f3"][:, act], f3_ref)

            # 3. monic_direct identities: u0 == q1_hat, d0 exact, eta_hat == a0 * eta
            m_aux = alg_outputs["monic_direct"][2]
            j.eq(m_aux["d0"][:, act], d0_ref)
            j.eq(m_aux["u"][:, act], u_ref)
            j.eq(m_aux["q1h"][act], u_ref[0])
            j.eq(m_aux["eta_hat"][:, act], j.mul(a_act[0], b_aux["eta"][:, act]))
            if m == 18:
                assert (d0_ref[0] == 1).all()

            # 4. pure_pade exact scale law: tu == lam * u, lam == (tu0 / b0)^2, tw_hat0 == lam at m=18
            p_aux = alg_outputs["pure_pade"][2]
            tu_act = p_aux["tu"][:, act]
            tw_act = p_aux["tw_hat"][:, act]
            lam = j.sq(j.mul(tu_act[0], j.I[b_act[0]]))
            assert lam.all()
            j.eq(tu_act, j.mul(lam, u_ref))
            if m == 18:
                j.eq(tw_act[0], lam)
            invariants["pade_scale_law_verified"] += int(a_act.shape[1])

            # 5. monic_pade identities: U == u / u0, u0 == b0^2 / tu0
            mp_aux = alg_outputs["monic_pade"][2]
            j.eq(mp_aux["u0"][act], u_ref[0])
            j.eq(j.mul(mp_aux["u0"][act], mp_aux["U"][:, act]), u_ref)

            # 6. sylvester_ff exact minor & Plucker identities: m_u == Lam * u, Lam == (D10 / b0)^2
            s_aux = alg_outputs["sylvester_ff"][2]
            Lam = j.sq(j.mul(s_aux["D10"][act], j.I[b_act[0]]))
            assert Lam.all()
            j.eq(s_aux["m_u"][:, act], j.mul(Lam, u_ref))
            j.eq(s_aux["m_f2"][:, act], j.mul(Lam, f2_ref))
            j.eq(s_aux["md01"][act], j.mul(Lam, d0_ref[1]))
            if m == 28:
                j.eq(s_aux["md00"][act], j.mul(Lam, d0_ref[0]))
            else:
                # Explicitly check m_d00 == Lambda on m=18
                md00_check = (
                    j.mul(b_act[4], s_aux["m_u"][0, act])
                    ^ j.mul(b_act[3], s_aux["m_u"][1, act])
                    ^ j.mul(b_act[2], s_aux["m_u"][2, act])
                    ^ j.mul(a_act[4], s_aux["m_f2"][0, act])
                    ^ j.mul(a_act[3], s_aux["m_f2"][1, act])
                )
                j.eq(md00_check, Lam)
            invariants["sylvester_plucker_verified"] += int(a_act.shape[1])

        # Slice cohort statistics and direct3 pinned digests
        y_monic, t_monic, _ = alg_outputs["monic_direct"]
        b_aux = alg_outputs["baseline_direct3"][2]
        for cname, lo, hi in COHORT_RANGES:
            s_lo = max(pos, lo) - pos
            s_hi = min(pos + w, hi) - pos
            if s_lo >= s_hi:
                continue
            sl = slice(s_lo, s_hi)
            sub_act = active[sl]
            cohort_stats[cname]["rows"] += s_hi - s_lo
            cohort_stats[cname]["active"] += int(j.pop(sub_act))
            cohort_stats[cname]["inactive"] += int(j.pop(~sub_act))
            cohort_out_hashes[cname]["Y_all"].update(j.canonical_bytes(y_monic[:, sl]))
            cohort_out_hashes[cname]["T_rec_all"].update(j.canonical_bytes(t_monic[:, sl]))
            if sub_act.any():
                idx_act = np.arange(s_lo, s_hi)[sub_act]
                direct3_hashes[cname].update(
                    j.canonical_bytes(
                        np.vstack((b_aux["eta"][:, idx_act], b_aux["d0"][:, idx_act], y_monic[:, idx_act]))
                    )
                )

    # Confirm exact match against pinned direct3.json digests and counts
    for cname, _, _ in COHORT_RANGES:
        ref_c = direct3_ref["cohorts"][cname]
        assert cohort_stats[cname]["rows"] == ref_c["rows"]
        assert cohort_stats[cname]["active"] == ref_c["stats"][str(m)]["active"]
        assert cohort_stats[cname]["inactive"] == ref_c["stats"][str(m)]["outside_branch"]
        assert direct3_hashes[cname].hexdigest() == ref_c["digests"][str(m)], (m, cname)

    # Confirm all 5 algorithms produce bit-for-bit identical output hashes
    ref_out = {k: h.hexdigest() for k, h in out_hashes["baseline_direct3"].items()}
    for alg_name, hdict in out_hashes.items():
        cur = {k: h.hexdigest() for k, h in hdict.items()}
        assert cur == ref_out, (m, alg_name)

    return dict(
        m=m,
        total_rows=sum(c["rows"] for c in cohort_stats.values()),
        cohorts={
            cname: dict(
                **cohort_stats[cname],
                direct3_pinned_sha=direct3_hashes[cname].hexdigest(),
                Y_all_sha=cohort_out_hashes[cname]["Y_all"].hexdigest(),
                T_rec_all_sha=cohort_out_hashes[cname]["T_rec_all"].hexdigest(),
            )
            for cname, _, _ in COHORT_RANGES
        },
        output_hashes_all_algorithms_equal=ref_out,
        invariants=dict(invariants),
        ledgers=ledgers,
        sensitivity=sensitivity_audit(m),
        errors=0,
    )


def build_projections(site18, site28):
    room = j.room4(889, 300)
    ranks = {(r["i"], r["k"]): r for r in j.rec3("serial")["VERIFIED"]["ranks"]}

    # Calibrate DP against retree.json first
    retree_ref = j.rec3("retree")["PROJECTED"]
    cal_unroll2 = reoptimize_dp(889, ranks, 420 + 47, 504 + 59, forbid_t3_wide=False)
    assert cal_unroll2["T"] == retree_ref["forced_unit_screen_889"]["2"]["separate_H_D"]["T"] == 88022
    cal_unroll3 = reoptimize_dp(889, ranks, 10**9, 10**9, forbid_t3_wide=True)
    assert cal_unroll3["T"] == retree_ref["forced_unit_screen_889"]["3"]["separate_H_D"]["T"] == 93030

    summary = {}
    for alg_name, _ in ALGORITHMS:
        l18 = site18["ledgers"][alg_name]
        l28 = site28["ledgers"][alg_name]
        p18_f, p18_b = l18["forward"]["products"], l18["backward"]["products"]
        p28_f, p28_b = l28["forward"]["products"], l28["backward"]["products"]
        i18_f, i18_b = l18["forward"]["reciprocals"], l18["backward"]["reciprocals"]
        i28_f, i28_b = l28["forward"]["reciprocals"], l28["backward"]["reciprocals"]

        prod_both = p18_f + p18_b + p28_f + p28_b
        inv_both = i18_f + i18_b + i28_f + i28_b

        T_prod_only = prod_both * T_PER_PROD
        T_inv_unctrl = T_prod_only + inv_both * T_PER_INV_UNCTRL
        T_inv_ctrl = T_prod_only + inv_both * T_PER_INV_CTRL

        # Average per-direction site costs for symmetric interval DP
        c18_prod = (p18_f + p18_b) * T_PER_PROD // 2
        c28_prod = (p28_f + p28_b) * T_PER_PROD // 2
        c18_inv = c18_prod + (i18_f + i18_b) * T_PER_INV_UNCTRL // 2
        c28_inv = c28_prod + (i28_f + i28_b) * T_PER_INV_UNCTRL // 2

        dp_prod = reoptimize_dp(889, ranks, c18_prod, c28_prod, forbid_t3_wide=True)
        dp_inv = reoptimize_dp(889, ranks, c18_inv, c28_inv, forbid_t3_wide=True)

        summary[alg_name] = dict(
            m18=dict(forward=l18["forward"], backward=l18["backward"]),
            m28=dict(forward=l28["forward"], backward=l28["backward"]),
            combined=dict(
                forward_products=p18_f + p28_f,
                backward_products=p18_b + p28_b,
                both_products=prod_both,
                eliminated_products_vs_direct3_both=180 - prod_both,
                forward_reciprocals=i18_f + i28_f,
                backward_reciprocals=i18_b + i28_b,
                both_reciprocals=inv_both,
            ),
            fixed_unroll2_budget=dict(
                products_only=dict(
                    T_both=T_prod_only,
                    B=j.project4(T_prod_only, 889),
                    gap_to_300_T=T_prod_only - room,
                ),
                with_uncontrolled_reciprocals_102T=dict(
                    T_both=T_inv_unctrl,
                    B=j.project4(T_inv_unctrl, 889),
                    gap_to_300_T=T_inv_unctrl - room,
                ),
                with_controlled_reciprocals_114T=dict(
                    T_both=T_inv_ctrl,
                    B=j.project4(T_inv_ctrl, 889),
                    gap_to_300_T=T_inv_ctrl - room,
                ),
            ),
            reoptimized_tree_889=dict(
                products_only=dp_prod,
                with_uncontrolled_reciprocals_102T=dp_inv,
            ),
        )

    # Exact single-site m=18 threshold to cross 300 B under reoptimized tree DP
    # unroll=3 tree is 93030 T with [18,22] costing 3855 T/dir; replacing [18,22]
    # by [18,19,21](963) + [19,20,21](696) + C18 leaves 93030 - 2*(3855 - 1659 - C18)
    # = 88638 + 2*C18 <= budget3(889, 300) = 90860.054259 => C18 < 1111.027129 T/dir.
    m18_single_site_hurdle_T_each = (j.budget3(889, 300) - (93030 - 2 * (3855 - 1659))) / 2.0

    return dict(
        scope=(
            "Word-level disjoint multiplication and reciprocal ledgers for five right-boundary "
            "algebraic reconstructions (baseline_direct3, monic_direct, pure_pade, monic_pade, "
            "sylvester_ff). Fixed unroll=2 base 85962 T and reoptimized q=889 tree DP still grant "
            "remaining unimplemented long nodes, controls, phase, and 36-qubit ancilla pebbling. "
            "Projection only; no gate circuit built."
        ),
        reference_base_without_t3_T=85962,
        room_300_both_T=room,
        room_300_each_dir_T=room / 2.0,
        max_products_per_dir_if_invs_free=room / (2.0 * T_PER_PROD),
        unroll3_verified_family_T=93030,
        unroll3_verified_family_B=j.whole3(93030, 889),
        m18_single_site_hurdle_T_each=m18_single_site_hurdle_T_each,
        tariffs_T=dict(
            field_product=T_PER_PROD,
            reciprocal_uncontrolled=T_PER_INV_UNCTRL,
            reciprocal_controlled=T_PER_INV_CTRL,
        ),
        algorithms=summary,
        complete_Q=None,
        HMR=None,
        charged_T=None,
        full_T=None,
        new_score=None,
        net_saving=None,
        build=False,
    )


def main():
    t0 = time.monotonic()
    assert (HERE / "REPORT.md").is_file(), "Save REPORT.md before running check.py"

    direct3_ref = j.rec3("direct3")["VERIFIED"]
    site18 = verify_site(18, direct3_ref)
    print(
        "VERIFIED m=18",
        {k: v["active"] for k, v in site18["cohorts"].items()},
        {k: (v["forward"]["products"], v["forward"]["reciprocals"]) for k, v in site18["ledgers"].items()},
        flush=True,
    )
    site28 = verify_site(28, direct3_ref)
    print(
        "VERIFIED m=28",
        {k: v["active"] for k, v in site28["cohorts"].items()},
        {k: (v["forward"]["products"], v["backward"]["products"], v["forward"]["reciprocals"], v["backward"]["reciprocals"]) for k, v in site28["ledgers"].items()},
        flush=True,
    )

    projected = build_projections(site18, site28)

    # Confirm baseline_direct3 matches direct3.json forward product counts exactly
    assert site18["ledgers"]["baseline_direct3"]["forward"]["products"] == 43
    assert site28["ledgers"]["baseline_direct3"]["forward"]["products"] == 47
    # Confirm monic_direct and pure_pade exact counts
    assert site18["ledgers"]["monic_direct"]["forward"]["products"] == 36
    assert site18["ledgers"]["monic_direct"]["backward"]["products"] == 36
    assert site28["ledgers"]["monic_direct"]["forward"]["products"] == 40
    assert site28["ledgers"]["monic_direct"]["backward"]["products"] == 40
    assert site18["ledgers"]["pure_pade"]["forward"]["products"] == 40
    assert site18["ledgers"]["pure_pade"]["forward"]["reciprocals"] == 2
    assert site28["ledgers"]["pure_pade"]["forward"]["reciprocals"] == 2
    assert site28["ledgers"]["pure_pade"]["backward"]["reciprocals"] == 2

    verified = dict(
        scope=(
            "Fixed structured DQI RS [4095,4025,71] over GF(4096), right-boundary length-three "
            "unit transfer at m=18 (d0[0]=1 fixed) and m=28 (variable d0[0]). Exact forward "
            "(T->Y), backward (Y->T), round-trip, and off-branch identity verification across "
            "all 103,078 fixture rows (102,400 weighted + 14 historical + 664 directed) for all "
            "five algebraic reconstructions, with instrumented disjoint product/reciprocal counts "
            "and pinned direct3.json digest checks. Word-level only."
        ),
        source_hash=direct3_ref["source_hash"],
        fixture_rows_per_site=103078,
        sites={"18": site18, "28": site28},
        algorithms_verified=[name for name, _ in ALGORITHMS],
        script_sha=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    )

    receipt_path = HERE / "receipt.json"
    receipt_doc = dict(VERIFIED=verified, PROJECTED=projected)
    receipt_path.write_text(
        json.dumps(receipt_doc, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
        encoding="utf-8",
    )

    md = projected["algorithms"]["monic_direct"]
    pp = projected["algorithms"]["pure_pade"]
    handoff = dict(
        track="neon_reverse",
        input="Right-boundary (active, a=d3[:8], b=d2[:6], T=2 words) forward; (active, a, b, Y=2 words) backward. No prior F series or reference fields.",
        output="Forward Y = a(T+eta)/d0 mod z^2 on active rows, identity Y=T off-branch; backward exact inverse T = d0*Y/a + eta mod z^2.",
        compatible_with=[
            "four.batches4 / four.views right-boundary contract (m=18 and m=28)",
            "direct3.json pinned active outputs and hashes",
            "retree.py unroll=2 length-three intervention interface (18->21->22 and 28->31->32)",
        ],
        forward_T=None,
        return_T=None,
        peak_Q=None,
        HMR=None,
        scope=(
            "Word-level exact algebraic reconstruction study and rigorous scoped negative on "
            "eliminating >=32 field products at the isolated right boundary (a,b,T)->Y. Verified "
            "on all 103,078 rows at m=18 and m=28 in both senses."
        ),
        verified=dict(
            rows_per_site=103078,
            m18_active=site18["invariants"]["active_rows"],
            m28_active=site28["invariants"]["active_rows"],
            m18_Y_all_sha=site18["output_hashes_all_algorithms_equal"]["Y_all"],
            m18_T_rec_all_sha=site18["output_hashes_all_algorithms_equal"]["T_rec_all"],
            m28_Y_all_sha=site28["output_hashes_all_algorithms_equal"]["Y_all"],
            m28_T_rec_all_sha=site28["output_hashes_all_algorithms_equal"]["T_rec_all"],
            direct3_pinned_digests_matched=True,
            monic_direct_products_per_dir=dict(m18=36, m28=40, total=76),
            pure_pade_products_per_dir=dict(m18=40, m28_fwd=44, m28_bwd=42, fwd_total=84, bwd_total=82),
            pure_pade_reciprocals_per_dir=dict(m18=2, m28=2, total=4),
            avoids_d1_f2_f3_d0_verified="pure_pade",
            receipt_sha=hashlib.sha256(receipt_path.read_bytes()).hexdigest(),
        ),
        projected=dict(
            room_300_both_T=projected["room_300_both_T"],
            monic_direct=dict(
                products_only_T_both=md["fixed_unroll2_budget"]["products_only"]["T_both"],
                products_only_B=md["fixed_unroll2_budget"]["products_only"]["B"],
                with_102T_invs_T_both=md["fixed_unroll2_budget"]["with_uncontrolled_reciprocals_102T"]["T_both"],
                with_102T_invs_B=md["fixed_unroll2_budget"]["with_uncontrolled_reciprocals_102T"]["B"],
                reopt_tree_products_only_B=md["reoptimized_tree_889"]["products_only"]["B"],
                reopt_tree_with_102T_invs_B=md["reoptimized_tree_889"]["with_uncontrolled_reciprocals_102T"]["B"],
            ),
            pure_pade=dict(
                products_only_T_both=pp["fixed_unroll2_budget"]["products_only"]["T_both"],
                products_only_B=pp["fixed_unroll2_budget"]["products_only"]["B"],
                with_102T_invs_T_both=pp["fixed_unroll2_budget"]["with_uncontrolled_reciprocals_102T"]["T_both"],
                with_102T_invs_B=pp["fixed_unroll2_budget"]["with_uncontrolled_reciprocals_102T"]["B"],
            ),
            conclusion=(
                "Scoped negative: d1, f2, f3, and d0 can be eliminated completely via minimal [1/2] "
                "Pade / shifted Hankel minors (cutting reciprocals from 13 to 8 both dirs), and "
                "monic_direct eliminates 14 products/dir (90->76), but right-boundary reconstruction "
                "plateaus at 6384 T products-only / 7710-7884 T with reciprocals, still 1486-2986 T "
                "above the 4898.054 T 300 B budget before control, phase, and 36-qubit scratch."
            ),
            complete_Q=None,
            HMR=None,
            charged_T=None,
            build=False,
            net_saving=None,
        ),
        missing=[
            "36-qubit (3-word) ancilla-bounded reversible schedule / pebbling at q=889",
            "controlled off-branch masking, phase verification, and HMR gate ledger",
            "interface change relocating work before H and d0 are destroyed (required to cross 300 B)",
            "remaining unimplemented long nodes, degree routing, and terminal Q->N in global tree",
        ],
        net_saving=None,
        build=False,
    )
    handoff_path = HERE / "handoff.json"
    handoff_path.write_text(
        json.dumps(handoff, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
        encoding="utf-8",
    )

    elapsed = round(time.monotonic() - t0, 3)
    print(
        "DONE neon_reverse",
        "elapsed_s", elapsed,
        "monic_direct_T_prod", md["fixed_unroll2_budget"]["products_only"]["T_both"],
        "monic_direct_B_prod", round(md["fixed_unroll2_budget"]["products_only"]["B"], 6),
        "monic_direct_B_inv102", round(md["fixed_unroll2_budget"]["with_uncontrolled_reciprocals_102T"]["B"], 6),
        "pure_pade_B_inv102", round(pp["fixed_unroll2_budget"]["with_uncontrolled_reciprocals_102T"]["B"], 6),
        "reopt_md_B_prod", round(md["reoptimized_tree_889"]["products_only"]["B"], 6),
        "reopt_md_B_inv102", round(md["reoptimized_tree_889"]["with_uncontrolled_reciprocals_102T"]["B"], 6),
        "receipt_sha", handoff["verified"]["receipt_sha"],
        "handoff_sha", hashlib.sha256(handoff_path.read_bytes()).hexdigest(),
        flush=True,
    )


if __name__ == "__main__":
    main()
