# SPDX-License-Identifier: Apache-2.0
"""Q2: what the converter is, why it cannot be skipped, and where the return premium comes from.

All statements are checked on random weight-35 error patterns over GF(2^12) (official field, primitive 2).

A. Algebra of the value interpolant N (N(X_k) = Y_k on the roots of the monic locator L(x) = prod (x - X_k)):
   A1  L' = b^2 and L = a^2 + x b^2 with a, b of degree <= 17 (characteristic two).
   A2  half-size Bezout  u a + v b = 1  gives  1/L' = x u^2 + v^2  (mod L).
   A3  N = Omega (x u^2 + v^2) mod L interpolates the error values; equivalently, in y = sqrt(x),
       nu(y) = omega(y) / lambda'(y) mod lambda(y): ONE modular division of degree 35.
   A4  Euler / trace form: S_i = sum_k Y_k X_k^i = [x^34] (N x^i L' mod L).  The syndromes are the trace
       moments of N: given L, the map N -> (S_0..S_34) is linear with the power-sum Hankel matrix.
   A5  converter-free identity: phase scalar Phi = sum_k M(X_k) Y_k = sum_{i<35} r_i S_i with r = M mod L.
       The division by L' disappears but r needs deg(M) = 4094 quantum reduction steps.
B. Operation counts (quantum x quantum GF(2^12) products, inversions) of converter routes.
C. The deferred-payment law behind the +19,422 T return premium (phase-exact toy model of one scaling event).
D. Zero-scratch scaled swap (V, B) -> (B/s, s V) by three lifting products.

Run:  python -I -B s4_converter.py [instances] [seed]
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fable_common as fc
from fable_common import (EXP, LOG, ORDER, div, from_roots, inv, mul, padd, pderiv, pdivmod, peval, pgcdex, pmod,
                          pmul, pscale, sqrt, trim)

import random

T_ERR = 35
MUL12, INV12 = 42, 57          # Toffoli prices of #47 kernels: GF(2^12) product, 12-bit reciprocal (fresh layout)
POINTS = 4026


class Counter:
    def __init__(self):
        self.mul = 0
        self.inv = 0

    def pmul(self, a, b):
        self.mul += len(a) * len(b)
        return pmul(a, b)

    def pdivmod(self, a, b):
        a, b = trim(a), trim(b)
        steps = max(0, len(a) - len(b) + 1)
        self.inv += 1
        self.mul += steps * len(b) + steps       # quotient coefficient + row update
        return pdivmod(a, b)


def squares(p):
    """p(x)^2 as a polynomial in x^2 -> coefficient list of q with q(x) = p(x)^2."""
    out = [0] * (2 * len(p) - 1) if p else []
    for i, c in enumerate(p):
        out[2 * i] = mul(c, c)
    return trim(out)


def instance(rng):
    pos = rng.sample(range(ORDER), T_ERR)
    X = [EXP[p] for p in pos]
    Y = [rng.randrange(1, 4096) for _ in pos]
    L = from_roots(X)                                   # monic, degree 35
    Omega = []
    for xk, yk in zip(X, Y):
        quo, rem = pdivmod(L, [xk, 1])
        assert not rem
        Omega = padd(Omega, pscale(quo, yk))            # Omega = sum_k Y_k L/(x - X_k), degree <= 34
    return X, Y, L, Omega


def main():
    n_inst = int(sys.argv[1]) if len(sys.argv) > 1 else 60
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 7
    rng = random.Random(seed)
    res = {}
    cnt_direct = Counter()
    checks = dict(A1=0, A2=0, A3=0, A4=0, A5=0)
    for _ in range(n_inst):
        X, Y, L, Omega = instance(rng)
        # ---- A1
        a = [sqrt(c) for c in L[0::2]]
        b = [sqrt(c) for c in L[1::2]]
        Lp = pderiv(L)
        assert Lp == squares(b)
        assert L == padd(squares(a), pmul([0, 1], squares(b)))
        assert len(trim(a)) <= 18 and len(trim(b)) <= 18
        checks["A1"] += 1
        # ---- A2 (half-size extended Euclid, counted)
        r0, r1 = trim(a), trim(b)
        u0, u1, v0, v1 = [1], [], [], [1]
        while r1:
            q, r = cnt_direct.pdivmod(r0, r1)
            r0, r1 = r1, r
            u0, u1 = u1, padd(u0, cnt_direct.pmul(q, u1))
            v0, v1 = v1, padd(v0, cnt_direct.pmul(q, v1))
        assert len(r0) == 1, "gcd(a, b) must be constant for a squarefree locator"
        g = inv(r0[0])
        cnt_direct.inv += 1
        u, v = pscale(u0, g), pscale(v0, g)
        assert padd(pmul(u, a), pmul(v, b)) == [1]
        W = padd(pmul([0, 1], squares(u)), squares(v))
        assert pmod(pmul(W, Lp), L) == [1]
        checks["A2"] += 1
        # ---- A3
        N = pmod(cnt_direct.pmul(Omega, W), L)
        cnt_direct.mul += (len(Omega) + len(W) - 1 - T_ERR) * T_ERR     # reduction modulo the quantum L
        assert len(N) <= T_ERR
        assert all(peval(N, xk) == yk for xk, yk in zip(X, Y))
        # the same statement in the square-root variable y: nu = omega * (v(y^2) + y u(y^2)) mod lambda
        lam = [sqrt(c) for c in L]
        om = [sqrt(c) for c in Omega]
        beta = [0] * (2 * max(len(u), len(v)) + 1)
        for i, c in enumerate(v):
            beta[2 * i] = c
        for i, c in enumerate(u):
            beta[2 * i + 1] = c
        nu = pmod(pmul(om, trim(beta)), lam)
        assert [mul(c, c) for c in nu] == N + [0] * (len(nu) - len(N))
        lamp = pderiv(lam)
        assert pmod(pmul(nu, lamp), lam) == trim(om)       # nu * lambda' = omega (mod lambda)
        checks["A3"] += 1
        # ---- A4
        for i in (0, 1, 7, 34, 35, 69):
            s_i = 0
            for xk, yk in zip(X, Y):
                s_i ^= mul(yk, EXP[(LOG[xk] * i) % ORDER])
            top = pmod(pmul(pmul(N, [0] * i + [1]), Lp), L)
            assert (top[T_ERR - 1] if len(top) == T_ERR else 0) == s_i
        checks["A4"] += 1
        # ---- A5
        Mk = [rng.randrange(4096) for _ in X]             # classical mask values at the (unknown) error positions
        r = []
        for xk, mk in zip(X, Mk):                          # r = interpolant of M on the roots = M mod L
            quo, _ = pdivmod(L, [xk, 1])
            r = padd(r, pscale(quo, div(mk, peval(Lp, xk))))
        phi = 0
        for mk, yk in zip(Mk, Y):
            phi ^= mul(mk, yk)
        acc = 0
        for i, ri in enumerate(r):
            s_i = 0
            for xk, yk in zip(X, Y):
                s_i ^= mul(yk, EXP[(LOG[xk] * i) % ORDER])
            acc ^= mul(ri, s_i)
        assert acc == phi
        checks["A5"] += 1
    print("== A. identities verified on", n_inst, "random weight-35 patterns:", checks)
    res["identities"] = checks

    # ------------------------------------------------------------------ B. operation counts
    direct_mul = cnt_direct.mul / n_inst
    direct_inv = cnt_direct.inv / n_inst
    t_direct = direct_mul * MUL12 + direct_inv * INV12
    print("\n== B. converter routes (forward only; quantum-by-quantum GF(2^12) products)")
    print(f"   textbook route  Bezout(a,b) -> W = x u^2 + v^2 -> N = Omega W mod L : {direct_mul:8.0f} products,"
          f" {direct_inv:4.1f} reciprocals  ~ {t_direct:9,.0f} T   (needs 34 extra words for u, v, W)")
    half_solve = 6 * sum(range(1, 18))
    print(f"   half-size Bezoutian solve with two right-hand sides (6 dB per level)    : {half_solve:8d} products"
          f"                 ~ {half_solve * MUL12:9,.0f} T")
    print(f"   #47 forward converter, measured                                        : {41956 / MUL12:8.0f} product-eq"
          f"                 = {41956:9,d} T  (in place, zero extra words)")
    krylov = 4094 * T_ERR
    print(f"   converter-free A5 (r = M mod L by Horner over the 4,094 mask coefficients): {krylov:8d} products"
          f"                 ~ {krylov * MUL12:9,.0f} T")
    per_pos = 12 + INV12
    print(f"   converter-free Forney scan: extra flag-gated numerator (12 AND) + 12-bit reciprocal ({INV12}) per position"
          f" = +{per_pos} T x {POINTS} = +{per_pos * POINTS:,} T on top of the zero tests")
    both = 41956 + 47324
    print(f"   #47 converter both ways = {both:,} T = {both / POINTS:.2f} T per scanned position: a converter-free scan"
          f" wins only below that per-position price.")
    res["routes"] = dict(direct_T=t_direct, half_solve_T=half_solve * MUL12, measured_T=41956,
                         krylov_T=krylov * MUL12, forney_scan_T=per_pos * POINTS, breakeven_per_position=both / POINTS)

    # ------------------------------------------------------------------ C. deferred payment law
    print("\n== C. deferred-payment law (phase-exact model of one in-place scaling event X <- X*c, c live)")
    # Basis-state model: an HMR of a register holding w with outcome mask m multiplies the phase by (-1)^{m.w}.
    par = lambda z: bin(z).count("1") & 1
    bad = 0
    trials = 20000
    for _ in range(trials):
        x, c = rng.randrange(4096), rng.randrange(1, 4096)
        m1, m2, m3 = rng.randrange(4096), rng.randrange(4096), rng.randrange(4096)
        phase = 0
        # forward: product into scratch (42 T), measure the old word, DEFER its phase
        yv = mul(x, c)
        phase ^= par(m1 & x)                 # debt created by HMR(X); nothing paid now
        # ... rest of the forward pass, scan, rest of the return ...
        # return: reconstruct the old word by a true division, pay the deferred debt with Z gates (0 T)
        ci = inv(c)                          # reciprocal (57 T)
        xr = mul(yv, ci)                     # quotient (42 T)
        phase ^= par(m1 & xr)                # Z^m1 on the reappeared word settles the forward debt
        phase ^= par(m2 & yv)                # HMR of the product ...
        phase ^= par(m2 & mul(xr, c))        # ... paid at once by a bilinear CZ network on live (X, c): 0 T
        phase ^= par(m3 & ci)                # HMR of the reciprocal ...
        phase ^= par(m3 & inv(c))            # ... needs the reciprocal again (reverse circuit / phase service)
        bad += phase != 0 or xr != x
    assert bad == 0
    print(f"   {trials} random (X, c, masks): value restored and net phase +1 in every case.")
    print("   forward price : 1 product, the erased operand's phase is deferred because the word reappears on return;")
    print("   return price  : 1 reciprocal + 1 product + reciprocal clean-up; the return cannot defer (nothing follows).")
    print("   paying on the forward pass instead would need the reciprocal there as well (quotient erasure).")
    print("   -> each scaling event costs (product) one way and (division or quotient phase) the other way;")
    print("      #47: synthesis closing 84 vs 339 at 33 slots, 32 quotient phases of 219, 8 Hermite returns.")
    res["deferred_trials"] = trials

    # ------------------------------------------------------------------ D. scaled swap
    for _ in range(5000):
        s = rng.randrange(1, 4096)
        V0, B0 = rng.randrange(4096), rng.randrange(4096)
        V, B = V0, B0
        B ^= mul(s, V)
        V ^= mul(inv(s), B)
        B ^= mul(s, V)
        assert V == mul(inv(s), B0) and B == mul(s, V0)
    print("\n== D. scaled swap: three lifting products map (V, B) -> (B/s, s V) with zero scratch (5,000 cases).")
    print("   The head division P = v/u and the next node's scale-in n = u*Y form exactly such a pair (s = u),")
    print("   but both u and 1/u must be live words, so the 24-bit reciprocal still sets the width.")
    fc.finish(res, "s4_converter.json")


if __name__ == "__main__":
    main()
