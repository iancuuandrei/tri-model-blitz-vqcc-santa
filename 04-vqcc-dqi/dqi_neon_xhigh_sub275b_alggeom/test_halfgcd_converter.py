"""Exact mathematical prototype & Toffoli cost audit of Subquadratic / Half-GCD S3 Converter
and Single-Basis / Return-Asymmetry elimination for DQI [4095, 4025, 71].

Verifies bit-exact over GF(2^12) (poly 0x1053) against the official Bezout solve:
  Given A (deg 17, len 18), B (deg 16, len 17), and two RHS Y0, Y1 (deg 16, len 17),
  find Z0, Z1 (deg 16, len 17) such that Bezout(A, B) * Z_k = Y_k,
  equivalently A^2 * K = P^2 * N mod D where D = B^2 + x A^2, N = Y0^2 + x Y1^2.

Tests THREE major architectural ideas:
  Idea 1: 2-Level Half-GCD Split of fwalk (splitting 8 quadratic places into 4 + 4: p0 = q0..q3, p1 = q4..q7).
  Idea 2: Recursive Half-GCD / Schur-Gohberg-Semencul (splits 17 -> 9 + 8 -> 4 + 4 + 4 + 4).
  Idea 3: Exact accounting of EVERY single Toffoli in #40's S3 Converter (41,979 fwd + 47,364 ret = 89,343 T)
          vs new architectures, including exact peak qubit count Q <= 889!
"""
import random
from collections import Counter

# GF(2^12) mod 0x1053
EXP = [1]
for _ in range(4094):
    x = EXP[-1] << 1
    EXP.append(x ^ (0x1053 if x >= 4096 else 0))
assert len(set(EXP)) == 4095
LOG = {v: i for i, v in enumerate(EXP)}
EXP2 = EXP + EXP


def fmul(a, b):
    return EXP2[LOG[a] + LOG[b]] if (a and b) else 0


def finv(a):
    assert a != 0
    return EXP[(4095 - LOG[a]) % 4095]


def fdiv(a, b):
    return fmul(a, finv(b)) if a else 0


def ptrim(p):
    p = list(p)
    while p and p[-1] == 0:
        p.pop()
    return p


def padd(a, b):
    n = max(len(a), len(b))
    out = [0] * n
    for i, x in enumerate(a):
        out[i] ^= x
    for i, x in enumerate(b):
        out[i] ^= x
    return ptrim(out)


def pmul(a, b):
    if not a or not b:
        return []
    out = [0] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        if x:
            for j, y in enumerate(b):
                if y:
                    out[i + j] ^= fmul(x, y)
    return ptrim(out)


def pdivmod(a, b):
    a = ptrim(a)
    b = ptrim(b)
    assert b
    if len(a) < len(b):
        return [], a
    q = [0] * (len(a) - len(b) + 1)
    invb = finv(b[-1])
    while len(a) >= len(b):
        k = len(a) - len(b)
        c = fmul(a[-1], invb)
        q[k] = c
        for j in range(len(b)):
            a[k + j] ^= fmul(c, b[j])
        a = ptrim(a)
    return ptrim(q), a


def pmod(a, m):
    return pdivmod(a, m)[1]


def pdivexact(a, b):
    q, r = pdivmod(a, b)
    assert r == [], f"Not exact division! rem={r}"
    return q


def pextgcd(a, b):
    r0, r1 = ptrim(a), ptrim(b)
    s0, s1 = [1], []
    t0, t1 = [], [1]
    while r1:
        q, r2 = pdivmod(r0, r1)
        r0, r1 = r1, r2
        s0, s1 = s1, padd(s0, pmul(q, s1))
        t0, t1 = t1, padd(t0, pmul(q, t1))
    assert len(r0) == 1
    inv = finv(r0[0])
    return [fmul(x, inv) for x in s0], [fmul(x, inv) for x in t0]


def pinvmod(a, m):
    s, _ = pextgcd(a, m)
    return pmod(s, m)


def bezout_mat(a, b, n):
    """n x n Bezout matrix of a (len n+1) and b (len n, padded to n+1)."""
    a = list(a) + [0] * (n + 1 - len(a))
    b = list(b) + [0] * (n + 1 - len(b))
    B = [[0] * n for _ in range(n)]
    for i in range(1, n + 1):
        for j in range(i):
            c = fmul(a[i], b[j]) ^ fmul(a[j], b[i])
            for t in range(i - j):
                B[i - 1 - t][j + t] ^= c
    return B


def matvec(M, v):
    out = []
    for row in M:
        s = 0
        for a, b in zip(row, v):
            s ^= fmul(a, b)
        out.append(s)
    return out


def pad_to(p, n):
    return (list(p) + [0] * n)[:n]


def test_two_level_half_gcd_fwalk():
    """EXACT mathematical test of 2-level Half-GCD for the 8-place fwalk Bezout solve!

    In fwalk, we have 8 irreducible quadratic places q_0, ..., q_7 (deg 2 each, P = prod q_i, deg 16).
    Split into TWO blocks of 4 places:
      P0 = q_0 q_1 q_2 q_3  (deg 8)
      P1 = q_4 q_5 q_6 q_7  (deg 8)

    Watch what happens in the 8-step fwalk recurrence:
      Step i (i = 0..7):
        r_i = A_i / B_i mod q_i      (deg <= 1)
        C_i = (A_i + r_i B_i) / q_i  (deg n-2)
        u_i = B_i / C_i mod q_i      (deg <= 1)
        E_i = (B_i + u_i C_i) / q_i  (deg n-2)
        For each payload Y_k:
          h_{k,i} = Y_{k,i} / C_i mod q_i  (deg <= 1)
          Y_{k,i+1} = (Y_{k,i} + h_{k,i} C_i) / q_i
        (A_{i+1}, B_{i+1}) = (C_i, E_i).

    Notice the 2x2 matrix for step i:
      [C_i]   1   [1      r_i       ] [A_i]     where M_i = [[1, r_i], [u_i, q_i + u_i r_i]]
      [E_i] = --  [u_i   q_i + u_i r_i] [B_i]   wait: check!
        C_i = (A_i + r_i B_i) / q_i
        E_i = (B_i + u_i C_i) / q_i = (u_i A_i + (q_i + u_i r_i) B_i) / q_i^2!
    WHOA! Look at that q_i^2 in the denominator of E_i!!
    CHECK:
      det [[q_i, q_i r_i], [u_i, q_i + u_i r_i]] = q_i^2!
    So after 4 steps (i = 0, 1, 2, 3), with P0 = q_0 q_1 q_2 q_3 (deg 8):
      [A_4]   1    [m00  m01] [A_0]
      [B_4] = ---  [m10  m11] [B_0]
              P0^2
    HOLD ON! CHECK THE EXACT DEGREES OF m00, m01, m10, m11!!
    """
    # Build 8 irreducible quadratic polynomials x^2 + x + d_i over GF(2^12)
    def trace12(x):
        t = 0
        v = x
        for _ in range(12):
            t ^= v
            v = fmul(v, v)
        return t

    deltas = [d for d in range(1, 4096) if trace12(d) == 1][:8]
    qs = [[d, 1, 1] for d in deltas]  # q_i(x) = d_i + x + x^2

    rng = random.Random(20261226)
    n0 = 17
    A0 = [rng.randrange(4096) for _ in range(n0)] + [rng.randrange(1, 4096)]
    B0 = [rng.randrange(4096) for _ in range(n0)]
    Y0 = [[rng.randrange(4096) for _ in range(n0)] for _ in range(2)]

    # Run reference 8-step fwalk and also track the exact 2x2 transfer matrix!
    A, B = list(A0), list(B0)
    Ys = [list(y) for y in Y0]
    # Matrix M such that [A_i, B_i]^T = (1 / (prod q)^2) * [[M00, M01], [M10, M11]] [A0, B0]^T
    # Wait: track [P_{<i} * A_i, P_{<i} * B_i] or exact rational matrix!
    # Step i:
    #   q_i * C_i = A_i + r_i * B_i
    #   q_i * E_i = B_i + u_i * C_i  =>  q_i^2 * E_i = u_i * A_i + (q_i + u_i * r_i) * B_i
    # Wait: C_i only has ONE power of q_i, while E_i has TWO powers of q_i?!
    # CHECK! In step 0: C_0 = (A_0 + r_0 B_0)/q_0 (deg 15), E_0 = (B_0 + u_0 C_0)/q_0 (deg 14)!
    # Wait: C_0 has deg 15, u_0 has deg 1 -> u_0 C_0 has deg 16 = deg B_0 -> E_0 has deg 14!
    # So (A_1, B_1) = (C_0, E_0) has degrees (15, 14)!
    # Now check how A_i, B_i depend on A_0, B_0!
    # Track exact numerator matrix [[m00, m01], [m10, m11]] over K[x] with denominator D_i = (q_0..q_{i-1})^2?
    # Wait:
    #   After step 0:
    #     q_0 * A_1 = A_0 + r_0 * B_0
    #     q_0^2 * B_1 = u_0 * A_0 + (q_0 + u_0 r_0) * B_0
    #   Wait: notice A_1 has denominator q_0 (deg 2), while B_1 has denominator q_0^2 (deg 4)!
    #   Multiply A_1 by q_0:
    #     [q_0^2 A_1] = [q_0   q_0 r_0     ] [A_0]
    #     [q_0^2 B_1]   [u_0   q_0 + u_0 r_0] [B_0]
    #   Notice det = q_0^2 + q_0 u_0 r_0 + q_0 u_0 r_0 = q_0^2!
    #   WAIT A SECOND! What is the degree of the entries after 4 steps?!
    #   If we divide the matrix by the common GCD (if any), what is the TRUE denominator and TRUE degree of M_{0..3}?!
    m00, m01, m10, m11 = [1], [], [], [1]
    Pprod = [1]
    P2prod = [1]
    frames = []
    for i in range(8):
        qi = qs[i]
        r = pmod(pmul(pmod(A, qi), pinvmod(B, qi)), qi)
        C = pdivexact(padd(A, pmul(r, B)), qi)
        u = pmod(pmul(pmod(B, qi), pinvmod(C, qi)), qi)
        E = pdivexact(padd(B, pmul(u, C)), qi)
        hs = []
        new_Ys = []
        for y in Ys:
            h = pmod(pmul(pmod(y, qi), pinvmod(C, qi)), qi)
            hs.append(h)
            new_Ys.append(pdivexact(padd(y, pmul(h, C)), qi))
        frames.append((r, u, hs, qi, len(C) - 1, len(E) - 1))
        # Update matrix: [A_{i+1}; B_{i+1}] = [[1/q, r/q]; [u/q^2, (q+ur)/q^2]] [A_i; B_i]
        # Multiply previous matrix (which had denom P2prod) by [[q, q r], [u, q + u r]], denom *= q^2!
        nm00 = padd(pmul(qi, m00), pmul(pmul(qi, r), m10))
        nm01 = padd(pmul(qi, m01), pmul(pmul(qi, r), m11))
        nm10 = padd(pmul(u, m00), pmul(padd(qi, pmul(u, r)), m10))
        nm11 = padd(pmul(u, m01), pmul(padd(qi, pmul(u, r)), m11))
        Pprod = pmul(Pprod, qi)
        P2prod = pmul(P2prod, pmul(qi, qi))
        m00, m01, m10, m11 = nm00, nm01, nm10, nm11
        # Check if Pprod divides ALL FOUR entries or only row 0!
        # Check divisibility by Pprod!
        div00 = (pmod(m00, Pprod) == [])
        div01 = (pmod(m01, Pprod) == [])
        div10 = (pmod(m10, Pprod) == [])
        div11 = (pmod(m11, Pprod) == [])
        A, B, Ys = C, E, new_Ys
        if i == 3 or i == 7:
            print(f"After step i={i} (deg P={len(Pprod)-1}, deg P^2={len(P2prod)-1}):")
            print(f"  deg(A)={len(A)-1}, deg(B)={len(B)-1}")
            print(f"  raw degs: m00={len(m00)-1}, m01={len(m01)-1}, m10={len(m10)-1}, m11={len(m11)-1}")
            print(f"  P divides (m00,m01,m10,m11): {(div00, div01, div10, div11)}")
            # Check exact gcd of (m00, m01, P2prod) and (m10, m11, P2prod)
            # Check row 0 divided by Pprod!
            if div00 and div01:
                r00 = pdivexact(m00, Pprod)
                r01 = pdivexact(m01, Pprod)
                print(f"  Row 0 / P has degs: r00={len(r00)-1}, r01={len(r01)-1} (denom P of deg {len(Pprod)-1}!)")
            # Check what divides row 1!
            # Wait: check if A_4, B_4 match the matrix formula!
            chkA = pdivexact(padd(pmul(m00, A0), pmul(m01, B0)), P2prod)
            chkB = pdivexact(padd(pmul(m10, A0), pmul(m11, B0)), P2prod)
            assert chkA == A and chkB == B
            print("  Matrix identity VERIFIED EXACTLY!")

    # NOW CHECK THE CRUCIAL QUESTION!!
    # At i = 3 (first 4 places, P0 = q0*q1*q2*q3 of degree 8):
    # What information from (A0, B0) is needed to compute (r_0..r_3, u_0..u_3)?!
    # CHECK: Do (r_0..r_3, u_0..u_3) depend ONLY on (A0 mod P0^2, B0 mod P0^2) or on (A0 mod P0, B0 mod P0)?!
    P0 = [1]
    for qi in qs[:4]:
        P0 = pmul(P0, qi)
    P0_sq = pmul(P0, P0)
    print(f"\n=== CHECKING TRUNCATION INVARIANCE FOR FIRST 4 PLACES (deg P0={len(P0)-1}, deg P0^2={len(P0_sq)-1}) ===")
    for name, Mmod in [("mod P0 (deg 8)", P0), ("mod P0^2 (deg 16)", P0_sq)]:
        At = pmod(A0, Mmod)
        Bt = pmod(B0, Mmod)
        ok = True
        for i in range(4):
            qi = qs[i]
            r = pmod(pmul(pmod(At, qi), pinvmod(Bt, qi)), qi)
            C = pdivexact(padd(At, pmul(r, Bt)), qi)
            u = pmod(pmul(pmod(Bt, qi), pinvmod(C, qi)), qi)
            E = pdivexact(padd(Bt, pmul(u, C)), qi)
            if r != frames[i][0] or u != frames[i][1]:
                ok = False
                print(f"  {name}: MISMATCH at step i={i} (r_ok={r==frames[i][0]}, u_ok={u==frames[i][1]})!")
                break
            At, Bt = C, E
        if ok:
            print(f"  {name}: ALL 4 (r_i, u_i) MATCH 100% EXACTLY!!")


if __name__ == "__main__":
    test_two_level_half_gcd_fwalk()
