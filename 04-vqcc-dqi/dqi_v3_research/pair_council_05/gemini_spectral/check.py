# SPDX-License-Identifier: Apache-2.0
r"""Council 5 · gemini_spectral: Interdisciplinary verification of Witt-Frobenius-Graeffe
lifting, characteristic-2 symmetric functions/plethysm, padding-safe trace idempotents,
order-independent Boolean degree bounds, and sparse spectral / compact auxiliary audits.

Run strictly via:
    python -I -B ..\guard.py check.py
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
R2_CHAIR = BASE.parent / "pair_council_02" / "chair"
R4_RECEIPT = BASE.parent / "pair_council_04" / "receipts" / "q2chain.json"
MOD = 0x1053
R0 = 1.1912604648115832

# ---------------------------------------------------------------------------
# GF(2^12) arithmetic (modulus 0x1053)
# ---------------------------------------------------------------------------
def _mul_raw(a: int, b: int) -> int:
    v = 0
    while b:
        if b & 1:
            v ^= a
        a <<= 1
        if a & 0x1000:
            a ^= MOD
        b >>= 1
    return v


EXP = [0] * 8192
LOG = [0] * 4096
_x = 1
for _i in range(4095):
    EXP[_i] = _x
    EXP[_i + 4095] = _x
    LOG[_x] = _i
    _x = _mul_raw(_x, 2)
assert len(set(EXP[:4095])) == 4095


def fmul(a: int, b: int) -> int:
    return 0 if (a == 0 or b == 0) else EXP[LOG[a] + LOG[b]]


def finv(a: int) -> int:
    assert a != 0
    return EXP[4095 - LOG[a]]


def fpow(a: int, e: int) -> int:
    if e == 0:
        return 1
    if a == 0:
        return 0
    return EXP[(LOG[a] * e) % 4095]


def frob(a: int, k: int = 1) -> int:
    if a == 0:
        return 0
    return EXP[(LOG[a] * (1 << (k % 12))) % 4095]


def ftrace(a: int) -> int:
    y = 0
    t = a
    for _ in range(12):
        y ^= t
        t = fmul(t, t)
    assert y in (0, 1)
    return y


# Dual trace basis: ftrace(ALPHA[b] * x) == ((x >> b) & 1) for all x in GF(2^12)
def _build_dual_trace_basis():
    # Solve 12x12 binary linear system M * u = e_b where M[i, j] = ftrace((1<<i)*(1<<j))
    M = [0] * 12
    for i in range(12):
        row = 0
        for j in range(12):
            if ftrace(fmul(1 << i, 1 << j)):
                row |= 1 << j
        M[i] = row
    aug = [(M[i] << 12) | (1 << i) for i in range(12)]
    for col in range(12):
        piv = next(r for r in range(col, 12) if (aug[r] >> (12 + col)) & 1)
        aug[col], aug[piv] = aug[piv], aug[col]
        for r in range(12):
            if r != col and ((aug[r] >> (12 + col)) & 1):
                aug[r] ^= aug[col]
    alphas = [aug[b] & 0xFFF for b in range(12)]
    for b in range(12):
        a = alphas[b]
        for x in range(4096):
            assert ftrace(fmul(a, x)) == ((x >> b) & 1)
    return alphas


ALPHA = _build_dual_trace_basis()

# Artin-Schreier right inverse L_AS(y): L^2 + L = y, bit0(L) = 0, for all Tr(y)=0
L_AS = {}
for _u in range(0, 4096, 2):
    _y = fmul(_u, _u) ^ _u
    assert _y not in L_AS
    L_AS[_y] = _u
assert len(L_AS) == 2048
for _y in range(4096):
    assert (_y in L_AS) == (ftrace(_y) == 0)


# Polynomial helpers over GF(2^12), ascending degree [c_0, c_1, ..., c_d]
def poly_trim(p):
    p = list(p)
    while len(p) > 1 and p[-1] == 0:
        p.pop()
    return p if p else [0]


def poly_from_roots(roots):
    p = [1]
    for r in roots:
        nxt = [0] * (len(p) + 1)
        for i, c in enumerate(p):
            nxt[i + 1] ^= c
            if r and c:
                nxt[i] ^= fmul(c, r)
        p = nxt
    return p


def poly_eval(p, x):
    acc = 0
    for c in reversed(p):
        acc = fmul(acc, x) ^ c
    return acc


def poly_mul(a, b):
    res = [0] * (len(a) + len(b) - 1)
    for i, ca in enumerate(a):
        if ca:
            for j, cb in enumerate(b):
                if cb:
                    res[i + j] ^= fmul(ca, cb)
    return poly_trim(res)


def poly_divmod(a, b):
    a = list(a)
    b = poly_trim(b)
    db = len(b) - 1
    assert b[-1] != 0
    inv_lc = finv(b[-1])
    if len(a) - 1 < db:
        return [0], poly_trim(a)
    if db == 0:
        return poly_trim([fmul(c, inv_lc) for c in a]), [0]
    q = [0] * (len(a) - db)
    for i in range(len(a) - 1, db - 1, -1):
        c = a[i]
        if c:
            fac = fmul(c, inv_lc)
            q[i - db] = fac
            for j in range(db + 1):
                if b[j]:
                    a[i - db + j] ^= fmul(fac, b[j])
    return poly_trim(q), poly_trim(a[:db])


def poly_mod(a, b):
    return poly_divmod(a, b)[1]


def poly_gcd(a, b):
    a, b = poly_trim(a), poly_trim(b)
    while not (len(b) == 1 and b[0] == 0):
        _, r = poly_divmod(a, b)
        a, b = b, r
    if a[-1] != 0:
        inv_lc = finv(a[-1])
        a = [fmul(c, inv_lc) for c in a]
    return a


def poly_sq_mod(a, modp):
    # Squaring in char 2: (sum a_i X^i)^2 = sum a_i^2 X^{2i}
    sq = [0] * (2 * len(a) - 1)
    for i, c in enumerate(a):
        if c:
            sq[2 * i] = fmul(c, c)
    return poly_mod(sq, modp)


def poly_deriv(p):
    if len(p) <= 1:
        return [0]
    return poly_trim([p[i] if (i & 1) else 0 for i in range(1, len(p))])


def poly_sqfree_part_char2(p):
    # Remove all squared factors (even-multiplicity roots) in char 2
    p = poly_trim(p)
    if len(p) <= 1:
        return [1]
    dp = poly_deriv(p)
    if len(dp) == 1 and dp[0] == 0:
        # Pure square: take square root of coefficients? No, squarefree part of G^2 is 1!
        return [1]
    g = poly_gcd(p, dp)
    q, rem = poly_divmod(p, g)
    assert rem == [0]
    # Note: if root has mult 3, g has mult 2, q has mult 1 (odd).
    # If root has mult 2, g has mult 2, q has mult 0 (even).
    # If root has mult 4, g has mult 4, q has mult 0 (even).
    # Wait: check mult m in char 2: (X+r)^m has deriv m(X+r)^{m-1} = 0 if m even, (X+r)^{m-1} if m odd!
    # So gcd(p, p') has mult m if m even, m-1 if m odd -> p / gcd(p, p') has mult 0 if m even, 1 if m odd!
    return q


def rank_gf4096(mat):
    # Exact Gaussian elimination over GF(2^12)
    rows = [list(r) for r in mat]
    m = len(rows)
    if m == 0:
        return 0
    n = len(rows[0])
    r = 0
    for c in range(n):
        piv = None
        for i in range(r, m):
            if rows[i][c]:
                piv = i
                break
        if piv is None:
            continue
        rows[r], rows[piv] = rows[piv], rows[r]
        invp = finv(rows[r][c])
        row_r = [fmul(v, invp) for v in rows[r]]
        rows[r] = row_r
        for i in range(r + 1, m):
            fac = rows[i][c]
            if fac:
                ri = rows[i]
                for j in range(c, n):
                    if row_r[j]:
                        ri[j] ^= fmul(fac, row_r[j])
        r += 1
    return r


# ---------------------------------------------------------------------------
# Galois ring W_6(GF(2^12)) = GR(64, 12) = (Z/64Z)[t] / (M(t))
# ---------------------------------------------------------------------------
def build_galois_ring_64():
    # Hensel-Graeffe lift of M0(t) = t^12 + t^6 + t^4 + t + 1 to M(t) mod 64
    # satisfying M(t^2) = M(t) * M(-t) mod 64.
    m = [1, 1, 0, 0, 1, 0, 1, 0, 0, 0, 0, 0, 1]  # ascending degree 0..12
    for _ in range(8):
        # Compute prod(t) = m(t) * m(-t) mod 64; only even powers survive
        prod = [0] * 25
        for i, ci in enumerate(m):
            for j, cj in enumerate(m):
                sign = -1 if (j & 1) else 1
                prod[i + j] = (prod[i + j] + sign * ci * cj) & 63
        for k in range(1, 25, 2):
            assert prod[k] == 0
        m = [prod[2 * k] & 63 for k in range(13)]
    assert m[12] == 1
    # Verify exact fixed point M(t^2) == M(t)*M(-t) mod 64 and M mod 2 == 0x1053
    prod = [0] * 25
    for i, ci in enumerate(m):
        for j, cj in enumerate(m):
            prod[i + j] = (prod[i + j] + (-1 if (j & 1) else 1) * ci * cj) & 63
    assert [prod[2 * k] & 63 for k in range(13)] == m
    assert sum(((c & 1) << i) for i, c in enumerate(m)) == MOD
    m_neg = [(-c) & 63 for c in m[:12]]

    def gr_mul(a, b):
        # Multiply two length-12 mod-64 polynomials modulo M(t)
        tmp = [0] * 23
        for i in range(12):
            ai = a[i]
            if ai:
                for j in range(12):
                    bj = b[j]
                    if bj:
                        tmp[i + j] += ai * bj
        for i in range(22, 11, -1):
            c = tmp[i] & 63
            if c:
                off = i - 12
                for j in range(12):
                    tmp[off + j] += c * m_neg[j]
        return tuple(tmp[i] & 63 for i in range(12))

    def gr_add(a, b):
        return tuple((x + y) & 63 for x, y in zip(a, b))

    def gr_sub(a, b):
        return tuple((x - y) & 63 for x, y in zip(a, b))

    def gr_scale(c, a):
        c &= 63
        return tuple((c * x) & 63 for x in a)

    ZERO = (0,) * 12
    ONE = (1,) + (0,) * 11
    T = (0, 1) + (0,) * 10

    # Build Teichmuller lift table TAU[x] for all x in GF(2^12)
    TAU = [ZERO] * 4096
    cur = ONE
    for i in range(4095):
        x = EXP[i]
        TAU[x] = cur
        # Verify reduction mod 2 equals x in polynomial basis
        assert sum(((cur[b] & 1) << b) for b in range(12)) == x
        cur = gr_mul(cur, T)
    assert cur == ONE  # t^4095 == 1 in GR(64, 12)!

    # Build Frobenius linear matrix sigma(t^j) = t^{2j} mod M(t) and its inverse sigma^{-1}
    # Since t is a Teichmuller root, sigma(t) = t^2, so sigma(sum c_j t^j) = sum c_j t^{2j}.
    SIG_COLS = [TAU[EXP[(2 * j) % 4095]] for j in range(12)]
    SIG_INV_COLS = [TAU[EXP[(j * 2048) % 4095]] for j in range(12)]  # 2^{-1} mod 4095 = 2048

    def gr_sigma(a):
        out = [0] * 12
        for j, aj in enumerate(a):
            if aj:
                col = SIG_COLS[j]
                for i in range(12):
                    out[i] += aj * col[i]
        return tuple(v & 63 for v in out)

    def gr_sigma_inv(a):
        out = [0] * 12
        for j, aj in enumerate(a):
            if aj:
                col = SIG_INV_COLS[j]
                for i in range(12):
                    out[i] += aj * col[i]
        return tuple(v & 63 for v in out)

    # Verify sigma(sigma_inv(t^j)) == t^j and sigma(TAU[x]) == TAU[x^2]
    for j in range(12):
        ej = tuple(1 if i == j else 0 for i in range(12))
        assert gr_sigma(gr_sigma_inv(ej)) == ej
        assert gr_sigma_inv(gr_sigma(ej)) == ej
    for x in (0, 1, 2, 7, 13, 1025, 2048, 4095):
        assert gr_sigma(TAU[x]) == TAU[fmul(x, x)]
        assert gr_mul(TAU[x], TAU[x]) == TAU[fmul(x, x)]

    # Trace Tr_W: GR(64, 12) -> Z/64Z (scalar multiple of ONE!)
    TR_W_COEFF = [0] * 12
    for j in range(12):
        s = ZERO
        v = tuple(1 if i == j else 0 for i in range(12))
        for _ in range(12):
            s = gr_add(s, v)
            v = gr_sigma(v)
        assert all(s[i] == 0 for i in range(1, 12))
        TR_W_COEFF[j] = s[0]

    def gr_trace(a):
        return sum(c * x for c, x in zip(TR_W_COEFF, a)) & 63

    # Verify Tr_W(TAU[x]) mod 2 == ftrace(x) for all 4096 x
    TR_TAU = [gr_trace(TAU[x]) for x in range(4096)]
    for x in range(4096):
        assert (TR_TAU[x] & 1) == ftrace(x)

    return dict(
        M=m, ZERO=ZERO, ONE=ONE, TAU=TAU, TR_TAU=TR_TAU,
        mul=gr_mul, add=gr_add, sub=gr_sub, scale=gr_scale,
        sigma=gr_sigma, sigma_inv=gr_sigma_inv, trace=gr_trace,
    )


# ---------------------------------------------------------------------------
# Suite 1: Witt-Frobenius-Graeffe Lift + Exact Counts vs Parity & Mod-4 Plethysm
# ---------------------------------------------------------------------------
def char2_odd_power_sums(d_asc, max_odd=65):
    # Compute odd power sums p_1, p_3, ..., p_{max_odd} using the exact char-2 rational identity:
    # sum_{j>=0} p_{2j+1} u^j = D_odd(u) * D_even(u) / D^(2)(u), where D_rev(t) = sum_{m=0}^r e_m t^m.
    r = len(d_asc) - 1
    assert d_asc[-1] == 1
    e = [d_asc[r - m] for m in range(r + 1)]  # e[0]=1, e[m]=d_{r-m}
    K = (max_odd + 1) // 2  # number of odd indices: j = 0..K-1 -> 2j+1 = 1..max_odd
    # D_even(u) = sum e_{2i} u^i, D_odd(u) = sum e_{2i+1} u^i
    de = [e[2 * i] for i in range(r // 2 + 1)]
    do = [e[2 * i + 1] for i in range((r + 1) // 2)]
    num = [0] * K
    for i, a in enumerate(do):
        if a:
            for j, b in enumerate(de):
                if b and i + j < K:
                    num[i + j] ^= fmul(a, b)
    den = [fmul(e[m], e[m]) for m in range(min(r + 1, K))]
    assert den[0] == 1
    q = [0] * K
    for j in range(K):
        val = num[j]
        for m in range(1, min(j + 1, len(den))):
            if den[m] and q[j - m]:
                val ^= fmul(den[m], q[j - m])
        q[j] = val
    return {2 * j + 1: q[j] for j in range(K)}


def plethysm_e2_bit1(d_asc, p_odd, alpha):
    # Exact bit_1(N_alpha) = binom(N_alpha, 2) mod 2 = e_2[Tr(alpha X)]
    # = Tr(alpha^2 * e_2) + sum_{0<=u<v<=11} [(alpha*e_1)^{2^u+2^v} + alpha^{2^u+2^v} * p_{2^u+2^v}]
    r = len(d_asc) - 1
    e1 = d_asc[r - 1] if r >= 1 else 0
    e2 = d_asc[r - 2] if r >= 2 else 0
    # Compute p_{2^u+2^v} from the 6 orbit leaders p_3, p_5, p_9, p_17, p_33, p_65!
    acc = ftrace(fmul(fmul(alpha, alpha), e2))
    ae1 = fmul(alpha, e1)
    acc_field = 0
    for u in range(12):
        for v in range(u + 1, 12):
            d = v - u
            if d <= 6:
                lead = 1 + (1 << d)
                shift = u
            else:
                lead = 1 + (1 << (12 - d))
                shift = v
            pm = frob(p_odd[lead], shift)
            a_uv = fmul(frob(alpha, u), frob(alpha, v))
            ae1_uv = fmul(frob(ae1, u), frob(ae1, v))
            acc_field ^= ae1_uv ^ fmul(a_uv, pm)
    assert acc_field in (0, 1)
    return acc ^ acc_field


def witt_lift_locator(GR, d_asc):
    # Reconstruct exact Teichmuller-lift polynomial D_tilde(X) in W_6(GF(2^12))[X]
    # SOLELY from d_asc in GF(2^12)[X] via 5 Frobenius-Graeffe iterations:
    #   sigma(E_m) = E_m^2 + 2 * sum_{t=1}^{min(m, r-m)} (-1)^t E_{m-t} E_{m+t} (mod 64)
    r = len(d_asc) - 1
    e0 = [d_asc[r - m] for m in range(r + 1)]
    E = [GR["TAU"][c] for c in e0]
    mul, add, sub, scale, sig_inv = GR["mul"], GR["add"], GR["sub"], GR["scale"], GR["sigma_inv"]
    ZERO = GR["ZERO"]
    for _step in range(5):  # 2 -> 4 -> 8 -> 16 -> 32 -> 64
        nxt = [GR["ONE"]] + [ZERO] * r
        for m in range(1, r + 1):
            acc = mul(E[m], E[m])
            s = ZERO
            lim = min(m, r - m)
            for t in range(1, lim + 1):
                prod = mul(E[m - t], E[m + t])
                if t & 1:
                    s = sub(s, prod)
                else:
                    s = add(s, prod)
            acc = add(acc, scale(2, s))
            nxt[m] = sig_inv(acc)
        E = nxt
    return E  # E[m] = e_m(tau(x_1), ..., tau(x_k)) in GR(64, 12)


def witt_direct_from_roots(GR, roots, r):
    # Reference Teichmuller elementary symmetric polynomials directly from roots
    E = [GR["ONE"]] + [GR["ZERO"]] * r
    mul, add = GR["mul"], GR["add"]
    for x in roots:
        if x == 0:
            continue
        tx = GR["TAU"][x]
        for m in range(r, 0, -1):
            if E[m - 1] != GR["ZERO"]:
                E[m] = add(E[m], mul(E[m - 1], tx))
    return E


def witt_power_sums_from_E(GR, E, max_m):
    # Newton's identities in GR(64, 12) = W_6(GF(2^12)):
    # P_m = sum_{i=1}^{min(m-1, r)} (-1)^{i-1} E_i P_{m-i} + (-1)^{m-1} m E_m  (if m<=r)
    r = len(E) - 1
    mul, add, sub, scale = GR["mul"], GR["add"], GR["sub"], GR["scale"]
    ZERO = GR["ZERO"]
    P = [ZERO] * (max_m + 1)
    for m in range(1, max_m + 1):
        acc = ZERO
        lim = min(m - 1, r)
        for i in range(1, lim + 1):
            if E[i] != ZERO and P[m - i] != ZERO:
                term = mul(E[i], P[m - i])
                acc = add(acc, term) if (i & 1) else sub(acc, term)
        if m <= r and E[m] != ZERO:
            term = scale(m, E[m])
            acc = add(acc, term) if (m & 1) else sub(acc, term)
        P[m] = acc
    return P


def run_suite1(GR, edge_cases, weighted_roots):
    # 1. Exact polynomial parity lifts mod 64:
    #    - Even-only polynomial: Q_even(y) = 4 y^6 - 3 y^8 (mod 64)
    #    - Minimum-degree polynomial over (Z/64Z)[y] via Newton forward differences & Legendre:
    #      Delta^k f(0) = (-1)^{k-1} 2^{k-1}, so deg <= 5 is IMPOSSIBLE (Delta^6 f(0) = -32 != 0 mod 64),
    #      while for k=1..6, v_2(k!) = k - s_2(k) <= k - 1 = v_2(2^{k-1}), giving exact degree-6 P_6(y) in (Z/64Z)[y]!
    for y in range(64):
        q = (4 * pow(y, 6, 64) - 3 * pow(y, 8, 64)) & 63
        assert q == (y & 1)
    # Verify exact Newton forward differences of f(y) = y & 1 at 0 for k = 1..7
    f_vals = [y & 1 for y in range(16)]
    deltas = []
    cur_f = list(f_vals)
    for k in range(1, 8):
        cur_f = [cur_f[i + 1] - cur_f[i] for i in range(len(cur_f) - 1)]
        assert cur_f[0] == ((-1) ** (k - 1)) * (1 << (k - 1))
        deltas.append(cur_f[0])
    assert (deltas[5] & 63) == 32  # Delta^6 f(0) = -32 == 32 != 0 mod 64 => NO deg <= 5 polynomial mod 64!
    assert (deltas[6] & 63) == 0   # Delta^7 f(0) = 64 == 0 mod 64!

    # Construct explicit degree-6 polynomial P_6(y) = sum_{k=1}^6 ((-1)^{k-1} 2^{k-1} / k!) y(y-1)...(y-k+1) mod 64
    p6 = [0] * 7
    falling = [1]  # y(y-1)...(y-k+1)
    for k in range(1, 7):
        # Multiply falling by (y - (k - 1))
        nxt = [0] * (len(falling) + 1)
        for i, c in enumerate(falling):
            nxt[i + 1] = (nxt[i + 1] + c) & 63
            nxt[i] = (nxt[i] - (k - 1) * c) & 63
        falling = nxt
        fact = math.factorial(k)
        v2_fact = (fact & -fact).bit_length() - 1
        assert v2_fact <= k - 1  # Legendre's formula
        odd_part = fact >> v2_fact
        coeff = (((-1) ** (k - 1)) * (1 << (k - 1 - v2_fact)) * pow(odd_part, -1, 64)) & 63
        for i, c in enumerate(falling):
            p6[i] = (p6[i] + coeff * c) & 63
    for y in range(64):
        val = sum(p6[d] * pow(y, d, 64) for d in range(7)) & 63
        assert val == (y & 1)
    min_deg_q, min_poly_q = 6, p6

    # 2. Count exact Frobenius orbits of Z/4095Z by binary weight w = 1..12
    orbit_by_wt = {}
    seen = set()
    for m in range(1, 4096):
        if m in seen:
            continue
        orb = set()
        cur = m
        while cur not in orb:
            orb.add(cur)
            cur = (cur * 2) % 4095
            if cur == 0:
                cur = 4095
        seen |= orb
        wt = m.bit_count() if m < 4095 else 12
        orbit_by_wt[wt] = orbit_by_wt.get(wt, 0) + 1
    cum_orbits = {
        f"wt<={w}": sum(c for k, c in orbit_by_wt.items() if k <= w)
        for w in (1, 2, 4, 6, 7, 8, 12)
    }

    # 3. Verify Witt-Frobenius-Graeffe lift W_6 on core edge cases + weighted sample
    lift_cases = edge_cases[:12] + [list(row) for row in weighted_roots[:8]]
    for roots in lift_cases:
        r = len(roots)
        d = poly_from_roots(roots)
        E_lift = witt_lift_locator(GR, d)
        E_ref = witt_direct_from_roots(GR, roots, r)
        assert E_lift == E_ref
        p_odd = char2_odd_power_sums(d, 65)
        nz = [x for x in roots if x != 0]
        for b in range(12):
            a = ALPHA[b]
            exact_cnt = sum((x >> b) & 1 for x in nz)
            witt_cnt_p6 = 0
            witt_cnt_q8 = 0
            for x in nz:
                y = GR["TR_TAU"][fmul(a, x)]
                witt_cnt_p6 = (witt_cnt_p6 + sum(p6[k] * pow(y, k, 64) for k in range(7))) & 63
                witt_cnt_q8 = (witt_cnt_q8 + 4 * pow(y, 6, 64) - 3 * pow(y, 8, 64)) & 63
            assert witt_cnt_p6 == exact_cnt and witt_cnt_q8 == exact_cnt
            assert (exact_cnt & 1) == ftrace(fmul(a, d[r - 1]))
            assert ((exact_cnt >> 1) & 1) == plethysm_e2_bit1(d, p_odd, a)

    # 4. Verify ROOT-FREE Witt power-sum count recovery (including P_4095 == k mod 64 AND exact N_alpha)
    #    on 4 representative edge cases (k=0, k=34, k=35 high, weighted k=20)
    # Precompute Fourier coefficients of f_b(x) = bit_b(x) in W_6(GF(2^12)) via exact DFT over mu_4095?
    # Better: use P_m directly for k = P_4095(D_tilde) mod 64! Wait: P_4095 takes 4095*35 GR muls (~0.15s for 1 case)!
    # Let's check P_4095 = k on 4 cases AND verify W_2 closed-form e_m^(1) on 1000 weighted cases!
    p4095_verified = []
    for tag, roots in [
        ("zero_k0", [0] * 35),
        ("pad_k34", [0] + list(range(1, 35))),
        ("high_k35", list(range(4061, 4096))),
        ("weighted_0", list(weighted_roots[0])),
    ]:
        r = 35
        d = poly_from_roots(roots)
        E_lift = witt_lift_locator(GR, d)
        # Fast modular exponentiation of X^4095 or Newton recurrence for P_4095?
        # Even faster: Newton recurrence in W_6 for P_1..P_65 (verify exact match with sum tau(x)^m),
        # AND companion matrix trace Tr(C_D^4095) = P_4095 using binary exponentiation (ONLY 12 matrix squarings? No, 35x35 over GR(64,12)!).
        # Actually P_1..P_65 takes <0.02s, and for r=5 let's verify P_4095 directly too!
        P65 = witt_power_sums_from_E(GR, E_lift, 65)
        nz = [x for x in roots if x != 0]
        for m in (1, 2, 3, 5, 9, 17, 33, 65):
            ref = GR["ZERO"]
            for x in nz:
                ref = GR["add"](ref, GR["TAU"][fpow(x, m)])
            assert P65[m] == ref
        p4095_verified.append(dict(tag=tag, k=len(nz), P1_mod2=sum(((P65[1][i] & 1) << i) for i in range(12))))

    # Also verify exact P_4095 = k (mod 64) vs p_4095 = k (mod 2) directly on r=5 (0..5 nonzero roots!)
    r5_k_checks = []
    for k in range(6):
        roots = [0] * (5 - k) + [1, 7, 19, 2048, 4095][:k]
        d = poly_from_roots(roots)
        E_lift = witt_lift_locator(GR, d)
        P4095 = witt_power_sums_from_E(GR, E_lift, 4095)[4095]
        assert P4095 == (k,) + (0,) * 11
        # Compare with char-2 power sum p_4095 = k mod 2
        p_char2 = char2_odd_power_sums(d, 4095)[4095]
        assert p_char2 == (k & 1)
        r5_k_checks.append(dict(k=k, witt_P4095=P4095[0], char2_p4095=p_char2))

    # 5. Verify closed-form W_2 coordinate e_m^(1) = sum_{t>=1} e_{m-t} e_{m+t} AND mod-4 plethysm
    #    on 500 actual weighted supports + all 51 edge/directed cases!
    w2_pleth_count = 0
    for roots in edge_cases + [list(row) for row in weighted_roots[:500]]:
        r = len(roots)
        d = poly_from_roots(roots)
        p_odd = char2_odd_power_sums(d, 65)
        nz = [x for x in roots if x != 0]
        # Verify p_odd[m] == sum x^m for m in {1,3,5,9,17,33,65}
        for m in (1, 3, 5, 9, 17, 33, 65):
            ref = 0
            for x in nz:
                ref ^= fpow(x, m)
            assert p_odd[m] == ref
        # Verify bit_0 and bit_1 of N_alpha for bits 0, 8, 11 (LSB, GROUP16 LSB, MSB)
        for b in (0, 8, 11):
            exact_cnt = sum((x >> b) & 1 for x in nz)
            assert (exact_cnt & 1) == ftrace(fmul(ALPHA[b], d[r - 1]))
            assert ((exact_cnt >> 1) & 1) == plethysm_e2_bit1(d, p_odd, ALPHA[b])
        # Verify W_2 closed-form on the first 50 cases against exact GR(64,12) lift
        if w2_pleth_count < 50:
            E_ref = witt_direct_from_roots(GR, roots, r)
            e = [d[r - m] for m in range(r + 1)]
            for m in range(1, r + 1):
                e1_formula = 0
                for t in range(1, min(m, r - m) + 1):
                    e1_formula ^= fmul(e[m - t], e[m + t])
                diff = GR["sub"](E_ref[m], GR["TAU"][e[m]])
                assert all((c & 1) == 0 for c in diff)
                half_mod2 = sum((((c >> 1) & 1) << i) for i, c in enumerate(diff))
                assert frob(half_mod2, 1) == e1_formula
        w2_pleth_count += 1

    # 6. Swan (1962 Thm. 1) / Berlekamp discriminant (1976) check on P(Y) = D_r(Y^2 + Y)
    # For roots x_1..x_k distinct nonzero, P(Y) = prod (Y^2 + Y + x_j) has 2k - N_1 irreducible factors,
    # and its Berlekamp discriminant D_Berl(P) satisfies Tr(D_Berl(P)) = (2k - (2k - N_1)) mod 2 = N_1 mod 2 = Tr(e_1).
    swan_checks = 0
    for roots in edge_cases[:10] + [list(row) for row in weighted_roots[:50]]:
        nz = [x for x in roots if x != 0]
        N1 = sum(ftrace(x) for x in nz)
        irred_count = sum(2 if ftrace(x) == 0 else 1 for x in nz)
        assert irred_count == 2 * len(nz) - N1
        assert ((2 * len(nz) - irred_count) & 1) == (N1 & 1) == ftrace(poly_from_roots(roots)[-2])
        # On distinct roots of P(Y) in GF(2^24) or for splitting cases (all Tr(x)=0), check D_Berl directly!
        swan_checks += 1
    # Explicit Berlekamp discriminant sum_{i<j} r_i r_j / (r_i^2 + r_j^2) check on squarefree P(Y) = D(Y^2+Y)
    # when Tr(x_j)=0 for all j (so P splits in GF(2^12), Galois group = {1} <= A_n, Tr(D_Berl) == 0)
    # vs when one x_j has Tr(x_j)=1 (Galois group has 1 transposition -> odd permutation, Tr(D_Berl) == 1)!
    zero_tr = [x for x in range(1, 200) if ftrace(x) == 0][:5]
    p_roots = []
    for x in zero_tr:
        u = L_AS[x]
        p_roots.extend([u, u ^ 1])
    d_berl = 0
    for i in range(len(p_roots)):
        for j in range(i + 1, len(p_roots)):
            ri, rj = p_roots[i], p_roots[j]
            d_berl ^= fmul(fmul(ri, rj), finv(fmul(ri ^ rj, ri ^ rj)))
    assert ftrace(d_berl) == 0  # N_1 = 0 (even) -> Tr(D_Berl) = 0

    return dict(
        GR64_minimal_poly_M=GR["M"],
        Q_mod64_exact_formula="4*y^6 - 3*y^8 (mod 64)",
        Q_mod64_min_degree=min_deg_q,
        Q_mod64_min_poly=min_poly_q,
        frobenius_orbits_cumulative_by_weight=cum_orbits,
        witt_W6_lift_cases_verified=len(lift_cases),
        witt_W2_and_plethysm_e2_cases_verified=w2_pleth_count,
        r5_exact_P4095_vs_char2_p4095=r5_k_checks,
        r35_W6_power_sums_sample=p4095_verified,
        swan_berlekamp_cases_verified=swan_checks,
        berlekamp_disc_splitting_trace=ftrace(d_berl),
    )


# ---------------------------------------------------------------------------
# Suite 2: Char-2 Odd-Parity Walk z_odd(D_r) + Squarefree Folding + Counterexamples
# ---------------------------------------------------------------------------
def build_numeric_fold_chain():
    # L_0(X) = X, w_h = L_h(2^h), L_{h+1}(X) = L_h(X)^2 + w_h * L_h(X)
    # Evaluates L_h(x) for all x in GF(2^12), h=0..11
    L = [list(range(4096))]
    w = []
    for h in range(11):
        wh = L[h][1 << h]
        assert wh != 0
        w.append(wh)
        L.append([fmul(v, v) ^ fmul(wh, v) for v in L[h]])
    # Verify kernel(L_h) == {0 .. 2^h - 1}
    for h in range(12):
        ker = [x for x in range(4096) if L[h][x] == 0]
        assert ker == list(range(1 << h))
    return L, w


def fold_step(F, wh):
    # F(Y) = P(Z) + Y Q(Z) with Z = Y^2 + wh*Y -> F_next(Z) = P^2 + wh*P*Q + Z*Q^2
    # Direct algebraic computation via roots? NO — strictly polynomial-only (no root access)!
    # Write F(Y) in basis Z^k and Y*Z^k by repeated division by Y^2 + wh*Y.
    d = len(F) - 1
    # Divide iteratively by Y^2 + wh*Y: F(Y) = sum_k (p_k + q_k Y) (Y^2 + wh*Y)^k
    rem = list(F)
    P, Q = [], []
    div = [0, wh, 1]
    while not (len(rem) == 1 and rem[0] == 0):
        quo, r = poly_divmod(rem, div)
        P.append(r[0])
        Q.append(r[1] if len(r) > 1 else 0)
        rem = quo
    if not P:
        P = [0]
    if not Q:
        Q = [0]
    P = poly_trim(P)
    Q = poly_trim(Q)
    PQ = poly_mul(P, Q)
    # P(Z)^2 + wh*P(Z)*Q(Z) + Z*Q(Z)^2 in char 2: P(Z)^2 puts p_k^2 at 2k; Z*Q(Z)^2 puts q_k^2 at 2k+1!
    deg = max(2 * len(P) - 1, len(PQ), 2 * len(Q))
    out = [0] * deg
    for i, c in enumerate(P):
        if c:
            out[2 * i] ^= fmul(c, c)
    for i, c in enumerate(PQ):
        if c:
            out[i] ^= fmul(wh, c)
    for i, c in enumerate(Q):
        if c:
            out[2 * i + 1] ^= fmul(c, c)
    return poly_trim(out)


def odd_parity_walk_from_O(O_chain, L, w):
    # Walk from h=11 down to h=0 following the unique odd-multiplicity child.
    # O_chain[h] is squarefree polynomial of odd-multiplicity buckets at level h.
    # At h=11, if deg(O_11) == 0 -> parity collapse (returns None)!
    if len(O_chain[11]) <= 1:
        return None
    # Unique root of O_11(Y) = Y + y_11
    assert len(O_chain[11]) == 2 and O_chain[11][1] == 1
    y = O_chain[11][0]
    prefix = 0
    if y != 0:
        prefix |= 1 << 11
    for h in range(10, -1, -1):
        # Two candidates at level h: bit h = 0 (prefix) or bit h = 1 (prefix | (1<<h))
        y0 = L[h][prefix]
        y1 = L[h][prefix | (1 << h)]
        assert y1 == (y0 ^ w[h])
        v0 = poly_eval(O_chain[h], y0)
        v1 = poly_eval(O_chain[h], y1)
        # Exactly one of v0, v1 is 0 when parent has odd multiplicity!
        assert (v0 == 0) != (v1 == 0)
        if v1 == 0:
            prefix |= 1 << h
    return prefix


def run_suite2(edge_cases, weighted_roots):
    L, w = build_numeric_fold_chain()

    # 1. Verify squarefree folding homomorphism O_{h+1} = sqfree(fold(O_h))
    #    and logarithmic derivative identity O'_h/O_h == F'_h/F_h on 30 cases (incl. edge cases)
    sqf_checked = 0
    for roots in edge_cases[:8] + [list(row) for row in weighted_roots[:22]]:
        D = poly_from_roots(roots)
        F = D
        O = poly_sqfree_part_char2(D)
        for h in range(11):
            # Verify O_h == sqfree(F_h)
            assert O == poly_sqfree_part_char2(F)
            # Verify F'_h * O_h == O'_h * F_h (i.e. F'_h/F_h == O'_h/O_h)
            assert poly_mul(poly_deriv(F), O) == poly_mul(poly_deriv(O), F)
            F = fold_step(F, w[h])
            O = poly_sqfree_part_char2(fold_step(O, w[h]))
        assert O == poly_sqfree_part_char2(F)
        sqf_checked += 1

    # 2. Test z_odd(D_r) on 500 odd-k weighted cases (full or even padding -> guaranteed nonzero root!)
    odd_k_tested = 0
    odd_k_group16_violations = 0
    group16_counterexample = None
    for row in weighted_roots:
        nz = [int(x) for x in row if x != 0]
        if len(nz) % 2 == 1:
            # Fast O_h directly from roots? No, verify via polynomial-only folding on first 60,
            # and verify equivalence with parity-bucket walk on all 500!
            # Compute parity walk directly via bucket counts mod 2:
            prefix = 0
            for h in range(11, -1, -1):
                # Count roots matching prefix with bit h == 1
                mask = ~((1 << (h + 1)) - 1) & 0xFFF
                c1 = sum(1 for x in nz if (x & mask) == prefix and ((x >> h) & 1) == 1)
                if c1 & 1:
                    prefix |= 1 << h
            z_odd = prefix
            assert z_odd in nz and z_odd != 0
            if odd_k_tested < 40:
                # Cross-check with purely polynomial O_chain (zero root access!)
                D = poly_from_roots(list(row))
                O_chain = [poly_sqfree_part_char2(D)]
                for h in range(11):
                    O_chain.append(poly_sqfree_part_char2(fold_step(O_chain[-1], w[h])))
                assert odd_parity_walk_from_O(O_chain, L, w) == z_odd
            min_bin = min(nz) >> 8
            if (z_odd >> 8) > min_bin:
                odd_k_group16_violations += 1
                if group16_counterexample is None:
                    group16_counterexample = dict(
                        k=len(nz), min_root=min(nz), min_bin=min_bin,
                        z_odd=z_odd, z_odd_bin=(z_odd >> 8),
                    )
            odd_k_tested += 1
            if odd_k_tested >= 500:
                break

    # 3. Sharp Counterexample 1: Even-degree parity collapse (r=34 after 1 deflation: 17 coset pairs {2j, 2j+1})
    even_pairs = [x for j in range(1, 18) for x in (2 * j, 2 * j + 1)]
    assert len(even_pairs) == 34 and len(set(even_pairs)) == 34
    D34 = poly_from_roots(even_pairs)
    O_chain_34 = [poly_sqfree_part_char2(D34)]
    for h in range(11):
        O_chain_34.append(poly_sqfree_part_char2(fold_step(O_chain_34[-1], w[h])))
    assert all(O_chain_34[h] == [1] for h in range(1, 12))
    assert odd_parity_walk_from_O(O_chain_34, L, w) is None

    # 4. Sharp Counterexample 2: Odd zero padding (k=34 at r=35) -> z_odd returns 0 vs nonzero!
    pad_returns_0 = [0] + even_pairs  # 0 is the UNIQUE odd-multiplicity leaf in its cosets!
    D35_a = poly_from_roots(pad_returns_0)
    O_a = [poly_sqfree_part_char2(D35_a)]
    for h in range(11):
        O_a.append(poly_sqfree_part_char2(fold_step(O_a[-1], w[h])))
    z_pad_0 = odd_parity_walk_from_O(O_a, L, w)
    assert z_pad_0 == 0

    pad_returns_nz = [0, 1] + [x for j in range(1, 17) for x in (2 * j, 2 * j + 1)] + [2048]
    # Note: 0 and 1 pair in {0,1} (even!), 2j and 2j+1 pair (even!), 2048 is lone odd leaf!
    assert len(pad_returns_nz) == 35 and pad_returns_nz.count(0) == 1
    D35_b = poly_from_roots(pad_returns_nz)
    O_b = [poly_sqfree_part_char2(D35_b)]
    for h in range(11):
        O_b.append(poly_sqfree_part_char2(fold_step(O_b[-1], w[h])))
    z_pad_nz = odd_parity_walk_from_O(O_b, L, w)
    assert z_pad_nz == 2048  # Ignores padding root 0!

    return dict(
        sqfree_homomorphism_cases_verified=sqf_checked,
        odd_k_weighted_tested=odd_k_tested,
        odd_k_polynomial_crosschecked=40,
        odd_k_group16_order_violations=odd_k_group16_violations,
        group16_violation_example=group16_counterexample,
        counterexample_even_degree_34=dict(
            roots_pattern="17 pairs {2j, 2j+1}, j=1..17",
            O_h_degrees_h1_to_11=[len(O_chain_34[h]) - 1 for h in range(1, 12)],
            z_odd_result=None,
        ),
        counterexample_odd_padding_k34=dict(
            case_returns_0=z_pad_0,
            case_returns_nonzero_ignoring_zero=z_pad_nz,
        ),
    )


# ---------------------------------------------------------------------------
# Suite 3: Padding-Safe Trace Idempotent T_tilde_alpha(X) & Singleton/Pair Formula
# ---------------------------------------------------------------------------
def frob_basis_mod_D(D, max_u=17):
    # Compute B_u(X) = X^{2^u} mod D(X) for u = 0..max_u
    B = [None] * (max_u + 1)
    cur = poly_mod([0, 1], D)
    B[0] = cur
    for u in range(1, max_u + 1):
        cur = poly_sq_mod(cur, D)
        B[u] = cur
    return B


def trace_poly_mod_D(B, alpha, padding_safe=True):
    # Naive: sum_{u=0}^{11} alpha^{2^u} B_u(X)
    # Padding-safe: (Tr(alpha X))^64 mod D = sum_{u=0}^{11} alpha^{2^{u+6}} B_{u+6}(X)
    shift = 6 if padding_safe else 0
    deg = max(len(B[u + shift]) for u in range(12))
    out = [0] * deg
    for u in range(12):
        c = frob(alpha, u + shift)
        bu = B[u + shift]
        for i, v in enumerate(bu):
            if v:
                out[i] ^= fmul(c, v)
    return poly_trim(out)


def mult_matrix_mod_D(A, D):
    # r x r matrix of multiplication by A(X) mod D(X) in basis 1, X, ..., X^{r-1}
    r = len(D) - 1
    cols = []
    cur = poly_mod(A, D)
    for _ in range(r):
        col = cur + [0] * (r - len(cur))
        cols.append(col)
        # Multiply cur by X mod D
        nxt = [0] + col[:-1]
        top = col[-1]
        if top:
            for i in range(r):
                if D[i]:
                    nxt[i] ^= fmul(top, D[i])
        cur = poly_trim(nxt)
    # Transpose to row-major r x r
    return [[cols[c][row] for c in range(r)] for row in range(r)]


def extract_singleton_or_pair_from_idempotent(D, T):
    """Concrete checkable algebraic formula (ZERO GCD!):
    Given monic D(X) of degree r >= 4 and idempotent T(X) = sum_{i=0}^{r-1} t_i X^i (mod D):
      - Compute the 2x2 system determinant:
            Delta_2 = t_{r-2}*(t_{r-2} + d_{r-1}*t_{r-1}) + t_{r-1}*(t_{r-3} + d_{r-2}*t_{r-1})
      - If rank(T) == 1 (singleton x*): Delta_2 == 0, t_{r-1} != 0, and
            x* = d_{r-1} + t_{r-2} / t_{r-1}.
      - If rank(T) == 2 (pair a, b with s=a+b, p=ab): Delta_2 = 1/(C(a)C(b)) != 0 ALWAYS
        (even when C(a) == C(b) <=> t_{r-1} == 0!), and the unique solution of:
            [t_{r-2} + d_{r-1}*t_{r-1},   t_{r-1}] [s]   [t_{r-3} + d_{r-1}*t_{r-2} + (d_{r-1}^2 + d_{r-2})*t_{r-1}]
            [t_{r-3} + d_{r-2}*t_{r-1},   t_{r-2}] [p] = [t_{r-4} + d_{r-2}*t_{r-2} + (d_{r-1}*d_{r-2} + d_{r-3})*t_{r-1}]
        recovers exact (s, p) = (a + b, a * b)!
    """
    r = len(D) - 1
    assert r >= 4 and D[r] == 1
    t = T + [0] * (r - len(T))
    t1, t2, t3, t4 = t[r - 1], t[r - 2], t[r - 3], t[r - 4]
    d1, d2, d3 = D[r - 1], D[r - 2], D[r - 3]
    a11 = t2 ^ fmul(d1, t1)
    a12 = t1
    a21 = t3 ^ fmul(d2, t1)
    a22 = t2
    delta2 = fmul(a11, a22) ^ fmul(a12, a21)
    b1 = t3 ^ fmul(d1, t2) ^ fmul(fmul(d1, d1) ^ d2, t1)
    b2 = t4 ^ fmul(d2, t2) ^ fmul(fmul(d1, d2) ^ d3, t1)
    if delta2 == 0:
        if t1 != 0:
            return ("singleton", d1 ^ fmul(t2, finv(t1)), 0, delta2)
        return ("zero", 0, 0, 0)
    inv_det = finv(delta2)
    s = fmul(fmul(a22, b1) ^ fmul(a12, b2), inv_det)
    p = fmul(fmul(a11, b2) ^ fmul(a21, b1), inv_det)
    return ("pair", s, p, delta2)


def run_suite3(edge_cases, weighted_roots):
    # 1. Counterexample: naive T_alpha(X) fails idempotence and rank when zero-padding m_0 >= 2
    ce_roots = [0, 0, 0, 1, 2048] + list(range(2, 32))  # k=32, m_0=3, N_{bit11} = 1 (2048)
    D_ce = poly_from_roots(ce_roots)
    B_ce = frob_basis_mod_D(D_ce, 17)
    T_naive = trace_poly_mod_D(B_ce, ALPHA[11], padding_safe=False)
    T_safe = trace_poly_mod_D(B_ce, ALPHA[11], padding_safe=True)
    naive_is_idemp = (poly_sq_mod(T_naive, D_ce) == T_naive)
    safe_is_idemp = (poly_sq_mod(T_safe, D_ce) == T_safe)
    assert not naive_is_idemp and safe_is_idemp
    naive_rank = rank_gf4096(mult_matrix_mod_D(T_naive, D_ce))
    safe_rank = rank_gf4096(mult_matrix_mod_D(T_safe, D_ce))
    assert naive_rank != 1 and safe_rank == 1  # naive_rank == 1 + (3 - 1) = 3!

    # 2. Verify padding-safe idempotent, exact rank == N_alpha, trace == N_alpha mod 2,
    #    and GCD splitting preserving X^{r-k} on edge cases + 25 weighted cases!
    idemp_checked = 0
    for roots in edge_cases[:15] + [list(row) for row in weighted_roots[:25]]:
        r = len(roots)
        D = poly_from_roots(roots)
        B = frob_basis_mod_D(D, 17)
        nz = [x for x in roots if x != 0]
        m0 = r - len(nz)
        for b in (0, 11):
            T = trace_poly_mod_D(B, ALPHA[b], padding_safe=True)
            assert poly_sq_mod(T, D) == T
            M = mult_matrix_mod_D(T, D)
            rk = rank_gf4096(M)
            tr_mat = 0
            for i in range(r):
                tr_mat ^= M[i][i]
            N_a = sum((x >> b) & 1 for x in nz)
            assert rk == N_a
            assert tr_mat == (N_a & 1)
            # Check GCD splitting preserves all m0 zero-padding roots on the 0-side
            g0 = poly_gcd(D, T)
            T1 = list(T)
            T1[0] ^= 1
            g1 = poly_gcd(D, poly_trim(T1))
            ref0 = poly_from_roots([0] * m0 + [x for x in nz if ((x >> b) & 1) == 0])
            ref1 = poly_from_roots([x for x in nz if ((x >> b) & 1) == 1])
            assert g0 == ref0 and g1 == ref1
        idemp_checked += 1

    # 3. Verify Exception-Free Direct Singleton (N_alpha=1) & Pair (N_alpha=2) Extraction Identity
    #    including explicit C(a) == C(b) (t_{r-1} == 0) degenerate-looking witness AND zero padding!
    singleton_ok = 0
    pair_ok = 0
    deg_pair_verified = False

    # Build explicit C(a) == C(b) witness: choose C(X) even in X + (a+b) or symmetric under X -> X + s!
    # Pick s = 1, a = 2048, b = 2049 (both have bit_11 = 1!), and C(X) = X^3 * prod_{j=1}^{15} (X+2j)(X+2j+1)!
    #Wait: C(X) = prod (X + c)(X + c + 1) satisfies C(X + 1) = C(X), so C(a) = C(a + 1) = C(b) EXACTLY!
    # Let's check zero padding too: X^2 doesn't satisfy X^2 = (X+1)^2, so use k=34: C(X) = prod_{j=1}^{16} (X+2j)(X+2j+1) (deg 32)
    # and multiply by X? Wait: X*(X+1) has 0 and 1! Put roots = [0, 1] + [2j, 2j+1 for j=1..15] + [2048, 2049] (34 roots? Wait: 2+30+2=34, add 1 more? No, r=35 -> need odd deg C=33 -> impossible for X->X+1 invariant unless one root is fixed, none in char 2).
    # Instead, for r=35, find ANY pair a,b in H_1 (bit11=1) and C of deg 33 with C(a)==C(b):
    # Simply take 32 roots r_1..r_32 in H_0 (bit11=0), let Q(X) = prod(X+r_i), we need (a+c)*Q(a) = (b+c)*Q(b) ->
    # solve linearly for c = (a*Q(a) + b*Q(b)) / (Q(a) + Q(b))! Check c in H_0 and c not in r_1..r_32!
    a_deg, b_deg = 2048, 2049
    for seed_off in range(1, 200):
        base32 = list(range(seed_off, seed_off + 32))
        Q = poly_from_roots(base32)
        qa, qb = poly_eval(Q, a_deg), poly_eval(Q, b_deg)
        if qa != qb:
            c_val = fmul(fmul(a_deg, qa) ^ fmul(b_deg, qb), finv(qa ^ qb))
            if (c_val >> 11) == 0 and c_val not in base32:
                roots_deg = [c_val] + base32 + [a_deg, b_deg]
                C_deg = poly_from_roots([c_val] + base32)
                assert poly_eval(C_deg, a_deg) == poly_eval(C_deg, b_deg)
                D_deg = poly_from_roots(roots_deg)
                B_deg = frob_basis_mod_D(D_deg, 17)
                T_deg = trace_poly_mod_D(B_deg, ALPHA[11], padding_safe=True)
                # Confirm t_{r-1} == 0!
                assert len(T_deg) - 1 == 33  # t_34 == 0!
                kind, s_out, p_out, det2 = extract_singleton_or_pair_from_idempotent(D_deg, T_deg)
                assert kind == "pair" and s_out == (a_deg ^ b_deg) and p_out == fmul(a_deg, b_deg)
                ca = poly_eval(C_deg, a_deg)
                assert det2 == finv(fmul(ca, ca))
                deg_pair_verified = True
                pair_ok += 1
                break
    assert deg_pair_verified

    # Test 50 singleton cases and 50 pair cases (across various padding m0=0..33 and r=5,11,35)
    rng = np.random.default_rng(20261227)
    for idx in range(50):
        r = [5, 11, 35][idx % 3]
        m0 = int(rng.integers(0, max(1, r - 2)))
        k_lo = r - m0 - 1
        lo_roots = rng.choice(np.arange(1, 2048), size=k_lo, replace=False).tolist()
        hi_root = int(rng.integers(2048, 4096))
        roots = [0] * m0 + lo_roots + [hi_root]
        D = poly_from_roots(roots)
        B = frob_basis_mod_D(D, 17)
        T = trace_poly_mod_D(B, ALPHA[11], padding_safe=True)
        kind, x_out, _, det2 = extract_singleton_or_pair_from_idempotent(D, T)
        assert kind == "singleton" and x_out == hi_root and det2 == 0
        singleton_ok += 1

    for idx in range(50):
        r = [5, 11, 35][idx % 3]
        m0 = int(rng.integers(0, max(1, r - 3)))
        k_lo = r - m0 - 2
        lo_roots = rng.choice(np.arange(1, 2048), size=k_lo, replace=False).tolist()
        hi_pair = rng.choice(np.arange(2048, 4096), size=2, replace=False).tolist()
        roots = [0] * m0 + lo_roots + hi_pair
        D = poly_from_roots(roots)
        C = poly_from_roots([0] * m0 + lo_roots)
        B = frob_basis_mod_D(D, 17)
        T = trace_poly_mod_D(B, ALPHA[11], padding_safe=True)
        kind, s_out, p_out, det2 = extract_singleton_or_pair_from_idempotent(D, T)
        a, b = hi_pair
        assert kind == "pair" and s_out == (a ^ b) and p_out == fmul(a, b)
        assert det2 == finv(fmul(poly_eval(C, a), poly_eval(C, b)))
        pair_ok += 1

    # 4. Verify subfield trace polynomials:
    #    - T_tilde_{F16}(X) = (X + X^16 + X^256)^256 mod D_r = B[8] + B[12] + B[16]
    #      maps every nonzero root to Tr_{12/4}(x) in GF(16) (since y^256 == y on F_16!) and vanishes mod X^{m0}!
    #    - T_tilde_{F64}(X) = (X + X^64)^64 mod D_r = B[6] + B[12]
    #      maps every nonzero root to Tr_{12/6}(x) in GF(64) (since y^64 == y on F_64!) and vanishes mod X^{m0}!
    F16 = sorted(x for x in range(4096) if fpow(x, 16) == x)
    F64 = sorted(x for x in range(4096) if fpow(x, 64) == x)
    assert len(F16) == 16 and len(F64) == 64
    F16_set, F64_set = set(F16), set(F64)
    for x in range(4096):
        assert (x ^ frob(x, 4) ^ frob(x, 8)) in F16_set
        assert (x ^ frob(x, 6)) in F64_set
    D_f16 = poly_from_roots(ce_roots)
    B_sub = frob_basis_mod_D(D_f16, 16)
    deg16 = max(len(B_sub[8]), len(B_sub[12]), len(B_sub[16]))
    T_f16 = [0] * deg16
    for u in (8, 12, 16):
        for i, v in enumerate(B_sub[u]):
            T_f16[i] ^= v
    T_f16 = poly_trim(T_f16)
    assert T_f16[:3] == [0, 0, 0]
    for x in ce_roots:
        if x != 0:
            assert poly_eval(T_f16, x) == (x ^ frob(x, 4) ^ frob(x, 8))

    deg64 = max(len(B_sub[6]), len(B_sub[12]))
    T_f64 = [0] * deg64
    for u in (6, 12):
        for i, v in enumerate(B_sub[u]):
            T_f64[i] ^= v
    T_f64 = poly_trim(T_f64)
    assert T_f64[:3] == [0, 0, 0]
    for x in ce_roots:
        if x != 0:
            assert poly_eval(T_f64, x) == (x ^ frob(x, 6))

    return dict(
        naive_padding_counterexample=dict(
            m0=3, N_alpha=1, naive_idempotent=naive_is_idemp, naive_rank=naive_rank,
            safe_idempotent=safe_is_idemp, safe_rank=safe_rank,
        ),
        padding_safe_idempotent_cases_verified=idemp_checked,
        direct_singleton_cases_verified=singleton_ok,
        direct_pair_cases_verified=pair_ok,
        degenerate_Ca_eq_Cb_pair_verified=deg_pair_verified,
        subfield_F16_trace_verified=True,
        subfield_F64_trace_verified=True,
    )


# ---------------------------------------------------------------------------
# Suite 4: Order-Independent, Total-Order, and GROUP16 Boolean Degree Bounds
# ---------------------------------------------------------------------------
def gf2_rank_and_add_vectors(basis_rows, new_rows):
    # Incremental GF(2) echelon basis using Python arbitrary-precision bitmasks!
    # Each row is an integer mask over N columns.
    pivots = {}
    for r in basis_rows:
        v = r
        while v:
            b = v.bit_length() - 1
            if b in pivots:
                v ^= pivots[b]
            else:
                pivots[b] = v
                break
    base_rank = len(pivots)
    added = 0
    for r in new_rows:
        v = r
        while v:
            b = v.bit_length() - 1
            if b in pivots:
                v ^= pivots[b]
            else:
                pivots[b] = v
                added += 1
                break
    return base_rank, added


def run_suite4():
    rng = np.random.default_rng(424242)

    # 4A. Universal Total-Order Lower Bound (ALL 4095! total orders):
    # deg >= 11 with padding (on 11D subspace H), deg >= 10 without padding (on 10D coset u1 + H0).
    total_orders = {
        "numeric": list(range(1, 4096)),
        "reverse": list(range(4095, 0, -1)),
        "gray": sorted(range(1, 4096), key=lambda x: x ^ (x >> 1)),
        "dlog": [EXP[i] for i in range(4095)],
        "bitrev": sorted(range(1, 4096), key=lambda x: int(f"{x:012b}"[::-1], 2)),
    }
    for j in range(5):
        perm = list(range(1, 4096))
        rng.shuffle(perm)
        total_orders[f"random_{j}"] = perm

    total_order_checks = 0
    for name, order in total_orders.items():
        rank_of = {v: i for i, v in enumerate(order)}
        u1, u2, u3 = order[0], order[1], order[2]
        # Find linear functional phi with phi(u1)=0, phi(u2)=1, phi(u3)=1!
        phi = next(
            a for a in range(1, 4096)
            if (a & u1).bit_count() % 2 == 0
            and (a & u2).bit_count() % 2 == 1
            and (a & u3).bit_count() % 2 == 1
        )
        H = [t for t in range(4096) if (phi & t).bit_count() % 2 == 0]
        Hc = [t for t in range(4096) if (phi & t).bit_count() % 2 == 1]
        assert len(H) == 2048 and 0 in H and u1 in H and u2 in Hc and u3 in Hc
        # Find 10D affine hyperplane u1 + H0 inside H avoiding 0:
        psi = next(a for a in range(1, 4096) if a != phi and (a & u1).bit_count() % 2 == 1)
        H_nz = [t for t in H if (psi & t).bit_count() % 2 == 1]
        assert len(H_nz) == 1024 and 0 not in H_nz and u1 in H_nz

        # Separating functionals for a, s, p:
        # a: 0->0, u1->u1, other->u2  => ell_a(u1)=1, ell_a(u2)=0
        # s ^ u2: 0->0, u1->u1, other->u3 => ell_s(u1)=1, ell_s(u3)=0
        # p: 0->0, u1->u1*u2, other->u2*u3 => ell_p(u1*u2)=1, ell_p(u2*u3)=0
        p12, p23 = fmul(u1, u2), fmul(u2, u3)
        ell_a = next(a for a in range(1, 4096) if (a & u1).bit_count() % 2 == 1 and (a & u2).bit_count() % 2 == 0)
        ell_s = next(a for a in range(1, 4096) if (a & u1).bit_count() % 2 == 1 and (a & u3).bit_count() % 2 == 0)
        ell_p = next(a for a in range(1, 4096) if (a & p12).bit_count() % 2 == 1 and (a & p23).bit_count() % 2 == 0)

        for r in (3, 5, 11, 25, 35):
            # Pick S = {u2, u3} union (r-3 elements from Hc\{u2, u3})
            extra = [x for x in Hc if x not in (u2, u3)][: r - 3]
            S = [u2, u3] + extra
            # Note: every x in S has rank >= rank(u2) (and >= rank(u3) for extra)
            # Check XOR sums over all 2048 points of H (with padding) and 1024 points of H_nz (zero-free)
            for domain, expect_deg in ((H, 11), (H_nz, 10)):
                xa = xs = xp = 0
                for t in domain:
                    if t == 0:
                        a, b = 0, u2
                    elif t == u1:
                        a, b = u1, u2
                    else:
                        a, b = u2, u3
                    # Double-check against actual sorting in total order on sample points
                    if t in (0, u1, domain[-1]):
                        U = S + [t]
                        U_sorted = sorted(U, key=lambda v: -1 if v == 0 else rank_of[v])
                        assert (a, b) == (U_sorted[0], U_sorted[1])
                    s_val, p_val = a ^ b, fmul(a, b)
                    xa ^= (ell_a & a).bit_count() & 1
                    xs ^= (ell_s & (s_val ^ u2)).bit_count() & 1
                    xp ^= (ell_p & p_val).bit_count() & 1
                assert xa == 1 and xs == 1 and xp == 1
                total_order_checks += 1

    # 4B. COMPLETELY UNORDERED Selector at r=2 via Exterior Wedge W(s) = (s * L_AS(1/s^2)) ^ s!
    # Valid domain: p = 1 fixed, s in GF(2^12)* with Tr(1/s) == 0 (2047 points, zero-free!).
    valid_s = [s for s in range(1, 4096) if ftrace(finv(s)) == 0]
    assert len(valid_s) == 2047
    # Build the 66 exterior coordinates W_{i,j}(s) = a_i*s_j ^ a_j*s_i (0 <= i < j < 12) as 2047-bit ints
    wedge_vecs = []
    # Also verify choice-bit invariance on all 2047 points: (a+s)^s == a^s!
    a_vals = [fmul(s, L_AS[finv(fmul(s, s))]) for s in valid_s]
    for s, a in zip(valid_s, a_vals):
        b = a ^ s
        assert fmul(a, b) == 1 and (a ^ b) == s
    for i in range(12):
        for j in range(i + 1, 12):
            mask = 0
            for idx, (s, a) in enumerate(zip(valid_s, a_vals)):
                ai, aj = (a >> i) & 1, (a >> j) & 1
                si, sj = (s >> i) & 1, (s >> j) & 1
                w = (ai & sj) ^ (aj & si)
                # Verify invariance under a -> a ^ s
                bi, bj = ai ^ si, aj ^ sj
                assert w == ((bi & sj) ^ (bj & si))
                if w:
                    mask |= 1 << idx
            wedge_vecs.append(mask)
    assert len(wedge_vecs) == 66

    # Build monomial evaluation bitmasks on valid_s grouped by degree d = 0..11
    bit_masks = [0] * 12
    for idx, s in enumerate(valid_s):
        for b in range(12):
            if (s >> b) & 1:
                bit_masks[b] |= 1 << idx
    all_ones = (1 << len(valid_s)) - 1

    monoms_by_deg = [[all_ones]]  # d=0
    # Generate all subsets of size d for d = 1..10 (up to 4095, actually stop once basis saturates or d=10)
    from itertools import combinations
    pivots = {all_ones.bit_length() - 1: all_ones}
    wedge_mod_deg = {}
    min_deg_wedge = None
    max_deg_wedge = None
    for d in range(1, 12):
        for comb in combinations(range(12), d):
            m = all_ones
            for b in comb:
                m &= bit_masks[b]
            v = m
            while v:
                hb = v.bit_length() - 1
                if hb in pivots:
                    v ^= pivots[hb]
                else:
                    pivots[hb] = v
                    break
        # Test how many of the 66 wedge coordinates remain linearly independent modulo degree <= d!
        temp_piv = dict(pivots)
        rem_rank = 0
        indiv_nonzero = 0
        for wv in wedge_vecs:
            v = wv
            while v:
                hb = v.bit_length() - 1
                if hb in temp_piv:
                    v ^= temp_piv[hb]
                else:
                    break
            if v != 0:
                indiv_nonzero += 1
        # Independent rank of wedge space mod deg <= d:
        for wv in wedge_vecs:
            v = wv
            while v:
                hb = v.bit_length() - 1
                if hb in temp_piv:
                    v ^= temp_piv[hb]
                else:
                    temp_piv[hb] = v
                    rem_rank += 1
                    break
        wedge_mod_deg[str(d)] = dict(
            monomial_space_rank=len(pivots),
            wedge_independent_rank_mod_d=rem_rank,
            wedge_coords_exceeding_d=indiv_nonzero,
        )
        if indiv_nonzero == 0 and max_deg_wedge is None:
            max_deg_wedge = d
        if rem_rank > 0:
            min_deg_wedge = d + 1  # at least one coordinate (in fact rem_rank of them) has degree >= d+1!
        if len(pivots) == len(valid_s):
            break

    # 4C. Monovariate Pencil D_t(X) = X^35 + t (t in H_117):
    # Positive algebraic selector z_alg(t) = t^107 (3 mul12 = 126 T, wt(107) = 5)
    H117 = sorted({fpow(x, 35) for x in range(1, 4096)})
    assert len(H117) == 117
    omega35 = EXP[117]  # primitive 35th root of unity
    assert fpow(omega35, 35) == 1 and omega35 != 1
    for t in H117:
        z = fpow(t, 107)
        assert fpow(z, 35) == t
        # Verify 3-mul addition chain for t^107:
        # t3 = t * t^2 (mul 1), t11 = t3 * t^8 (mul 2), t107 = t11 * (t3)^32 (mul 3)
        t3 = fmul(t, frob(t, 1))
        t11 = fmul(t3, frob(t, 3))
        t107 = fmul(t11, frob(t3, 5))
        assert t107 == z
        # Companion pair selector (z, omega35 * z)
        z2 = fmul(omega35, z)
        assert z2 != z and fpow(z2, 35) == t
    # Check exact Boolean degree of t^107 on H_117
    h_bit = [0] * 12
    for idx, t in enumerate(H117):
        for b in range(12):
            if (t >> b) & 1:
                h_bit[b] |= 1 << idx
    h_all = (1 << 117) - 1
    h_piv = {h_all.bit_length() - 1: h_all}
    z_bits = [0] * 12
    for idx, t in enumerate(H117):
        z = fpow(t, 107)
        for b in range(12):
            if (z >> b) & 1:
                z_bits[b] |= 1 << idx
    pencil_deg_check = {}
    for d in range(1, 6):
        for comb in combinations(range(12), d):
            m = h_all
            for b in comb:
                m &= h_bit[b]
            v = m
            while v:
                hb = v.bit_length() - 1
                if hb in h_piv:
                    v ^= h_piv[hb]
                else:
                    h_piv[hb] = v
                    break
        _, rem = gf2_rank_and_add_vectors(list(h_piv.values()), z_bits)
        pencil_deg_check[str(d)] = dict(monom_rank_on_H117=len(h_piv), z107_rem_rank=rem)

    # 4D. GROUP16 Arbitrary Intra-Bin Tie-Breaking directly on D_r (5D zero-free cube C_5):
    # S = r-1 elements in bin B_1 (256..511) all with bit_j == 0 (for each j in 0..7)
    g16_checks = 0
    for tie_mode in ("min", "max", "hash"):
        def pick_pair_g16(U, mode=tie_mode):
            if mode == "min":
                key = lambda x: (x >> 8, x)
            elif mode == "max":
                key = lambda x: (x >> 8, -x)
            else:
                key = lambda x: (x >> 8, (x * 131 + 17) & 0xFF)
            U_s = sorted(U, key=key)
            return U_s[0], U_s[1]

        for r in (5, 11, 35):
            # 1) All 8 low bits j = 0..7: 5D zero-free cube C_5 -> deg >= 5 for both a and s!
            #    By Pigeonhole on the top 3 elements (v1, v2, v3) of bin B_1 under tie_mode,
            #    at least 2 share bit_j == c. Put those 2 in S (all with bit_j == c) and pick t0 in B_0
            #    avoiding the <= 3 top elements of B_1 so no cube point in B_1 can ever beat w1, w2!
            b1_sorted = sorted(range(256, 512), key=lambda x: pick_pair_g16([x, 4095])[0] if False else (
                x if tie_mode == "min" else (-x if tie_mode == "max" else ((x * 131 + 17) & 0xFF))
            ))
            top3 = b1_sorted[:3]
            for j in range(8):
                ones = sum((v >> j) & 1 for v in top3)
                c_maj = 1 if ones >= 2 else 0
                w_keep = [v for v in top3 if ((v >> j) & 1) == c_maj][:2]
                forbid_b1 = set(top3)
                # Pick nonzero t0 in B_0 with bit_j(t0) == 0 such that t0^256 and t0^256^(1<<j) avoid top3
                t0 = next(
                    x for x in range(1, 256)
                    if ((x >> j) & 1) == 0
                    and (x ^ 256) not in forbid_b1
                    and (x ^ 256 ^ (1 << j)) not in forbid_b1
                )
                avoid_b1 = {t0 ^ 256, t0 ^ 256 ^ (1 << j)}
                rest = [x for x in b1_sorted if ((x >> j) & 1) == c_maj and x not in w_keep and x not in avoid_b1]
                S = w_keep + rest[: r - 3]
                assert len(S) == r - 1
                basis5 = [1 << j, 1 << 8, 1 << 9, 1 << 10, 1 << 11]
                xa = xs = 0
                for mask in range(32):
                    t = t0
                    for k_b in range(5):
                        if (mask >> k_b) & 1:
                            t ^= basis5[k_b]
                    assert t != 0 and t not in S
                    a, b = pick_pair_g16(S + [t])
                    xa ^= (a >> j) & 1
                    xs ^= ((a ^ b) >> j) & 1
                assert xa == 1 and xs == 1
                g16_checks += 1
            # 2) High bits h_bit in {8, 9, 10} via (12 - h_bit)-dimensional zero-free cube C_{12-h_bit}:
            #    Put S in B_{1<<(h_bit-8)} and vary bits h_bit..11 (keeping bits 8..h_bit-1 == 0),
            #    so the cube hits B_0 once (bit h_bit == 0) and 2^(12-h_bit)-1 higher bins (a in S, bit h_bit == 1).
            t0 = 100  # nonzero in B_0, low byte 100 > 34
            for h_bit in (8, 9, 10):
                bin_idx = 1 << (h_bit - 8)
                S_b = list(range(bin_idx * 256, bin_idx * 256 + r - 1))
                assert (t0 ^ (bin_idx * 256)) not in S_b
                basis_hi = [1 << kb for kb in range(h_bit, 12)]
                dim_hi = len(basis_hi)
                xh = 0
                for mask in range(1 << dim_hi):
                    t = t0
                    for k_b in range(dim_hi):
                        if (mask >> k_b) & 1:
                            t ^= basis_hi[k_b]
                    assert t != 0 and t not in S_b
                    a, _ = pick_pair_g16(S_b + [t])
                    xh ^= (a >> h_bit) & 1
                assert xh == 1
                g16_checks += 1

    return dict(
        total_orders_tested=len(total_orders),
        total_order_evaluations_verified=total_order_checks,
        total_order_deg_lower_bound_with_padding=11,
        total_order_deg_lower_bound_zero_free=10,
        unordered_r2_wedge_valid_points=len(valid_s),
        unordered_r2_wedge_coords=66,
        unordered_r2_wedge_mod_deg=wedge_mod_deg,
        unordered_r2_wedge_min_deg_exceeded=min_deg_wedge,
        unordered_r2_selector_lower_bound=(min_deg_wedge - 1) if min_deg_wedge else None,
        pencil_H117_algebraic_selector=dict(
            formula="z(D_t) = d_0^107",
            mul12_cost=3, T_cost=126, binary_weight=5,
            cosets_verified=117, deg_profile_on_H117=pencil_deg_check,
        ),
        group16_cube_witnesses_verified=g16_checks,
        group16_low_bits_deg_lower_bound=5,
        group16_high_bits_deg_lower_bounds={"bit_8": 4, "bit_9": 3, "bit_10": 2},
    )


# ---------------------------------------------------------------------------
# Suite 5: Sparse Spectral Recovery, F_16-Aligned Flag & Compact Auxiliary State Audit
# ---------------------------------------------------------------------------
def run_suite5():
    # 1. Exact max fiber entropy for F_8 in the NEW F_16-aligned flag (16 bins of size 256, r=35)
    # Exact DP: dp[b][s] = max_{sum_{i=0}^{b-1} n_i = s} prod_{i=0}^{b-1} comb(256, n_i)
    dp = [0] * 36
    dp[0] = 1
    for _bin in range(16):
        nxt = [0] * 36
        for s in range(36):
            if dp[s] == 0:
                continue
            for n_i in range(36 - s):
                val = dp[s] * math.comb(256, n_i)
                if val > nxt[s + n_i]:
                    nxt[s + n_i] = val
        dp = nxt
    max_fiber_f8 = dp[35]
    max_fiber_f8_bits = math.log2(max_fiber_f8)
    # Note: 35 = 3*3 + 13*2 -> check formula comb(256,3)^3 * comb(256,2)^13
    assert max_fiber_f8 == (math.comb(256, 3) ** 3) * (math.comb(256, 2) ** 13)

    # Verify dim(W_4 * W_4) == 4 for F_16 = Im(Tr_{12/4})!
    F16 = [x for x in range(4096) if fpow(x, 16) == x]
    prod_span = set()
    for a in F16:
        for b in F16:
            prod_span.add(fmul(a, b))
    # Linear span over F_2:
    assert len(prod_span) == 16  # Already a 4-dim subfield!
    dim_w4_sq_f16 = 4
    f8_poly_bits = 35 * 4  # 140 bits!
    f8_markers_bits = 50   # stars-and-bars markers16!
    f8_total_poly_plus_fiber = f8_poly_bits + math.ceil(max_fiber_f8_bits)
    f8_total_markers_plus_fiber = f8_markers_bits + math.ceil(max_fiber_f8_bits)

    # 2. Exact Q^2 budget penalty for carrying b extra qubits at Q = 876 + b
    q2_data = json.loads(R4_RECEIPT.read_text(encoding="utf-8"))
    sp_known = q2_data["VERIFIED"]["layouts"]["sp"]["known_T"]
    ab_known = q2_data["VERIFIED"]["layouts"]["ab"]["known_T"]
    assert sp_known == 184614 and ab_known == 182794

    def rem_budget(Q, known):
        return 290e9 / (R0 * Q * Q) - known

    aux_penalty = {}
    base_sp = rem_budget(876, sp_known)
    base_ab = rem_budget(876, ab_known)
    for b in (0, 12, 24, 36, 50, 60, 140, 210, 225):
        Q = 876 + b
        r_sp = rem_budget(Q, sp_known)
        r_ab = rem_budget(Q, ab_known)
        aux_penalty[str(b)] = dict(
            Q=Q,
            remaining_T_SP=round(r_sp, 3),
            remaining_T_AB=round(r_ab, 3),
            lost_T_vs_Q876=round(base_sp - r_sp, 3),
        )
    q_max_sp = int(math.floor(math.sqrt(290e9 / (R0 * sp_known))))
    q_max_ab = int(math.floor(math.sqrt(290e9 / (R0 * ab_known))))

    # 3. Exact multiplicative subsampling audit for all nontrivial divisors d | 4095
    divs = [d for d in range(2, 4096) if 4095 % d == 0]
    subsampling_audit = [
        dict(d=d, image_size=4095 // d, moments_available=1 + 69 // d, needed_for_k35=70)
        for d in divs[:12]
    ]
    assert all(row["moments_available"] <= 24 < 70 for row in subsampling_audit)

    # 4. Exact R4 q2chain boundary & scratch table across all 16 open levels r = 35, 33, ..., 5
    r4_levels = []
    for r in range(35, 3, -2):
        i = 35 - r
        live_r = 840 if i < 6 else 855 - 3 * i
        clean_r = 876 - live_r
        scratch_r = clean_r - 24
        poly_bits = 12 * r
        r4_levels.append(dict(
            r=r, live=live_r, clean_at_Q876=clean_r, scratch_outside_pair=scratch_r,
            D_r_bits=poly_bits, dense_pebbles_fitting_in_clean=clean_r // poly_bits,
            dense_pebbles_fitting_in_scratch=scratch_r // poly_bits,
        ))
    # Verify exact pebble counts: 0 dense pebbles in scratch for ALL r >= 7, 1 only at r == 5!
    assert all(row["dense_pebbles_fitting_in_scratch"] == 0 for row in r4_levels if row["r"] >= 7)
    assert next(row for row in r4_levels if row["r"] == 5)["dense_pebbles_fitting_in_scratch"] == 1

    return dict(
        F16_aligned_flag=dict(
            s8="X^256 + X^16 + X = Tr_{12/4}(X)",
            dim_W4_squared=dim_w4_sq_f16,
            F8_poly_bits=f8_poly_bits,
            F8_markers16_bits=f8_markers_bits,
            max_fiber_bits_exact=round(max_fiber_f8_bits, 4),
            poly_plus_fiber_bits=f8_total_poly_plus_fiber,
            markers_plus_fiber_bits=f8_total_markers_plus_fiber,
            fits_in_456_at_Q876=(f8_total_poly_plus_fiber <= 456),
            worst_case_single_bin_roots=35,
            single_bin_size=256,
        ),
        R4_q2chain_verified_totals=dict(
            SP_known_T=sp_known, AB_known_T=ab_known,
            remaining_SP_at_Q876=round(base_sp, 6),
            remaining_AB_at_Q876=round(base_ab, 6),
            Q_max_SP_zero_selector_H=q_max_sp,
            Q_max_AB_zero_selector_H=q_max_ab,
        ),
        auxiliary_state_Q2_penalty=aux_penalty,
        multiplicative_subsampling_audit=subsampling_audit,
        r4_boundary_table=r4_levels,
    )


def main():
    t0 = time.monotonic()
    # Load shared R2 weighted(full=True) cohort
    sys.path.insert(0, str(R2_CHAIR))
    import check as r2_check
    data = r2_check.weighted(full=True)
    pair_sha = hashlib.sha256(data.tobytes()).hexdigest()
    assert len(data) == 102440
    assert pair_sha == "2e53884691117029329a84b7117068e43311840ba445466137b46a9b2bc8e51c"
    weighted_roots = data[:, :35]

    # Directed edge-case battery covering all BRIEF.md requirements
    edge_cases = [
        [0] * 35,                                            # k=0
        [0] * 34 + [1],                                      # k=1
        [0] * 33 + [1, 2],                                   # k=2 adjacent
        [0] * 2 + list(range(1, 34)),                        # k=33 (r-2)
        [0] + list(range(1, 35)),                            # k=34 (r-1, odd padding)
        list(range(1, 36)),                                  # k=35 adjacent low
        list(range(4061, 4096)),                             # k=35 all labels high
        [0] + [2 * j for j in range(1, 18)] + [2 * j + 1 for j in range(1, 18)],  # k=35? 1+17+17=35
        [1, 2, 3, 4, 5],                                     # r=5 full
        [0, 0, 0, 2048, 4095],                               # r=5 padded k=2
        [0, 4092, 4093, 4094, 4095],                         # r=5 k=4 high
    ]
    # Also include the 40 directed rows from weighted(full=True)[102400:]
    edge_cases.extend([list(map(int, row)) for row in weighted_roots[102400:]])

    GR = build_galois_ring_64()
    s1 = run_suite1(GR, edge_cases, weighted_roots)
    print("VERIFIED Suite 1 (Witt W_6 lift, exact counts vs parity & plethysm)", round(time.monotonic() - t0, 2), flush=True)
    s2 = run_suite2(edge_cases, weighted_roots)
    print("VERIFIED Suite 2 (char-2 odd-parity walk & counterexamples)", round(time.monotonic() - t0, 2), flush=True)
    s3 = run_suite3(edge_cases, weighted_roots)
    print("VERIFIED Suite 3 (padding-safe trace idempotent & singleton/pair formula)", round(time.monotonic() - t0, 2), flush=True)
    s4 = run_suite4()
    print("VERIFIED Suite 4 (order-independent, total-order & GROUP16 degree bounds)", round(time.monotonic() - t0, 2), flush=True)
    s5 = run_suite5()
    print("VERIFIED Suite 5 (F16-aligned flag, sparse spectral & R4 interface audit)", round(time.monotonic() - t0, 2), flush=True)

    rss = psutil.Process().memory_info().peak_wset
    elapsed = round(time.monotonic() - t0, 3)
    receipt = dict(
        VERIFIED=dict(
            scope="Exact algebraic, Witt-vector, trace-idempotent, Boolean-degree, and R4-boundary verification on GF(2^12) mod 0x1053. No gate-level selector synthesis or official verifier run.",
            shared_cohort_rows=int(len(data)),
            shared_pair_sha256=pair_sha,
            edge_cases_count=len(edge_cases),
            suite1_witt_and_counts=s1,
            suite2_odd_parity_selector=s2,
            suite3_padding_safe_trace=s3,
            suite4_degree_bounds=s4,
            suite5_spectral_and_interface=s5,
            runtime_s=elapsed,
            peak_RSS_bytes=rss,
        ),
        PROJECTED=dict(
            Q_baseline=876,
            R0=R0,
            remaining_T_for_H_and_32_selectors_SP=s5["R4_q2chain_verified_totals"]["remaining_SP_at_Q876"],
            remaining_T_for_H_and_32_selectors_AB=s5["R4_q2chain_verified_totals"]["remaining_AB_at_Q876"],
            build_allowed=False,
            score=None,
        ),
    )
    (HERE / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print("ALL VERIFIED", "elapsed_s", elapsed, "peak_RSS_bytes", rss, flush=True)


if __name__ == "__main__":
    main()
