# SPDX-License-Identifier: Apache-2.0
r"""Council 7 · gemini_dual · Reproducible algebraic verification and exact operation counting.

Run ONLY from pair_council_07/gemini_dual with the mandatory PowerShell prefix and:
    python -I -B ..\guard.py check.py

Verifies three root-free, cancellation-preserving algebraic reformulations of the tangent
transfer S <-> T_j and N <-> T_j (without Taylor columns up to h=17 and without a support
oracle), four decisive finite counterexamples, and exact word-level agreement with the
SHA-256-verified R6 tables (tower6.npy, tower9.npy, norm.json compact packets).
All arithmetic counts are exact word-level field multiplication counts; no compiled Q=876
gate circuit or score is claimed.
"""
from pathlib import Path
import sys, json, hashlib, time, psutil
from collections import Counter
import numpy as np

HERE = Path(__file__).resolve().parent
R7 = HERE.parent
R6 = R7.parent / "pair_council_06"
R3 = R7.parent / "pair_council_03"

# --- Self-contained GF(4096) arithmetic (0x1053) and R6 aligned tower basis ---
MOD = 0x1053
ONE = (1,)
ZERO = ()

def plain(a, b):
    v = 0
    while b:
        if b & 1:
            v ^= a
        b >>= 1
        a = (a << 1) ^ (MOD if a & 2048 else 0)
    return v

EXP = [1]
for _ in range(4094):
    EXP.append(plain(EXP[-1], 2))
assert len(set(EXP)) == 4095 and plain(EXP[-1], 2) == 1
LOG = [0] * 4096
for _j, _u in enumerate(EXP):
    LOG[_u] = _j
EXP += EXP

def mul(a, b):
    return EXP[LOG[a] + LOG[b]] if a and b else 0

def inv(a):
    assert a
    return EXP[4095 - LOG[a]]

def power(a, k):
    assert k >= 0
    return EXP[(LOG[a] * k) % 4095] if a else int(k == 0)

alpha = next(x for x in range(1, 4096) if power(x, 3) ^ x ^ 1 == 0)
beta = next(x for x in range(1, 4096) if power(x, 64) == x and power(x, 8) != x)
gamma = 12
BASIS = [mul(u, power(alpha, i)) for u in (1, beta, gamma, mul(beta, gamma)) for i in range(3)]
ELEM = [0]
for _b in BASIS:
    ELEM.extend([x ^ _b for x in ELEM])
assert len(set(ELEM)) == 4096
COORD = [0] * 4096
for _i, _val in enumerate(ELEM):
    COORD[_val] = _i

def field_params(q):
    assert q in (8, 64)
    g = gamma if q == 64 else beta
    delta = power(g, q) ^ g
    assert delta and power(delta, q) == delta
    return g, delta

def sha_bytes(b):
    return hashlib.sha256(b).hexdigest()

# --- Exact algebraic operation counter (separating KxK, BxK, BxB mults) ---
class OpCounter:
    """Counts exact worst-case algebraic multiplications in TWO explicit models:
    1) Schoolbook (naive quadratic poly mul/div, separated into kk, bk, bb)
    2) R6-comparable Lagrange/Barrett evaluation model (SYNTHESIS.md §6: deg(A)+deg(B)+1
       isolated field products per poly mul, Barrett reduction = 2*deg+1 products per
       modular reduction, explicitly charging precomputation of monic inverse).
    Frobenius squarings (linear over GF(2), 0 CCX) are counted separately.
    """
    def __init__(self, q=64):
        self.q = q
        self.kk = 0
        self.bk = 0
        self.bb = 0
        self.sq_k = 0
        self.sq_b = 0
        # R6-comparable interpolation/evaluation model isolated field products
        self.eval_kk = 0
        self.eval_bk = 0
        self.eval_bb = 0

    def add_mul(self, kind, n=1, eval_n=None):
        en = n if eval_n is None else eval_n
        if kind == "kk":
            self.kk += n
            self.eval_kk += en
        elif kind == "bk":
            self.bk += n
            self.eval_bk += en
        elif kind == "bb":
            self.bb += n
            self.eval_bb += en
        elif kind == "sq_k":
            self.sq_k += n
        elif kind == "sq_b":
            self.sq_b += n

    def total_muls(self):
        return self.kk + self.bk + self.bb

    def total_eval(self):
        return self.eval_kk + self.eval_bk + self.eval_bb

    def to_dict(self):
        return dict(
            kk=self.kk, bk=self.bk, bb=self.bb, total=self.total_muls(),
            eval_kk=self.eval_kk, eval_bk=self.eval_bk, eval_bb=self.eval_bb,
            eval_total=self.total_eval(),
            sq_k=self.sq_k, sq_b=self.sq_b,
        )

# --- Polynomial arithmetic in K[X] ---
def trim(p):
    j = len(p)
    while j and p[j - 1] == 0:
        j -= 1
    return tuple(p[:j])

def coef(p, j):
    return p[j] if 0 <= j < len(p) else 0

def plus(p, q):
    if len(p) < len(q):
        p, q = q, p
    a = list(p)
    for i, x in enumerate(q):
        a[i] ^= x
    return trim(a)

def scale(p, k, ops=None, kind="kk"):
    if not k or not p:
        return ZERO
    if ops is not None and k != 1:
        ops.add_mul(kind, len(p))
    t = LOG[k]
    return tuple(EXP[LOG[c] + t] if c else 0 for c in p)

def prod(p, q, ops=None, kind="kk"):
    if not p or not q:
        return ZERO
    if ops is not None:
        lp, lq = len(p), len(q)
        sb = lp * lq
        ev = min(sb, lp + lq - 1)  # Lagrange evaluation at deg(p)+deg(q)+1 points
        ops.add_mul(kind, sb, ev)
    a = [0] * (len(p) + len(q) - 1)
    for i, x in enumerate(p):
        if x:
            t = LOG[x]
            for j, y in enumerate(q):
                if y:
                    a[i + j] ^= EXP[t + LOG[y]]
    return trim(a)

def square(p, ops=None, kind="sq_k"):
    if not p:
        return ZERO
    if ops is not None:
        ops.add_mul(kind, len(p))
    a = [0] * (2 * len(p) - 1)
    for i, x in enumerate(p):
        if x:
            a[2 * i] = EXP[2 * LOG[x]]
    return tuple(a)

def divmod_monic(p, m, ops=None, kind="kk"):
    assert m and m[-1] == 1
    dm = len(m) - 1
    a = list(p)
    if len(a) <= dm:
        return ZERO, trim(a)
    q = [0] * (len(a) - dm)
    if ops is not None:
        lq = len(q)
        sb = lq * dm
        # Barrett modular reduction: 2 short products of lengths (lq, lq) and (lq, dm)
        ev = min(sb, (2 * lq - 1) + (lq + dm - 1)) if dm > 0 else 0
        ops.add_mul(kind, sb, ev)
    for i in range(len(q) - 1, -1, -1):
        f = a[i + dm]
        if f:
            q[i] = f
            tf = LOG[f]
            for j, c in enumerate(m):
                if c:
                    a[i + j] ^= EXP[tf + LOG[c]]
    return trim(q), trim(a[:dm])

def rem(p, m, ops=None, kind="kk"):
    return divmod_monic(p, m, ops, kind)[1]

def exact(p, m, ops=None, kind="kk"):
    q, r = divmod_monic(p, m, ops, kind)
    assert not r, "nonzero remainder in exact division"
    return q

def gcd_monic(a, b, ops=None, kind="bb"):
    while b:
        if b[-1] != 1:
            b = scale(b, inv(b[-1]), ops, kind)
        a, b = b, rem(a, b, ops, kind)
    if a[-1] != 1:
        a = scale(a, inv(a[-1]), ops, kind)
    return a

def derivative(p):
    return trim([p[i] if i & 1 else 0 for i in range(1, len(p))])

def poly_eval(p, x):
    v = 0
    for c in reversed(p):
        v = mul(v, x) ^ c
    return v

def hasse(p, x, j):
    v = 0
    for i in range(j, len(p)):
        if (i & j) == j:
            v ^= mul(p[i], power(x, i - j))
    return v

def translate(p, x):
    return tuple(hasse(p, x, i) for i in range(len(p)))

def poly_pow_mod(base, exp, mod, ops=None, mul_kind="bb", sq_kind="sq_b"):
    res = ONE
    cur = rem(base, mod, ops, mul_kind)
    e = exp
    while e:
        if e & 1:
            if res == ONE:
                res = cur
            else:
                res = rem(prod(res, cur, ops, mul_kind), mod, ops, mul_kind)
        e >>= 1
        if e:
            cur = rem(square(cur, ops, sq_kind), mod, ops, mul_kind)
    return res

def poly_inv_subfield(p, g, q, ops=None):
    """Inverse of p mod g over B=GF(q) using optimal addition chain for q-2 (62 or 6)."""
    if len(g) <= 1:
        return ZERO
    a = rem(p, g, ops, "bb")
    if q == 8:
        # a^6 = (a^2 * a)^2
        a2 = rem(square(a, ops, "sq_b"), g, ops, "bb")
        a3 = rem(prod(a2, a, ops, "bb"), g, ops, "bb")
        z = rem(square(a3, ops, "sq_b"), g, ops, "bb")
    else:
        # q = 64: a^62 = (a^31)^2, 31 = 1 + 2(15), 15 = 3*(1+4), 3 = 1+2
        a2 = rem(square(a, ops, "sq_b"), g, ops, "bb")
        a3 = rem(prod(a2, a, ops, "bb"), g, ops, "bb")
        a12 = rem(square(rem(square(a3, ops, "sq_b"), g, ops, "bb"), ops, "sq_b"), g, ops, "bb")
        a15 = rem(prod(a12, a3, ops, "bb"), g, ops, "bb")
        a30 = rem(square(a15, ops, "sq_b"), g, ops, "bb")
        a31 = rem(prod(a30, a, ops, "bb"), g, ops, "bb")
        z = rem(square(a31, ops, "sq_b"), g, ops, "bb")
    assert rem(prod(z, a), g) == ONE
    return z

def filtration(f, q, ops=None):
    """Square-free filtration F = G_1 * ... * G_M with G_{j+1} | G_j | (Z^q + Z).
    Optimized: uses Z^q + Z ONLY ONCE at j=1 (via rem((Z^q+Z), F)), then G_j = gcd(F_{j-1}, G_{j-1})!
    """
    out = []
    if f == ONE:
        return out
    van = (0, 1) + (0,) * (q - 2) + (1,)
    g = gcd_monic(f, rem(van, f, ops, "bb"), ops, "bb")
    assert len(g) > 1
    cur = exact(f, g, ops, "bb")
    out.append((cur, g))
    while cur != ONE:
        g = gcd_monic(cur, g, ops, "bb")
        assert len(g) > 1
        cur = exact(cur, g, ops, "bb")
        out.append((cur, g))
    return out

def strata_from_Gs(Gs, ops=None):
    """K_m = G_m / G_{m+1} for m = 1..M (pairwise coprime, F = prod K_m^m)."""
    M = len(Gs)
    return [exact(Gs[m - 1], Gs[m], ops, "bb") if m < M else Gs[M - 1] for m in range(1, M + 1)]

def trace_vector_of_monic(g, ops=None):
    """Precompute tv[b] = Tr_{B[Z]/(g)}(Z^b) for b=0..deg(g)-1 in B=GF(q)."""
    dg = len(g) - 1
    if dg == 0:
        return []
    gp = derivative(g)
    tv = [0] * dg
    for b in range(dg):
        v = coef(gp, dg - 1 - b)
        for i in range(1, b + 1):
            c = g[dg - i]
            if c and tv[b - i]:
                v ^= mul(c, tv[b - i])
            if ops is not None:
                ops.add_mul("bb", 1)
        tv[b] = v
    return tv

def poly_trace_series(a, g, count, ops=None):
    """Compute Tr_{K[Z]/(g)}(Z^b * a(Z)) for b=0..count-1.
    g is over B=GF(q), a is over K=GF(4096), so all mults with g, g' are BxK!
    """
    dg = len(g) - 1
    if dg == 0 or count == 0:
        return [0] * count
    num = rem(prod(a, derivative(g), ops, "bk"), g, ops, "bk")
    out = [0] * count
    for b in range(count):
        v = coef(num, dg - 1 - b)
        lim = min(b, dg)
        if ops is not None:
            ops.add_mul("bk", lim)
        for i in range(1, lim + 1):
            c = g[dg - i]
            if c and out[b - i]:
                v ^= mul(c, out[b - i])
        out[b] = v
    return out

def recover_from_traces(sigma, g, q, gp_inv=None, ops=None):
    """Given sigma[b] = sum_{g(u)=0} u^b T(u) for b=0..deg(g)-1, recover T mod g."""
    dg = len(g) - 1
    assert len(sigma) == dg
    u_poly = [0] * dg
    for k in range(dg):
        v = 0
        if ops is not None:
            ops.add_mul("bk", dg - k)
        for b in range(dg - k):
            c = g[k + 1 + b]
            if c and sigma[b]:
                v ^= mul(c, sigma[b])
        u_poly[k] = v
    u_poly = trim(u_poly)
    if gp_inv is None:
        gp_inv = poly_inv_subfield(derivative(g), g, q, ops)
    return rem(prod(u_poly, gp_inv, ops, "bk"), g, ops, "bk")

# --- Reference point / moment / packet utilities ---
def points_to_S(points, count=70):
    S = [0] * count
    for x, g in points:
        if not g:
            continue
        cur = g
        for i in range(count):
            S[i] ^= cur
            cur = mul(cur, x)
    return S

def points_to_DN(points):
    d = [1]
    n = [0]
    for x, g in points:
        y = [0] + d
        z = [0] + n
        for i, v in enumerate(d):
            y[i] ^= mul(x, v)
            z[i] ^= mul(x, n[i]) ^ mul(g, v)
        d, n = y, z
    return tuple(d), trim(n)

def DN_to_S(d, n, count, ops=None):
    r = len(d) - 1
    out = [0] * count
    for b in range(count):
        v = coef(n, r - 1 - b)
        lim = min(b, r)
        if ops is not None:
            ops.add_mul("kk", lim)
        for i in range(1, lim + 1):
            c = d[r - i]
            if c and out[b - i]:
                v ^= mul(c, out[b - i])
        out[b] = v
    return out

def S_to_N(d, S, ops=None):
    r = len(d) - 1
    n = [0] * r
    for k in range(r):
        v = 0
        if ops is not None:
            ops.add_mul("kk", r - k)
        for b in range(r - k):
            c = d[k + 1 + b]
            if c and S[b]:
                v ^= mul(c, S[b])
        n[k] = v
    return trim(n)

def pack_compact_105(F, Gs, Ps, Ts, q):
    """Exact R6 105-byte compact packet layout (synthesis/graded.py)."""
    r = len(F) - 1
    v = []
    z = []
    for gj, pj, tj in zip(Gs, Ps, Ts, strict=True):
        k = len(gj) - 1
        assert len(pj) <= k and len(tj) <= k
        v.extend(pj + (0,) * (k - len(pj)))
        z.extend(tj + (0,) * (k - len(tj)))
    assert len(v) == len(z) == r
    words = tuple(COORD[w] for w in (*F[:-1], *v, *z))
    if q == 64 and r == 35:
        val = sum(t << (6 * i if i < 70 else 420 + 12 * (i - 70)) for i, t in enumerate(words))
        return val.to_bytes(105, "little"), words
    return None, words

def unpack_groups_from_FPT(F, Gs, Ps, Ts, q):
    """Expand (F, P_j, T_j) to sorted R6 local groups [(u_elem, D_u, N_u)]."""
    # Find roots & multiplicities of F in B=GF(q) (purely for comparing to R6 tower6/9 tables!)
    r = len(F) - 1
    groups = []
    for u_idx in range(q):
        u = ELEM[u_idx]
        if poly_eval(F, u):
            continue
        m = next(j for j in range(1, r + 1) if hasse(F, u, j))
        du = tuple(poly_eval(Ps[m - 1 - k], u) for k in range(m)) + (1,)
        nu = trim([poly_eval(Ts[m - 1 - k], u) for k in range(m)])
        groups.append((u, du, nu))
    assert sum(len(du) - 1 for _, du, _ in groups) == r
    return groups

def encode_row(groups, h):
    x = []
    y = []
    for p, du, nu in groups:
        for j, c in enumerate(du[:-1]):
            x.append(p ^ COORD[c])
            y.append(COORD[coef(nu, j)])
    return tuple(x + y)

# ==============================================================================
# SEPARATE BASE PRODUCER: D -> (F, P_1, ..., P_M)  [explicitly separated!]
# ==============================================================================
def compute_F_norm_fold(d, q, ops=None):
    """Exact R6 t=0 additive norm folding D -> F (210 GF(4096) mults at q=64, r=35)."""
    r = len(d) - 1
    _, delta = field_params(q)
    # Build additive subspace steps eta_0 .. eta_{log2(q)-1}
    etas = []
    for b in BASIS[:q.bit_length() - 1]:
        a = b
        for y in etas:
            a = mul(a, a ^ y)
        etas.append(a)
    cur = d
    for eta in etas:
        # Linear decomposition cur(X) = A(W) + X B(W), W = X^2 + eta X
        a = ZERO
        b = ZERO
        for z in reversed(cur):
            a, b = trim((z,) + b), plus(a, scale(b, eta))  # linear in B/K
        # Fold: A^2 + eta A B + W B^2
        ab = prod(a, b, ops, "kk")
        w = scale(ab, eta)  # constant eta
        s = plus(square(a, ops, "sq_k"), trim((0,) + square(b, ops, "sq_k")))
        cur = plus(w, s)
    inv_d = inv(delta)
    # Normalize by delta^{-(r-i)}
    f = tuple(mul(c, power(inv_d, r - i)) for i, c in enumerate(cur))
    assert f[-1] == 1 and all(COORD[c] < q for c in f)
    return f

def compute_U_plain(d, q, ops=None):
    """Plain Artin-Schreier projection U = (X^q + X)/delta mod D(X).
    At q=64, r=35: literally ONE monomial remainder X^64 mod D(X)!
    """
    _, delta = field_params(q)
    r = len(d) - 1
    if r == 0:
        return ZERO
    if q < r:
        xq = (0,) * q + (1,)
    else:
        # Direct monomial remainder X^q mod D(X)
        xq = rem((0,) * q + (1,), d, ops, "kk")
    x1 = rem((0, 1), d)
    return scale(plus(xq, x1), inv(delta), ops, "kk")

def compute_Uhat(d, q, ops=None):
    """Idempotent projection U_hat = ((X^q + X)/delta)^64 mod D(X).
    Kills the nilpotent part on Y^p (p <= 35 < 64) for algebra/stratum identities.
    """
    u = compute_U_plain(d, q, ops)
    for _ in range(6):
        u = rem(square(u, ops, "sq_k"), d, ops, "kk")
    return u

def poly_compose_mod(p, u, mod, ops=None, kind="kk"):
    """Evaluate p(u) mod `mod` by Horner's rule."""
    if not p:
        return ZERO
    res = (p[-1],)
    for c in reversed(p[:-1]):
        res = rem(prod(res, u, ops, kind), mod, ops, kind)
        if c:
            res = plus(res, (c,))
    return res

def solve_linear_over_K(A, b):
    """Exact Gaussian elimination over K=GF(4096) (for reference base-producer / Krylov)."""
    n = len(b)
    mat = [row[:] + [b[i]] for i, row in enumerate(A)]
    for col in range(n):
        piv = next((r for r in range(col, n) if mat[r][col]), None)
        assert piv is not None, "singular linear system"
        mat[col], mat[piv] = mat[piv], mat[col]
        ip = inv(mat[col][col])
        mat[col] = [mul(x, ip) for x in mat[col]]
        for r in range(n):
            if r != col and mat[r][col]:
                f = mat[r][col]
                for c in range(col, n + 1):
                    mat[r][c] ^= mul(f, mat[col][c])
    return [mat[i][n] for i in range(n)]

def produce_FP_stratum(d, q):
    """Separate, root-free base producer D -> (F, Gs, Ps) via strata D^(m) = gcd(D, K_m(U_hat)).
    Demonstrates that (F, P_j) can ALSO be produced without 17 Taylor columns!
    Explicitly separated from tangent transfer cost.
    """
    g_elem, _ = field_params(q)
    r = len(d) - 1
    if r == 0:
        return ONE, [], [], {}
    ops = OpCounter(q)
    F = compute_F_norm_fold(d, q, ops)
    Gs = [gj for _, gj in filtration(F, q, ops)]
    Ks = strata_from_Gs(Gs, ops)
    M = len(Gs)
    uhat = compute_Uhat(d, q, ops)

    Pm_by_m = {}
    Dm_factors = {}
    for m in range(1, M + 1):
        Km = Ks[m - 1]
        if Km == ONE:
            continue
        cm = len(Km) - 1
        # D^(m)(X) = gcd(D(X), K_m(U_hat(X))) in K[X]
        if len([k for k in Ks if k != ONE]) == 1:
            dm_poly = d
        else:
            km_u = poly_compose_mod(Km, uhat, d, ops, "kk")
            dm_poly = gcd_monic(d, km_u, ops, "kk")
        assert len(dm_poly) - 1 == m * cm
        Dm_factors[m] = dm_poly
        if cm == 1:
            # Unique fiber of multiplicity m: K_m(Z) = Z + u!
            u_val = Km[0]
            du = translate(dm_poly, mul(g_elem, u_val))
            assert all(COORD[c] < q for c in du)
            Pm_by_m[m] = [(du[m - j],) if du[m - j] else ZERO for j in range(1, m + 1)]
        else:
            # Stratum free of rank m over B[Z]/(K_m):
            # Find unique P_{m,1},...,P_{m,m} (deg < cm) such that
            # V_m^m + sum_{j=1}^m P_{m,j}(U_m) V_m^{m-j} == 0 mod D^(m)(X).
            um = rem(uhat, dm_poly, ops, "kk")
            vm = plus(rem((0, 1), dm_poly), scale(um, g_elem, ops, "kk"))
            dim = m * cm
            # Basis columns: U_m^b * V_m^k mod dm_poly for k=0..m-1, b=0..cm-1
            u_pows = [ONE]
            for _ in range(1, cm):
                u_pows.append(rem(prod(u_pows[-1], um, ops, "kk"), dm_poly, ops, "kk"))
            v_pows = [ONE]
            for _ in range(1, m + 1):
                v_pows.append(rem(prod(v_pows[-1], vm, ops, "kk"), dm_poly, ops, "kk"))
            cols = []
            for k in range(m):
                for b in range(cm):
                    el = rem(prod(u_pows[b], v_pows[k], ops, "kk"), dm_poly, ops, "kk")
                    cols.append([coef(el, row) for row in range(dim)])
            A = [[cols[c][row] for c in range(dim)] for row in range(dim)]
            rhs = [coef(v_pows[m], row) for row in range(dim)]
            sol = solve_linear_over_K(A, rhs)
            ops.add_mul("kk", dim * dim * dim // 3)  # explicit Gaussian elimination charge
            # sol[k*cm + b] is [Z^b] P_{m, m-k}(Z)
            p_list = []
            for j in range(1, m + 1):
                k = m - j
                pj = trim(sol[k * cm : (k + 1) * cm])
                assert all(COORD[c] < q for c in pj)
                p_list.append(pj)
            Pm_by_m[m] = p_list

    # CRT recombine P_j mod G_j from P_{m, j} mod K_m (m >= j)
    Ps = []
    for j in range(1, M + 1):
        gj = Gs[j - 1]
        pj = ZERO
        for m in range(j, M + 1):
            Km = Ks[m - 1]
            if Km == ONE:
                continue
            piece = Pm_by_m[m][j - 1]
            if not piece:
                continue
            if Km == gj:
                pj = plus(pj, piece)
            else:
                cof = exact(gj, Km, ops, "bb")
                idem = prod(cof, poly_inv_subfield(rem(cof, Km, ops, "bb"), Km, q, ops), ops, "bb")
                pj = plus(pj, rem(prod(piece, idem, ops, "bb"), gj, ops, "bb"))
        Ps.append(pj)
    return F, Gs, Ps, dict(ops=ops.to_dict(), strata_count=len(Dm_factors))

# ==============================================================================
# REFORMULATION A (OPTIMIZED): Direct S[0..69] -> T_j and D-free Inverse T_j -> S[0..69]
#   - Uses PLAIN U = (X^q + X)/delta mod D (1 monomial remainder, 0 extra squarings!)
#   - Fixed baby-step/giant-step (s=6: <=5 baby + <=5 giant steps for ALL partitions!)
#   - Untranslated-stratum Step B (order-m recurrence over K_m, ZERO binomial sums!)
# ==============================================================================
def shift_bivar_monic(D_bivar, g_elem, Km, ops=None, is_subfield=True):
    """Translate monic/general polynomial sum_{k} c_k(Z) Y^k by Y -> X + gamma*Z in (K[Z]/(Km))[X]."""
    deg = len(D_bivar) - 1
    if deg < 0:
        return []
    gz = rem((0, g_elem), Km)
    gz_pows = [ONE]
    for _ in range(1, deg + 1):
        gz_pows.append(rem(prod(gz_pows[-1], gz, ops, "kk"), Km, ops, "bk"))
    out = [ZERO] * (deg + 1)
    mul_kind = "bk" if is_subfield else "kk"
    for k in range(deg + 1):
        acc = ZERO
        for i in range(k, deg + 1):
            if (i & k) == k and D_bivar[i]:
                if i == k:
                    acc = plus(acc, D_bivar[i])
                else:
                    acc = plus(acc, rem(prod(D_bivar[i], gz_pows[i - k], ops, mul_kind), Km, ops, "bk"))
        out[k] = acc
    return out

def transpose_mul_mod_D(a, S_vec, d, ops=None):
    """Apply (a * Lambda) to moment vector S_vec[0..r-1] on K[X]/(D)."""
    r = len(d) - 1
    S_ext = list(S_vec)
    # In Barrett/evaluation model, extending S[0..r-1] to S[0..2r-2] via D takes 2 poly muls of len r
    # (N = [D * S]_{>=0}, then S_ext = [N * D_rev^{-1}]); middle product with a takes 2r-1 products.
    if ops is not None:
        sb_ext = (r - 1) * r
        ev_ext = min(sb_ext, 2 * (2 * r - 1))
        ops.add_mul("kk", sb_ext, ev_ext)
    while len(S_ext) < 2 * r - 1:
        b = len(S_ext)
        v = 0
        for i in range(1, r + 1):
            c = d[r - i]
            if c and S_ext[b - i]:
                v ^= mul(c, S_ext[b - i])
        S_ext.append(v)
    out = [0] * r
    la = len(a)
    if ops is not None:
        sb_mp = r * la
        ev_mp = min(sb_mp, r + la - 1)  # transposed middle product (Bostan-Lecerf-Schost 2003)
        ops.add_mul("kk", sb_mp, ev_mp)
    for k in range(r):
        v = 0
        for i, c in enumerate(a):
            if c and S_ext[i + k]:
                v ^= mul(c, S_ext[i + k])
        out[k] = v
    return out

def forward_A_direct_S(S_full, d, F, Ps, q, baby_step=6):
    """DIRECT S -> (T_1, ..., T_M) using PLAIN U = (X^q+X)/delta mod D,
    baby-step/giant-step power projection (s=6), and untranslated-stratum Step B.
    Separates filtration F -> (G_j, K_m) cost explicitly into ops_filt!
    """
    g_elem, _ = field_params(q)
    r = len(d) - 1
    ops_filt = OpCounter(q)
    ops_A = OpCounter(q)
    ops_B = OpCounter(q)
    if r == 0:
        return [], dict(ops_filt=ops_filt.to_dict(), ops_A=ops_A.to_dict(), ops_B=ops_B.to_dict(),
                        total_muls=0, total_eval=0, giant_steps=0, baby_steps=0, M=0, d1=0, strata=0)

    Gs = [gj for _, gj in filtration(F, q, ops_filt)]
    Ks = strata_from_Gs(Gs, ops_filt)
    M = len(Gs)
    ds = [len(gj) - 1 for gj in Gs]
    d1 = ds[0]

    # Step A0: Charge Newton precomputation of D_rev^{-1} mod t^r once in eval model (~4*r)
    if r > 1:
        ops_A.add_mul("kk", 0, 4 * r)

    # Step A1: PLAIN U = (X^q + X)/delta mod D (ONE monomial reduction at q=64!)
    u_plain = compute_U_plain(d, q, ops_A)

    # Step A2: Baby steps U^0, ..., U^s mod D (s <= 6)
    s = min(baby_step, d1)
    babies = [ONE]
    for _ in range(1, s + 1):
        babies.append(rem(prod(babies[-1], u_plain, ops_A, "kk"), d, ops_A, "kk"))

    # Extend S only if len(S_full) < r + M - 1 (at q=64, S[0..69] already has 70 >= 69!)
    S_ext = list(S_full)
    while len(S_ext) < r + M - 1:
        b = len(S_ext)
        v = 0
        ops_A.add_mul("kk", r)
        for i in range(1, r + 1):
            c = d[r - i]
            if c and S_ext[b - i]:
                v ^= mul(c, S_ext[b - i])
        S_ext.append(v)

    # Step A3: Compute 35 staircase moments L_{k, b} = Lambda_S(U^b * X^k)
    L = []
    giant_steps = 0
    for k in range(M):
        dk = ds[k]
        row = [0] * dk
        cur_mom = S_ext[k : k + r]
        b = 0
        while b < dk:
            for a in range(min(s, dk - b)):
                poly_a = babies[a]
                if a > 0:
                    ops_A.add_mul("kk", len(poly_a))
                val = 0
                for i, c in enumerate(poly_a):
                    if c and cur_mom[i]:
                        val ^= mul(c, cur_mom[i])
                row[b + a] = val
            b += s
            if b < dk:
                cur_mom = transpose_mul_mod_D(babies[s], cur_mom, d, ops_A)
                giant_steps += 1
        L.append(row)

    # Step B: Untranslated-stratum triangular recovery (NO binomial loops, NO idempotents!)
    # Precompute untranslated stratum locators D_m^{untr}(Z, X) = D_m(Z, X + gamma*Z)
    active_m = [m for m in range(1, M + 1) if Ks[m - 1] != ONE]
    P_untr = {}  # P_untr[m] = [p_{m,1}^{untr}, ..., p_{m,m}^{untr}] in K[Z]/(K_m)
    for m in active_m:
        Km = Ks[m - 1]
        Dm = [rem(Ps[m - 1 - k], Km, ops_B, "bb") for k in range(m)] + [ONE]
        Dm_u = shift_bivar_monic(Dm, g_elem, Km, ops_B, is_subfield=True)
        # Coefficient of X^{m-a} is Dm_u[m-a] for a=1..m
        P_untr[m] = [Dm_u[m - a] for a in range(1, m + 1)]

    # Precompute G_j'^{-1} mod G_j (only when G_j changes!)
    gp_invs = {}
    for gj in Gs:
        if gj not in gp_invs:
            gp_invs[gj] = poly_inv_subfield(derivative(gj), gj, q, ops_B)

    r_hist = {m: [] for m in active_m}  # r_hist[m][k] in K[Z]/(K_m)
    T_untr = []  # T_untr[k] in K[Z]/(G_{k+1})
    for k in range(M):
        dk = ds[k]
        r_pred = {}
        pred_tr = [0] * dk
        for m in active_m:
            Km = Ks[m - 1]
            acc = ZERO
            lim = min(k, m)
            for a in range(1, lim + 1):
                pa = P_untr[m][a - 1]
                prev = r_hist[m][k - a]
                if pa and prev:
                    acc = plus(acc, rem(prod(pa, prev, ops_B, "kk"), Km, ops_B, "bk"))
            r_pred[m] = acc
            if acc:
                tr_m = poly_trace_series(acc, Km, dk, ops_B)
                for b in range(dk):
                    pred_tr[b] ^= tr_m[b]
        sigma = [L[k][b] ^ pred_tr[b] for b in range(dk)]
        Tj_u = recover_from_traces(sigma, Gs[k], q, gp_invs[Gs[k]], ops_B)
        T_untr.append(Tj_u)
        for m in active_m:
            if m >= k + 1:
                Km = Ks[m - 1]
                r_hist[m].append(plus(r_pred[m], rem(Tj_u, Km, ops_B, "bk")))
            else:
                r_hist[m].append(r_pred[m])

    # Translate N_m^{untr}(Z, X) -> N_m(Z, Y) = N_m^{untr}(Z, Y + gamma*Z) per stratum, then CRT to G_j
    Nm_by_m = {}
    for m in active_m:
        Km = Ks[m - 1]
        Nm_u = [rem(T_untr[m - 1 - k], Km, ops_B, "bk") for k in range(m)]
        Nm_by_m[m] = shift_bivar_monic(Nm_u, g_elem, Km, ops_B, is_subfield=False)

    Ts = []
    for j in range(1, M + 1):
        gj = Gs[j - 1]
        tj = ZERO
        for m in active_m:
            if m < j:
                continue
            Km = Ks[m - 1]
            piece = Nm_by_m[m][m - j] if (m - j) < len(Nm_by_m[m]) else ZERO
            if not piece:
                continue
            if Km == gj:
                tj = plus(tj, piece)
            else:
                cof = exact(gj, Km, ops_B, "bb")
                idem = prod(cof, poly_inv_subfield(rem(cof, Km, ops_B, "bb"), Km, q, ops_B), ops_B, "bb")
                tj = plus(tj, rem(prod(piece, idem, ops_B, "bk"), gj, ops_B, "bk"))
        Ts.append(tj)
    return Ts, dict(ops_filt=ops_filt.to_dict(), ops_A=ops_A.to_dict(), ops_B=ops_B.to_dict(),
                    total_muls=ops_A.total_muls() + ops_B.total_muls(),
                    total_eval=ops_A.total_eval() + ops_B.total_eval(),
                    giant_steps=giant_steps, baby_steps=s, M=M, d1=d1, strata=len(active_m))

def inverse_A_stratum_to_S(F, Ps, Ts, q, count, baby_step=6):
    """D-FREE, ROOT-FREE Inverse (F, P_j, T_j) -> S[0..count-1] via untranslated stratum recurrence:
        S_k = sum_m Tr_{K_m}( r_{m, k}(Z) )   (ONLY 0-th trace, ZERO binomial loops!)
    On the m=1 stratum, uses Shoup / Bostan-Lecerf-Schost baby-step/giant-step power projection!
    Separates filtration cost F -> (G_j, K_m) explicitly into ops_filt.
    """
    g_elem, _ = field_params(q)
    r = len(F) - 1
    ops_filt = OpCounter(q)
    ops = OpCounter(q)
    if r == 0:
        return [0] * count, dict(ops=ops.to_dict(), ops_filt=ops_filt.to_dict())
    Gs = [gj for _, gj in filtration(F, q, ops_filt)]
    Ks = strata_from_Gs(Gs, ops_filt)
    M = len(Gs)
    active_m = [m for m in range(1, M + 1) if Ks[m - 1] != ONE]

    S = [0] * count
    for m in active_m:
        Km = Ks[m - 1]
        cm = len(Km) - 1
        Dm = [rem(Ps[m - 1 - k], Km, ops, "bb") for k in range(m)] + [ONE]
        Nm = [rem(Ts[m - 1 - k], Km, ops, "bk") for k in range(m)]
        Dm_u = shift_bivar_monic(Dm, g_elem, Km, ops, is_subfield=True)
        Nm_u = shift_bivar_monic(Nm, g_elem, Km, ops, is_subfield=False)
        P_u = [Dm_u[m - a] for a in range(1, m + 1)]
        T_u = [Nm_u[m - a] if (m - a) < len(Nm_u) else ZERO for a in range(1, m + 1)]
        tv = trace_vector_of_monic(Km, ops)

        if m == 1 and count > baby_step + 1 and cm > 1:
            # Power projection for Tr_{K_1}( T_u[0] * X_1^k ) with X_1 = P_u[0] mod K_1!
            x1 = P_u[0]
            s = min(baby_step, count)
            xb = [ONE]
            for _ in range(1, s + 1):
                xb.append(rem(prod(xb[-1], x1, ops, "kk"), Km, ops, "bk"))
            # Dual giant steps on cur_t = T_u[0] * X_1^{c*s} mod K_1,
            # or simpler: precompute trace_vec of (cur_t * xb[a]) via transposed mul!
            # Direct BSGS: precompute Tr_{K_1}(Z^j * xb[a])? Even simpler:
            # Compute cur_t = T_u[0], then for each block c: Tr(cur_t * xb[a]) = sum_i cur_t[i] * Tr(Z^i * xb[a])!
            # Actually: Tr( (cur_t * xb[a]) ) = < cur_t_dual, xb[a] > where cur_t_dual[i] = Tr(Z^i * cur_t)!
            # Computing cur_t_dual = poly_trace_series(cur_t, Km, cm) takes ONE Bk poly mul mod Km!
            cur_t = T_u[0]
            k = 0
            while k < count:
                if cur_t:
                    # Precompute lambda(Z^i) = Tr_{K_1}(Z^i * cur_t) for i=0..cm-1 (length cm!)
                    dual_vec = poly_trace_series(cur_t, Km, cm, ops)
                    for a in range(min(s, count - k)):
                        pa = xb[a]
                        if a > 0:
                            ops.add_mul("kk", len(pa))
                        v = 0
                        for i, c in enumerate(pa):
                            if c and dual_vec[i]:
                                v ^= mul(c, dual_vec[i])
                        S[k + a] ^= v
                k += s
                if k < count and cur_t:
                    cur_t = rem(prod(cur_t, xb[s], ops, "kk"), Km, ops, "bk")
        else:
            r_hist = []
            for k in range(count):
                acc = T_u[k] if k < m else ZERO
                lim = min(k, m)
                for a in range(1, lim + 1):
                    if P_u[a - 1] and r_hist[k - a]:
                        acc = plus(acc, rem(prod(P_u[a - 1], r_hist[k - a], ops, "kk"), Km, ops, "bk"))
                r_hist.append(acc)
                if acc:
                    ops.add_mul("bk", len(acc))
                    v = 0
                    for b, c in enumerate(acc):
                        if c and tv[b]:
                            v ^= mul(c, tv[b])
                    S[k] ^= v
    return S, dict(ops=ops.to_dict(), ops_filt=ops_filt.to_dict())

# ==============================================================================
# REFORMULATION B (OPTIMIZED): Lazard Stratum Residue + 6-mul Addition-Chain Inverse
# ==============================================================================
def bivar_mul_mod(A, B, Km, Dm, ops=None):
    m = len(Dm) - 1
    if not A or not B:
        return []
    raw = [ZERO] * (len(A) + len(B) - 1)
    for i, a in enumerate(A):
        if not a:
            continue
        for j, b in enumerate(B):
            if b:
                raw[i + j] = plus(raw[i + j], rem(prod(a, b, ops, "kk"), Km, ops, "bk"))
    for deg in range(len(raw) - 1, m - 1, -1):
        lead = raw[deg]
        if lead:
            for j in range(m):
                if Dm[j]:
                    raw[deg - m + j] = plus(raw[deg - m + j], rem(prod(lead, Dm[j], ops, "bk"), Km, ops, "bk"))
            raw[deg] = ZERO
    res = raw[:m]
    while res and not res[-1]:
        res.pop()
    return res

def bivar_sq_mod(A, Km, Dm, ops=None):
    m = len(Dm) - 1
    if not A:
        return []
    raw = [ZERO] * (2 * len(A) - 1)
    for i, a in enumerate(A):
        if a:
            raw[2 * i] = rem(square(a, ops, "sq_k"), Km, ops, "bk")
    for deg in range(len(raw) - 1, m - 1, -1):
        lead = raw[deg]
        if lead:
            for j in range(m):
                if Dm[j]:
                    raw[deg - m + j] = plus(raw[deg - m + j], rem(prod(lead, Dm[j], ops, "bk"), Km, ops, "bk"))
            raw[deg] = ZERO
    res = raw[:m]
    while res and not res[-1]:
        res.pop()
    return res

def bivar_inv_straight_line(A, q, Km, Dm, ops=None):
    """Exact straight-line inverse A^{64*(q^2-1)-1} mod (Km, Dm) using optimal addition chain:
    q=64: 6 bivar mults + 17 bivar squarings  (4094*64 + 63 = 262079)
    q=8:  5 bivar mults + 11 bivar squarings  (62*64 + 63 = 4031)
    ZERO Euclidean branches, ZERO zero-divisor checks, handles arbitrary padding Y^p (p<=35<64)!
    """
    if A == [ONE]:
        return [ONE]
    a2 = bivar_sq_mod(A, Km, Dm, ops)
    t2 = bivar_mul_mod(a2, A, Km, Dm, ops)            # a^3  (1 sq, 1 mul)
    t2_4 = bivar_sq_mod(bivar_sq_mod(t2, Km, Dm, ops), Km, Dm, ops)
    t4 = bivar_mul_mod(t2_4, t2, Km, Dm, ops)         # a^15 (3 sq, 2 mul)
    t5 = bivar_mul_mod(bivar_sq_mod(t4, Km, Dm, ops), A, Km, Dm, ops)  # a^31 (4 sq, 3 mul)
    s62 = bivar_sq_mod(t5, Km, Dm, ops)               # a^62 (5 sq, 3 mul)
    t6 = bivar_mul_mod(s62, A, Km, Dm, ops)           # a^63 (5 sq, 4 mul)
    if q == 8:
        cur = s62
        for _ in range(6):
            cur = bivar_sq_mod(cur, Km, Dm, ops)      # a^{62*64} (11 sq, 4 mul)
        res = bivar_mul_mod(cur, t6, Km, Dm, ops)     # a^{4031}  (11 sq, 5 mul)
    else:
        cur = t6
        for _ in range(6):
            cur = bivar_sq_mod(cur, Km, Dm, ops)      # a^{63*64}
        u = bivar_mul_mod(cur, s62, Km, Dm, ops)      # a^{4094}  (11 sq, 5 mul)
        for _ in range(6):
            u = bivar_sq_mod(u, Km, Dm, ops)          # a^{4094*64}
        res = bivar_mul_mod(u, t6, Km, Dm, ops)       # a^{262079} (17 sq, 6 mul)
    assert bivar_mul_mod(A, res, Km, Dm) == [ONE]
    return res

def bivar_div_exact_monic(P, Dm, Km, ops=None):
    m = len(Dm) - 1
    a = [rem(c, Km, ops, "bk") for c in P]
    if len(a) <= m:
        assert all(not c for c in a)
        return []
    q_out = [ZERO] * (len(a) - m)
    for i in range(len(q_out) - 1, -1, -1):
        lead = a[i + m]
        if lead:
            q_out[i] = lead
            for j in range(m + 1):
                if Dm[j]:
                    a[i + j] = plus(a[i + j], rem(prod(lead, Dm[j], ops, "bk"), Km, ops, "bk"))
    assert all(not c for c in a[:m])
    while q_out and not q_out[-1]:
        q_out.pop()
    return q_out

def shift_poly_to_bivar(p, g_elem, Km, ops=None):
    deg = len(p) - 1
    if deg < 0:
        return []
    gz = rem((0, g_elem), Km)
    gz_pows = [ONE]
    for _ in range(1, deg + 1):
        gz_pows.append(rem(prod(gz_pows[-1], gz, ops, "kk"), Km, ops, "bk"))
    out = [ZERO] * (deg + 1)
    for k in range(deg + 1):
        acc = ZERO
        for i in range(k, deg + 1):
            if (i & k) == k and p[i]:
                acc = plus(acc, scale(gz_pows[i - k], p[i], ops, "kk"))
        out[k] = acc
    return out

def forward_B_stratum_residue(d, n, F, Ps, q):
    """DIRECT N -> (T_1, ..., T_M) via Lazard multiplicity strata K_m and
    6-mul (q=64) / 5-mul (q=8) straight-line modular inversion E_m^{-1} mod D_m.
    Separates filtration cost F -> (G_j, K_m) explicitly into ops_filt.
    """
    g_elem, _ = field_params(q)
    r = len(d) - 1
    ops_filt = OpCounter(q)
    ops = OpCounter(q)
    if r == 0:
        return [], dict(ops=ops.to_dict(), ops_filt=ops_filt.to_dict())
    Gs = [gj for _, gj in filtration(F, q, ops_filt)]
    Ks = strata_from_Gs(Gs, ops_filt)
    M = len(Gs)
    active_m = [m for m in range(1, M + 1) if Ks[m - 1] != ONE]

    Nm_by_m = {}
    for m in active_m:
        Km = Ks[m - 1]
        Dm = [rem(Ps[m - 1 - k], Km, ops, "bb") for k in range(m)] + [ONE]
        D_shift = shift_poly_to_bivar(d, g_elem, Km, ops)
        Em = bivar_div_exact_monic(D_shift, Dm, Km, ops)
        Em_red = bivar_mul_mod(Em, [ONE], Km, Dm, ops)
        Em_inv = bivar_inv_straight_line(Em_red, q, Km, Dm, ops)
        N_shift = shift_poly_to_bivar(n, g_elem, Km, ops)
        Nm_by_m[m] = bivar_mul_mod(N_shift, Em_inv, Km, Dm, ops)

    Ts = []
    for j in range(1, M + 1):
        gj = Gs[j - 1]
        tj = ZERO
        for m in active_m:
            if m < j:
                continue
            Km = Ks[m - 1]
            piece = Nm_by_m[m][m - j] if (m - j) < len(Nm_by_m[m]) else ZERO
            if not piece:
                continue
            if Km == gj:
                tj = plus(tj, piece)
            else:
                cof = exact(gj, Km, ops, "bb")
                idem = prod(cof, poly_inv_subfield(rem(cof, Km, ops, "bb"), Km, q, ops), ops, "bb")
                tj = plus(tj, rem(prod(piece, idem, ops, "bk"), gj, ops, "bk"))
        Ts.append(tj)
    return Ts, dict(ops=ops.to_dict(), ops_filt=ops_filt.to_dict())

# ==============================================================================
# REFORMULATION C: D-FREE Lazard Grobner Basis & Krylov S[0..34] <-> T_j
# ==============================================================================
def build_MX_from_FP(F, Ps, q):
    g_elem, _ = field_params(q)
    r = len(F) - 1
    Gs = [gj for _, gj in filtration(F, q)]
    M = len(Gs)
    ds = [len(gj) - 1 for gj in Gs]
    g1 = Gs[0]
    Es = [ONE if gj == g1 else plus(ONE, poly_pow_mod(gj, q - 1, g1)) for gj in Gs]
    P_hat = [rem(prod(Es[j], Ps[j]), g1) for j in range(M)]
    idx = {}
    cur = 0
    for k in range(M):
        for b in range(ds[k]):
            idx[(k, b)] = cur
            cur += 1
    assert cur == r

    def reduce_vec(polys):
        p = list(polys) + [ZERO] * max(0, M + 1 - len(polys))
        for k in range(M, -1, -1):
            if not p[k]:
                continue
            gk1 = Gs[k] if k < M else ONE
            qk, rk = divmod_monic(p[k], gk1)
            p[k] = rk
            if qk and k > 0:
                base = prod(qk, gk1)
                for j in range(1, k + 1):
                    p[k - j] = plus(p[k - j], prod(base, P_hat[j - 1]))
        vec = [0] * r
        for k in range(M):
            for b in range(ds[k]):
                vec[idx[(k, b)]] = coef(p[k], b)
        return vec

    MX = [[0] * r for _ in range(r)]
    for k in range(M):
        for b in range(ds[k]):
            col = idx[(k, b)]
            polys = [ZERO] * (M + 1)
            polys[k] = (0,) * (b + 1) + (g_elem,)
            polys[k + 1] = (0,) * b + (1,)
            v = reduce_vec(polys)
            for row in range(r):
                MX[row][col] = v[row]
    return MX, idx, Gs, ds, Es, P_hat

def forward_C_Dfree(S_low, F, Ps, q):
    """STRICT 840-bit boundary forward map: uses ONLY S[0..r-1] and (F, P_j),
    with ZERO D(X) and ZERO S[r..2r-1]!
    """
    r = len(F) - 1
    if r == 0:
        return [], ONE
    MX, idx, Gs, ds, Es, P_hat = build_MX_from_FP(F, Ps, q)
    # Build Krylov rows K_mat[i] = M_X^i * e_0
    cur = [0] * r
    cur[0] = 1
    K_mat = []
    for _ in range(r):
        K_mat.append(cur[:])
        nxt = [0] * r
        for row in range(r):
            acc = 0
            mr = MX[row]
            for col in range(r):
                if mr[col] and cur[col]:
                    acc ^= mul(mr[col], cur[col])
            nxt[row] = acc
        cur = nxt
    # Reconstruct D(X) from M_X^r * e_0 = sum d[i] M_X^i * e_0 (for verification!)
    K_T = [[K_mat[c][row] for c in range(r)] for row in range(r)]
    d_coeffs = solve_linear_over_K(K_T, cur)
    D_rec = tuple(d_coeffs) + (1,)

    # Solve K_mat * m_vec = S_low -> staircase moments M_{k, b} = Lambda_S(U^b V^k)
    m_vec = solve_linear_over_K(K_mat, list(S_low[:r]))

    # Recover (T_1, ..., T_M) triangularly from M_{k, b} in K[Z]/(G_1)
    g1 = Gs[0]
    M = len(Gs)
    s_polys = []
    Ts = []
    for k in range(M):
        s_pred = ZERO
        for a in range(1, k + 1):
            s_pred = plus(s_pred, rem(prod(P_hat[a - 1], s_polys[k - a]), g1))
        pred_tr = poly_trace_series(s_pred, g1, ds[k])
        sigma = [m_vec[idx[(k, b)]] ^ pred_tr[b] for b in range(ds[k])]
        Tj = recover_from_traces(sigma, Gs[k], q)
        Ts.append(Tj)
        s_polys.append(plus(s_pred, rem(prod(Es[k], Tj), g1)))
    return Ts, D_rec

# ==============================================================================
# FOUR DECISIVE FINITE COUNTEREXAMPLES
# ==============================================================================
def verify_counterexamples():
    results = {}

    # Counterexample 1a: Identical F(Z) and identical S[0..34] at m=1 (35 distinct fibers!),
    # yet DIFFERENT T_1(Z) -> proves NO formula S[0..34] -> T_j can depend on F alone without P_j!
    xs_a = [ELEM[(i << 6) + 1] for i in range(1, 36)]
    xs_b = [ELEM[(i << 6) + (2 if i == 1 else 1)] for i in range(1, 36)]
    # Pick target S_target = [1, 0, ..., 0] (Lagrange weights g_x = 1/D'(x) != 0 on BOTH!)
    # Wait: S_0=1, S_1=...=S_33=0, S_34=? Actually N=1 gives S_0=...=S_33=0, S_34=1!
    # Solve Vandermonde for a fixed S_target = [1, 2, 3, ..., 35] on BOTH supports!
    def solve_weights_for_S(xs, S_target):
        r = len(xs)
        V = [[power(xs[j], i) for j in range(r)] for i in range(r)]
        return solve_linear_over_K(V, S_target)
    S_tgt = [1 + (73 * i) % 4095 for i in range(35)]
    ga = solve_weights_for_S(xs_a, S_tgt)
    gb = solve_weights_for_S(xs_b, S_tgt)
    assert all(ga) and all(gb)
    pts_a = list(zip(xs_a, ga))
    pts_b = list(zip(xs_b, gb))
    Sa, Sb = points_to_S(pts_a, 70), points_to_S(pts_b, 70)
    da, na = points_to_DN(pts_a)
    db, nb = points_to_DN(pts_b)
    Fa, Gsa, Psa, _ = produce_FP_stratum(da, 64)
    Fb, Gsb, Psb, _ = produce_FP_stratum(db, 64)
    Ta, _ = forward_A_direct_S(Sa, da, Fa, Psa, 64)
    Tb, _ = forward_A_direct_S(Sb, db, Fb, Psb, 64)
    assert Sa[:35] == Sb[:35] and Fa == Fb and Psa != Psb and Ta != Tb and Sa[35:] != Sb[35:]
    results["cx1a_same_F_same_S35_m1_diff_T1"] = dict(
        k=35, max_m=1, same_F=True, same_S0_34=True, diff_S35_69=True,
        diff_P1=True, diff_T1=True,
        F_sha=sha_bytes(np.array(Fa, "<u2").tobytes()),
        S35_sha=sha_bytes(np.array(Sa[:35], "<u2").tobytes()),
        T1_a_sha=sha_bytes(np.array(Ta[0], "<u2").tobytes()),
        T1_b_sha=sha_bytes(np.array(Tb[0], "<u2").tobytes()),
    )

    # Counterexample 1b: Identical F(Z), identical P_1..P_15, AND identical N(X)=1 (valid k=35!),
    # differing ONLY in P_16 (a 16-coset shift on fiber u=1), yet DIFFERENT T_1..T_19 on fiber u=2!
    xs_u2 = [ELEM[(2 << 6) + i] for i in range(19)]
    xs_c1 = [ELEM[(1 << 6) + i] for i in range(16)] + xs_u2
    xs_c2 = [ELEM[(1 << 6) + 16 + i] for i in range(16)] + xs_u2
    def lagrange_N1(xs):
        out = []
        for x in xs:
            k = 1
            for y in xs:
                if x != y:
                    k = mul(k, x ^ y)
            out.append((x, inv(k)))
        return out
    pts_c1, pts_c2 = lagrange_N1(xs_c1), lagrange_N1(xs_c2)
    dc1, nc1 = points_to_DN(pts_c1)
    dc2, nc2 = points_to_DN(pts_c2)
    assert nc1 == ONE and nc2 == ONE
    Fc1, Gsc1, Psc1, _ = produce_FP_stratum(dc1, 64)
    Fc2, Gsc2, Psc2, _ = produce_FP_stratum(dc2, 64)
    Tc1, _ = forward_B_stratum_residue(dc1, nc1, Fc1, Psc1, 64)
    Tc2, _ = forward_B_stratum_residue(dc2, nc2, Fc2, Psc2, 64)
    assert Fc1 == Fc2 and Psc1[:15] == Psc2[:15] and Psc1[15] != Psc2[15] and Psc1[16:] == Psc2[16:]
    diff_T_layers = [j + 1 for j in range(len(Tc1)) if Tc1[j] != Tc2[j]]
    assert len(diff_T_layers) >= 1 and Tc1 != Tc2
    results["cx1b_same_F_same_N_same_P1_15_diff_P16"] = dict(
        k=35, fibers=[16, 19], same_F=True, same_N="N(X)=1",
        same_P_layers="1..15 and 17..19", changed_P_layer=16,
        changed_T_layers=diff_T_layers,
        num_changed_T_layers=len(diff_T_layers),
    )

    # Counterexample 2: Zero-padding nilpotency (p >= 2) kills naive U = pi(X) mod D
    # for G_1(U)==0 and kills naive E_m^{q^2-2}, while plain U STILL works in Lambda_S(U^b X^k)!
    pts_pad = [(0, 0)] * 20 + [(ELEM[(1 << 6) + i], 1 + i) for i in range(15)]
    dp, np_ = points_to_DN(pts_pad)
    Sp = points_to_S(pts_pad, 70)
    Fp, Gsp, Psp, _ = produce_FP_stratum(dp, 64)
    u_plain = compute_U_plain(dp, 64)
    u_hat = compute_Uhat(dp, 64)
    g1_of_uplain = poly_compose_mod(Gsp[0], u_plain, dp)
    g1_of_uhat = poly_compose_mod(Gsp[0], u_hat, dp)
    assert g1_of_uplain != ZERO and g1_of_uhat == ZERO
    # Check naive E_m^{4094} fails on stratum m=20 (zero fiber with p=20 padding zeros!)
    Ks_p = strata_from_Gs(Gsp)
    K20 = Ks_p[19]
    D20 = [rem(Psp[19 - k], K20) for k in range(20)] + [ONE]
    E20 = bivar_div_exact_monic(shift_poly_to_bivar(dp, gamma, K20), D20, K20)
    E20_red = bivar_mul_mod(E20, [ONE], K20, D20)
    # Compute E20_red^{4094}
    def bivar_pow_naive(A, e, Km, Dm):
        res = [ONE]; cur = A
        while e:
            if e & 1: res = bivar_mul_mod(res, cur, Km, Dm)
            e >>= 1
            if e: cur = bivar_sq_mod(cur, Km, Dm)
        return res
    naive_prod = bivar_mul_mod(E20_red, bivar_pow_naive(E20_red, 4094, K20, D20), K20, D20)
    fixed_inv = bivar_inv_straight_line(E20_red, 64, K20, D20)
    fixed_prod = bivar_mul_mod(E20_red, fixed_inv, K20, D20)
    assert naive_prod != [ONE] and fixed_prod == [ONE]
    # Meanwhile plain U STILL passes forward_A_direct_S!
    Tp_A, _ = forward_A_direct_S(Sp, dp, Fp, Psp, 64)
    Tp_B, _ = forward_B_stratum_residue(dp, np_, Fp, Psp, 64)
    assert Tp_A == Tp_B
    results["cx2_zero_padding_nilpotency_p20"] = dict(
        padding_p=20, G1_of_plain_U_is_zero=False, G1_of_Uhat_is_zero=True,
        naive_E_pow_4094_is_inverse=False, fixed_E_pow_262079_is_inverse=True,
        plain_U_still_exact_for_Lambda_S=True,
    )

    # Counterexample 3: Real root v=0 in nonzero prefix u!=0 drops degree of reciprocal D_u(W)
    pts_v0 = [(0, 0)] * 33 + [(ELEM[3 << 6], 777), (ELEM[(3 << 6) + 5], 888)]
    dv0, nv0 = points_to_DN(pts_v0)
    Fv0, Gsv0, Psv0, _ = produce_FP_stratum(dv0, 64)
    Tv0, _ = forward_B_stratum_residue(dv0, nv0, Fv0, Psv0, 64)
    grps_v0 = unpack_groups_from_FPT(Fv0, Gsv0, Psv0, Tv0, 64)
    u3, d3, n3 = next(g for g in grps_v0 if g[0] == ELEM[3])
    # D_u(Y) = Y(Y+5) -> reciprocal W^2 D_u(W^{-1}) = 1 + 5 W (degree 1 < m=2!)
    # N_u(Y) = T_1 Y + T_2 with T_2 = N_u(0) = 777 * 5 != 0 -> W^2 N_u(W^{-1}) = T_1 W + T_2 W^2 (degree 2!)
    d3_rec = trim(tuple(reversed(d3)))
    n3_rec = trim((0,) + tuple(reversed(n3)))
    assert len(d3_rec) - 1 == 1 and len(n3_rec) - 1 == 2 and n3[0] == mul(777, ELEM[5])
    results["cx3_nonzero_prefix_v0_reciprocal_drop"] = dict(
        u_coord=3, m=2, deg_D_reciprocal=len(d3_rec) - 1, deg_N_reciprocal=len(n3_rec) - 1,
        T_m_lost_by_reciprocal_mod=n3[0],
        preserved_by_our_identities=True,
    )
    return results

# ==============================================================================
# COHORT LOADING (READ-ONLY WITH MANDATORY SHA-256 VERIFICATION!)
# ==============================================================================
def load_verified_r6_cohorts():
    t_info = json.loads((R6 / "receipts" / "tower.json").read_text(encoding="utf-8-sig"))["VERIFIED"]
    r_info = json.loads((R6 / "receipts" / "root_join.json").read_text(encoding="utf-8-sig"))["VERIFIED"]
    n_info = json.loads((R6 / "receipts" / "norm.json").read_text(encoding="utf-8-sig"))["VERIFIED"]
    assert tuple(BASIS) == tuple(t_info["basis"])

    # Verify tower6.npy and tower9.npy SHA-256 BEFORE reading rows!
    t6 = np.load(R6 / "tmp" / "tower6.npy", allow_pickle=False, mmap_mode="r")
    t9 = np.load(R6 / "tmp" / "tower9.npy", allow_pickle=False, mmap_mode="r")
    assert sha_bytes(memoryview(t6)) == t_info["sha_h6"]
    assert sha_bytes(memoryview(t9)) == t_info["sha_h9"]

    # Load input pairs via pair_council_03/chair/dual.py inputs()
    sys.path.insert(0, str(R3 / "chair"))
    from dual import inputs as dual_inputs
    data = dual_inputs()
    assert data.shape == (102554, 70)
    assert sha_bytes(data[:102440].tobytes()) == t_info["sha_common"]
    # Append the 72 chair root edge cases exactly as in R6 tower.py / transfer_check.py
    more = []
    for n in range(36):
        m = 35 - n
        for v in (list(range(1, m + 1)) + list(range(2048, 2048 + n)),
                  [0] * m + list(range(4096 - n, 4096))):
            more.append(v + [int(x != 0) for x in v])
    a = np.vstack((data, np.asarray(more, dtype=np.uint16)))
    assert sha_bytes(a.tobytes()) == r_info["sha_pairs"] == t_info["sha_root_inputs"]
    return a, t6, t9, t_info, n_info

def run_full_case(points, ref6=None, ref9=None, run_B=True, run_C=False, run_q8=True):
    S = points_to_S(points, 70)
    d, n = points_to_DN(points)
    assert DN_to_S(d, n, 70) == S and S_to_N(d, S) == n

    # 1. Separate base producer D -> (F, Gs, Ps)
    F64, Gs64, Ps64, base_info = produce_FP_stratum(d, 64)

    # 2. Reformulation A forward: DIRECT S[0..69] -> T_j
    Ts_A, info_A = forward_A_direct_S(S, d, F64, Ps64, 64)

    # 3. Reformulation A inverse: D-FREE T_j -> S[0..34] (exact tangent inverse) AND S[0..69]
    S_inv35, info_inv35 = inverse_A_stratum_to_S(F64, Ps64, Ts_A, 64, 35)
    assert S_inv35 == S[:35] and S_to_N(d, S_inv35) == n
    S_inv70, info_inv70 = inverse_A_stratum_to_S(F64, Ps64, Ts_A, 64, 70)
    assert S_inv70 == S

    # 4. Reformulation B forward: Lazard stratum residue N -> T_j
    info_B = None
    if run_B:
        Ts_B, info_B = forward_B_stratum_residue(d, n, F64, Ps64, 64)
        assert Ts_B == Ts_A

    # 5. Reformulation C forward: D-FREE S[0..34] -> T_j (and D recovery)
    if run_C:
        Ts_C, D_rec = forward_C_Dfree(S[:35], F64, Ps64, 64)
        assert Ts_C == Ts_A and D_rec == d

    # 6. Compact 105-byte packet and h6 row check
    pkt105, _ = pack_compact_105(F64, Gs64, Ps64, Ts_A, 64)
    grps6 = unpack_groups_from_FPT(F64, Gs64, Ps64, Ts_A, 64)
    enc6 = encode_row([(COORD[u] << 6, du, nu) for u, du, nu in grps6], 6)
    if ref6 is not None:
        assert enc6 == tuple(int(x) for x in ref6)

    # 7. Second tower step q=8 on EVERY h6 group -> h9 row check!
    q8_A_muls = 0
    q8_A_eval = 0
    q8_inv_muls = 0
    q8_inv_eval = 0
    q8_B_muls = 0
    q8_B_eval = 0
    q8_groups = 0
    if run_q8:
        grps9 = []
        for u6, du6, nu6 in grps6:
            p6 = COORD[u6] << 6
            F8, Gs8, Ps8, _ = produce_FP_stratum(du6, 8)
            Su = DN_to_S(du6, nu6, len(du6) - 1)
            Ts8_A, info8_A = forward_A_direct_S(Su, du6, F8, Ps8, 8)
            q8_A_muls += info8_A["total_muls"]
            q8_A_eval += info8_A["total_eval"]
            Su_inv, info8_inv = inverse_A_stratum_to_S(F8, Ps8, Ts8_A, 8, len(du6) - 1)
            assert Su_inv == Su
            q8_inv_muls += info8_inv["ops"]["total"]
            q8_inv_eval += info8_inv["ops"]["eval_total"]
            if run_B:
                Ts8_B, info8_B = forward_B_stratum_residue(du6, nu6, F8, Ps8, 8)
                assert Ts8_B == Ts8_A
                q8_B_muls += info8_B["ops"]["total"]
                q8_B_eval += info8_B["ops"]["eval_total"]
            for u8, du8, nu8 in unpack_groups_from_FPT(F8, Gs8, Ps8, Ts8_A, 8):
                grps9.append((p6 ^ (COORD[u8] << 3), du8, nu8))
                q8_groups += 1
        enc9 = encode_row(grps9, 9)
        if ref9 is not None:
            assert enc9 == tuple(int(x) for x in ref9)

    return dict(
        pkt105=pkt105,
        base_muls=base_info["ops"]["total"],
        base_eval=base_info["ops"]["eval_total"],
        filt_muls=info_A["ops_filt"]["total"],
        filt_eval=info_A["ops_filt"]["eval_total"],
        A_stepA_muls=info_A["ops_A"]["total"],
        A_stepA_eval=info_A["ops_A"]["eval_total"],
        A_stepB_muls=info_A["ops_B"]["total"],
        A_stepB_eval=info_A["ops_B"]["eval_total"],
        A_total_muls=info_A["total_muls"],
        A_total_eval=info_A["total_eval"],
        A_inv35_muls=info_inv35["ops"]["total"],
        A_inv35_eval=info_inv35["ops"]["eval_total"],
        A_inv70_muls=info_inv70["ops"]["total"],
        A_inv70_eval=info_inv70["ops"]["eval_total"],
        B_total_muls=info_B["ops"]["total"] if info_B else None,
        B_total_eval=info_B["ops"]["eval_total"] if info_B else None,
        q8_A_muls=q8_A_muls,
        q8_A_eval=q8_A_eval,
        q8_inv_muls=q8_inv_muls,
        q8_inv_eval=q8_inv_eval,
        q8_B_muls=q8_B_muls if run_B else None,
        q8_B_eval=q8_B_eval if run_B else None,
        giant_steps=info_A["giant_steps"],
        M=info_A["M"],
        d1=info_A["d1"],
        strata=info_A["strata"],
        h6_groups=len(grps6),
        h9_groups=q8_groups,
    )

def main():
    t0 = time.monotonic()

    # --- Part 1: Verify the 4 decisive counterexamples ---
    cxs = verify_counterexamples()
    print("VERIFIED 4 counterexamples in", round(time.monotonic() - t0, 3), "s", flush=True)

    # --- Part 2: 12 extreme adversarial edge cases (ALL 3 methods A, B, C + q=8) ---
    edge_cases = []
    edge_cases.append(("all_zeros_k0", [(0, 0)] * 35))
    edge_cases.append(("single_root_k1", [(0, 0)] * 34 + [(ELEM[77], 123)]))
    xs35 = [gamma ^ ELEM[i] for i in range(35)]
    del35 = []
    for v in xs35:
        k = 1
        for w in xs35:
            if v != w: k = mul(k, v ^ w)
        del35.append(inv(k))
    edge_cases.append(("single_fiber_m35_34_cancellations", list(zip(xs35, del35))))
    edge_cases.append(("astra_w1_a", [(0, 0)] * 19 + [(gamma ^ ELEM[i], 1) for i in range(16)]))
    edge_cases.append(("astra_w1_b", [(0, 0)] * 19 + [(gamma ^ ELEM[i], 1) for i in range(16, 32)]))
    xs17 = [gamma ^ ELEM[i] for i in range(17)]
    del17 = []
    for v in xs17:
        k = 1
        for w in xs17:
            if v != w: k = mul(k, v ^ w)
        del17.append(inv(k))
    g17 = [1 if v != 1 else 2 for v in del17]
    edge_cases.append(("astra_w2_a", [(0, 0)] * 18 + list(zip(xs17, g17))))
    edge_cases.append(("astra_w2_b", [(0, 0)] * 18 + list(zip(xs17, [a ^ b for a, b in zip(g17, del17)]))))
    xs18 = [ELEM[(5 << 6) + i] for i in range(18)]
    del18 = []
    for v in xs18:
        k = 1
        for w in xs18:
            if v != w: k = mul(k, v ^ w)
        del18.append(inv(k))
    edge_cases.append(("double_fiber_18_17_full_cancel", list(zip(xs18, del18)) + list(zip(xs17, del17))))
    edge_cases.append(("mixed_zero_pad_and_v0", [(0, 0)] * 20 + [(ELEM[i], 5 + i) for i in range(1, 6)]
                       + [(ELEM[3 << 6], 999)] + [(ELEM[(3 << 6) + i], 100 + i) for i in range(1, 10)]))
    edge_cases.append(("distinct_35_fibers_M1", [(ELEM[(i << 6) + (i % 7)], 1 + (i * 97) % 4095) for i in range(1, 36)]))
    pts7 = []
    u_cur = 1
    for m in (1, 2, 3, 4, 5, 6, 14):
        for j in range(m):
            pts7.append((ELEM[(u_cur << 6) + j], 1 + ((u_cur * 31 + j * 17) % 4095)))
        u_cur += 1
    edge_cases.append(("seven_strata_1_2_3_4_5_6_14", pts7))
    edge_cases.append(("tie_17_17_1", [(0, 0)] + [(ELEM[(1 << 6) + j], 1) for j in range(17)]
                       + [(ELEM[(2 << 6) + j], 1) for j in range(17)]))
    # Four additional worst-case partition shapes for Step A / Step B stress testing:
    edge_cases.append(("partition_18_plus_17x1",
                       [(ELEM[(1 << 6) + j], 1 + (j * 29) % 4095) for j in range(18)]
                       + [(ELEM[((2 + i) << 6) + (i % 5)], 1 + (i * 53) % 4095) for i in range(17)]))
    edge_cases.append(("partition_17x2_plus_1",
                       [(ELEM[((1 + i) << 6) + j], 1 + ((i * 37 + j * 11) % 4095))
                        for i in range(17) for j in range(2)]
                       + [(ELEM[(20 << 6) + 3], 77)]))
    edge_cases.append(("partition_5x6_plus_5",
                       [(ELEM[((1 + i) << 6) + j], 1 + ((i * 41 + j * 13) % 4095))
                        for i in range(5) for j in range(6)]
                       + [(ELEM[(10 << 6) + j], 1 + ((j * 19) % 4095)) for j in range(5)]))
    edge_cases.append(("partition_3x9_plus_8",
                       [(ELEM[((1 + i) << 6) + j], 1 + ((i * 43 + j * 23) % 4095))
                        for i in range(3) for j in range(9)]
                       + [(ELEM[(10 << 6) + j], 1 + ((j * 17) % 4095)) for j in range(8)]))

    edge_summary = {}
    for name, pts in edge_cases:
        res = run_full_case(pts, run_B=True, run_C=True, run_q8=True)
        res.pop("pkt105")
        edge_summary[name] = res
    print(f"VERIFIED {len(edge_cases)} edge cases (A, B, C + q=8) in", round(time.monotonic() - t0, 3), "s", flush=True)

    # --- Part 3: EXACT 290 common R6 cases (matching Astra's compact SHA-256!) ---
    a, t6, t9, t_info, n_info = load_verified_r6_cohorts()
    ix290 = list(range(0, 102400, 1600)) + list(range(102400, 102626))
    assert len(ix290) == 290
    compact_290 = hashlib.sha256()
    stats_290 = []
    for pos, idx in enumerate(ix290):
        rec = a[idx]
        pts = list(zip(map(int, rec[:35]), map(int, rec[35:]), strict=True))
        res = run_full_case(pts, ref6=t6[idx], ref9=t9[idx], run_B=(pos < 64 or pos >= 64),
                            run_C=(pos < 16), run_q8=True)
        compact_290.update(res.pop("pkt105"))
        stats_290.append(res)
    sha290 = compact_290.hexdigest()
    assert sha290 == n_info["sha256"]["sample"], f"compact 290 SHA mismatch: {sha290}"
    print("VERIFIED 290 R6 common cases + exact compact SHA256:", sha290,
          "in", round(time.monotonic() - t0, 3), "s", flush=True)

    # --- Part 4: Expanded weighted local DQI sample (512 weighted shots!) ---
    # Stride 200 across 102,400 weighted shots (Reformulation A forward + inverse + q=8,
    # plus Reformulation B on 128 of them, verified word-for-word against tower6.npy and tower9.npy!)
    ix_w = list(range(0, 102400, 200))
    assert len(ix_w) == 512
    stats_w = []
    for pos, idx in enumerate(ix_w):
        rec = a[idx]
        pts = list(zip(map(int, rec[:35]), map(int, rec[35:]), strict=True))
        res = run_full_case(pts, ref6=t6[idx], ref9=t9[idx], run_B=(pos % 4 == 0),
                            run_C=False, run_q8=True)
        res.pop("pkt105")
        stats_w.append(res)
    print("VERIFIED 512 weighted shots against tower6/tower9 in", round(time.monotonic() - t0, 3), "s", flush=True)

    # --- Summarize exact multiplication counts (both schoolbook and R6 evaluation model) ---
    def agg(rows, key):
        vals = [r[key] for r in rows if r[key] is not None]
        return dict(n=len(vals), min=min(vals), mean=round(sum(vals) / len(vals), 1), max=max(vals))

    keys_to_agg = [
        "filt_muls", "filt_eval",
        "A_stepA_muls", "A_stepA_eval",
        "A_stepB_muls", "A_stepB_eval",
        "A_total_muls", "A_total_eval",
        "A_inv35_muls", "A_inv35_eval",
        "A_inv70_muls", "A_inv70_eval",
        "B_total_muls", "B_total_eval",
        "q8_A_muls", "q8_A_eval",
        "q8_inv_muls", "q8_inv_eval",
        "base_muls", "base_eval",
        "giant_steps", "strata",
    ]
    all_rows = list(edge_summary.values()) + stats_290 + stats_w
    counts_summary = dict(
        weighted_512={k: agg(stats_w, k) for k in keys_to_agg},
        r6_common_290={k: agg(stats_290, k) for k in keys_to_agg},
        overall_max={k: max(r[k] for r in all_rows if r[k] is not None) for k in keys_to_agg},
    )

    peak_rss = psutil.Process().memory_info().peak_wset
    elapsed = round(time.monotonic() - t0, 3)
    receipt = dict(
        SPDX_License_Identifier="Apache-2.0",
        VERIFIED=dict(
            scope="Word-level polynomial/algebraic verification of three dual/Lazard/confluent reformulations (A, B, C) for S <-> T_j and N <-> T_j at q=64 and q=8, plus 4 finite counterexamples. Cross-checked against SHA-256-verified R6 tower6.npy, tower9.npy, and norm.json compact packets. No compiled Q=876 quantum gate circuit or score claim.",
            r6_external_hashes=dict(
                tower_sha_h6=t_info["sha_h6"],
                tower_sha_h9=t_info["sha_h9"],
                tower_sha_common=t_info["sha_common"],
                compact_290_sha256=sha290,
                matches_r6_norm_json_sample=True,
            ),
            cases_tested=dict(
                adversarial_edges=len(edge_cases),
                r6_common_290=len(stats_290),
                weighted_512=len(stats_w),
                total_h6_instances=len(all_rows),
                total_h6_groups=sum(r["h6_groups"] for r in all_rows),
                total_h9_groups=sum(r["h9_groups"] for r in all_rows),
                reformulation_B_instances=sum(1 for r in all_rows if r["B_total_muls"] is not None),
                reformulation_C_Dfree_instances=len(edge_cases) + 16,
                errors=0,
            ),
            counterexamples=cxs,
            edge_cases=edge_summary,
            exact_field_mult_counts=counts_summary,
            peak_RSS_bytes=peak_rss,
            elapsed_seconds=elapsed,
        ),
        PROJECTED=dict(
            note="Arithmetic-only field multiplication counts in two explicit models: schoolbook (*_muls) and R6 SYNTHESIS.md section 6 Lagrange/Barrett evaluation model (*_eval), with filtration F->(G_j,K_m) and base producer D->(F,P_j) separated explicitly. R6 reference at h=17: 21,630 total / 14,280 tangent-only products (= 908,460 / 599,760 T at 42 CCX/product). NOT a compiled Q=876 reversible circuit.",
            T_forward=None,
            T_inverse=None,
            peak_Q=None,
        ),
    )
    (HERE / "receipt.json").write_text(json.dumps(receipt, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("DONE! Saved receipt.json. Peak RSS:", peak_rss, "Elapsed:", elapsed, "s", flush=True)
    print("SUMMARY overall_max:", json.dumps(counts_summary["overall_max"]), flush=True)
    print("SUMMARY weighted_512:", json.dumps(counts_summary["weighted_512"]), flush=True)

if __name__ == "__main__":
    main()
