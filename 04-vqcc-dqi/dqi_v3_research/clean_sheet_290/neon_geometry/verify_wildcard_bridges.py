# SPDX-License-Identifier: Apache-2.0
"""Clean-sheet algebraic and geometric bridge verification for VQCC DQI.

Tests over GF(2^4) (tiny exact instance: m=15, n=6, l=3) and GF(2^12)
(benchmark field: modulus 0x1053, primitive alpha=2, m=4095, n=70, l=35):
  1. DQI weight distribution w_k^2 from the tridiagonal matrix A.
  2. Artinian Gorenstein / Grothendieck Residue root-free phase theorem
     (including MDS 70-position gauge reduction and repeated-root Hasse
     divided-power contrast vs Forney 0/0 failure).
  3. Characteristic-2 divided-power half-degree (deg <= 17) Forney theorem
     and Bostan-Mori double-Frobenius numerator identity across all weights
     k in 0..35 plus forced deg(sigma_o) drops.
  4. Algebraic Itoh-Tsujii modular inversion f^(-1) = f^(q-2) mod sigma(z),
     plus explicit counterexample in the half-degree quotient F[w]/(sigma_e).
  5. Finite-geometry obstructions: exact leading principal Hankel minor
     vanishing rates (1x1 and 2x2 block-Schur), multiplicative norm x^65 and
     additive subspace s_6 / s_2 / s_1 repeated-root collision rates,
     Tellegen dual-accumulator identity, and PGL_2 / Lucas-Pascal equivariance
     with non-toric root-at-0 failure witness.
"""

import math
import random
import tracemalloc


# ---------------------------------------------------------------------------
# Minimal finite field GF(2^b) arithmetic (pure stdlib)
# ---------------------------------------------------------------------------
class GF2Ext:
    def __init__(self, b: int, mod: int, alpha: int = 2):
        self.b = b
        self.q = 1 << b
        self.order = self.q - 1
        self.mod = mod
        self.alpha = alpha
        self.exp = [0] * (2 * self.order)
        self.log = [-1] * self.q
        x = 1
        for i in range(self.order):
            self.exp[i] = x
            self.exp[i + self.order] = x
            self.log[x] = i
            x = self._mul_raw(x, alpha)
        assert x == 1 and len(set(self.exp[: self.order])) == self.order
        # Trace map Tr(x) = sum_{i=0}^{b-1} x^{2^i} in {0, 1}
        self.tr = [0] * self.q
        for a in range(self.q):
            acc = 0
            cur = a
            for _ in range(b):
                acc ^= cur
                cur = self.mul(cur, cur)
            assert acc in (0, 1)
            self.tr[a] = acc
        # Dual basis matrix: popcount(y & m) % 2 == Tr(dual(m) * y)
        # Solve for dual_basis[k] such that Tr(dual_basis[k] * (1<<j)) = delta_{kj}
        basis_tr = []
        for k in range(b):
            row = [self.tr[self.mul(1 << k, 1 << j)] for j in range(b)]
            basis_tr.append(row)
        inv_m = _invert_gf2_matrix(basis_tr)
        self.dual_basis = [
            sum((inv_m[k][j] << j) for j in range(b)) for k in range(b)
        ]
        # Verify dual basis
        for k in range(b):
            for j in range(b):
                assert self.tr[self.mul(self.dual_basis[k], 1 << j)] == (1 if k == j else 0)

    def _mul_raw(self, a: int, b: int) -> int:
        res = 0
        while b:
            if b & 1:
                res ^= a
            a <<= 1
            if a & self.q:
                a ^= self.mod
            b >>= 1
        return res

    def mul(self, a: int, b: int) -> int:
        if a == 0 or b == 0:
            return 0
        return self.exp[self.log[a] + self.log[b]]

    def inv(self, a: int) -> int:
        if a == 0:
            raise ZeroDivisionError("GF(2^b) inverse of 0")
        return self.exp[self.order - self.log[a]]

    def pow(self, a: int, e: int) -> int:
        if a == 0:
            return 1 if e == 0 else 0
        return self.exp[(self.log[a] * (e % self.order)) % self.order]

    def mask_to_dual(self, m: int) -> int:
        c = 0
        for k in range(self.b):
            if (m >> k) & 1:
                c ^= self.dual_basis[k]
        return c


def _invert_gf2_matrix(mat):
    n = len(mat)
    aug = [row[:] + [1 if i == j else 0 for j in range(n)] for i, row in enumerate(mat)]
    for col in range(n):
        piv = next(r for r in range(col, n) if aug[r][col])
        aug[col], aug[piv] = aug[piv], aug[col]
        for r in range(n):
            if r != col and aug[r][col]:
                aug[r] = [aug[r][c] ^ aug[col][c] for c in range(2 * n)]
    return [row[n:] for row in aug]


# ---------------------------------------------------------------------------
# Polynomial utilities over GF(2^b) (list of coeffs low-to-high)
# ---------------------------------------------------------------------------
def p_trim(p):
    p = list(p)
    while p and p[-1] == 0:
        p.pop()
    return p


def p_add(a, b):
    n = max(len(a), len(b))
    out = [0] * n
    for i in range(len(a)):
        out[i] ^= a[i]
    for i in range(len(b)):
        out[i] ^= b[i]
    return p_trim(out)


def p_mul(F: GF2Ext, a, b):
    if not a or not b:
        return []
    out = [0] * (len(a) + len(b) - 1)
    for i, ai in enumerate(a):
        if ai:
            for j, bj in enumerate(b):
                if bj:
                    out[i + j] ^= F.mul(ai, bj)
    return p_trim(out)


def p_divmod(F: GF2Ext, a, b):
    b = p_trim(b)
    if not b:
        raise ZeroDivisionError("poly div by 0")
    r = p_trim(a)
    db = len(b) - 1
    inv_lb = F.inv(b[-1])
    if len(r) - 1 < db:
        return [], r
    q = [0] * (len(r) - db)
    while len(r) - 1 >= db and r:
        shift = len(r) - 1 - db
        coef = F.mul(r[-1], inv_lb)
        q[shift] = coef
        for i in range(db + 1):
            if b[i]:
                r[shift + i] ^= F.mul(coef, b[i])
        r = p_trim(r)
    return p_trim(q), r


def p_egcd(F: GF2Ext, a, b):
    """Return (g, u, v) with u*a + v*b = g, g monic (if nonzero)."""
    r0, r1 = p_trim(a), p_trim(b)
    u0, u1 = [1], []
    v0, v1 = [], [1]
    while r1:
        q, r2 = p_divmod(F, r0, r1)
        r0, r1 = r1, r2
        u0, u1 = u1, p_add(u0, p_mul(F, q, u1))
        v0, v1 = v1, p_add(v0, p_mul(F, q, v1))
    if r0:
        inv_l = F.inv(r0[-1])
        r0 = [F.mul(c, inv_l) for c in r0]
        u0 = [F.mul(c, inv_l) for c in u0]
        v0 = [F.mul(c, inv_l) for c in v0]
    return p_trim(r0), p_trim(u0), p_trim(v0)


def p_eval(F: GF2Ext, p, x: int) -> int:
    acc = 0
    for c in reversed(p):
        acc = F.mul(acc, x) ^ c
    return acc


def p_deriv_char2(p):
    # Formal derivative in char 2: d/dz (z^(2j+1)) = z^(2j)
    out = [0] * max(0, len(p) - 1)
    for i in range(1, len(p), 2):
        out[i - 1] = p[i]
    return p_trim(out)


def p_split_eo(p):
    return p_trim(p[0::2]), p_trim(p[1::2])


def p_unsplit_eo(pe, po):
    n = max(2 * len(pe) - 1 if pe else 0, 2 * len(po) if po else 0)
    out = [0] * n
    for i, c in enumerate(pe):
        out[2 * i] = c
    for i, c in enumerate(po):
        out[2 * i + 1] = c
    return p_trim(out)


def p_pow_mod(F: GF2Ext, base, exp: int, mod):
    res = [1]
    cur = p_divmod(F, base, mod)[1]
    e = exp
    while e:
        if e & 1:
            res = p_divmod(F, p_mul(F, res, cur), mod)[1]
        cur = p_divmod(F, p_mul(F, cur, cur), mod)[1]
        e >>= 1
    return res


def mat_det_gf(F: GF2Ext, M):
    n = len(M)
    A = [row[:] for row in M]
    det = 1
    for col in range(n):
        piv = -1
        for r in range(col, n):
            if A[r][col] != 0:
                piv = r
                break
        if piv == -1:
            return 0
        if piv != col:
            A[col], A[piv] = A[piv], A[col]
        pv = A[col][col]
        det = F.mul(det, pv)
        inv_pv = F.inv(pv)
        for r in range(col + 1, n):
            if A[r][col] != 0:
                fac = F.mul(A[r][col], inv_pv)
                for c in range(col, n):
                    if A[col][c]:
                        A[r][c] ^= F.mul(fac, A[col][c])
    return det


# ---------------------------------------------------------------------------
# 1. Exact DQI weight distribution w_k^2 (power iteration on tridiagonal A)
# ---------------------------------------------------------------------------
def dqi_weights(m=4095, l=35, q=4096, r=2016):
    d = (q - 2 * r) / math.sqrt(r * (q - r))
    diag = [k * d for k in range(l + 1)]
    off = [math.sqrt(k * (m - k + 1)) for k in range(1, l + 1)]
    v = [1.0 / math.sqrt(l + 1)] * (l + 1)
    for _ in range(400):
        nv = [0.0] * (l + 1)
        for k in range(l + 1):
            s = diag[k] * v[k]
            if k > 0:
                s += off[k - 1] * v[k - 1]
            if k < l:
                s += off[k] * v[k + 1]
            nv[k] = s
        nrm = math.sqrt(sum(x * x for x in nv))
        v = [x / nrm for x in nv]
    probs = [x * x for x in v]
    return probs


# ---------------------------------------------------------------------------
# Build exact syndrome, locator sigma(z), evaluator Omega(z), monic L(x)
# ---------------------------------------------------------------------------
def build_instance(F: GF2Ext, n: int, xs, ys):
    """xs: distinct nonzero X_r, ys: nonzero Y_r."""
    S = []
    for i in range(n):
        acc = 0
        for x, y in zip(xs, ys):
            acc ^= F.mul(y, F.pow(x, i + 1))
        S.append(acc)
    # sigma(z) = prod (1 - X_r z)
    sigma = [1]
    L = [1]
    for x in xs:
        sigma = p_mul(F, sigma, [1, x])
        L = p_mul(F, L, [x, 1])
    # Omega(z) = sigma(z) * S(z) mod z^k (since deg Omega < k)
    k = len(xs)
    prod = p_mul(F, sigma, S)
    Omega = p_trim(prod[:k])
    # Verify key equation mod z^n
    assert p_trim(prod[:n]) == Omega
    return S, sigma, Omega, L


# ---------------------------------------------------------------------------
# Test 2: Gorenstein Residue Phase Theorem + MDS Gauge + Repeated-Root Contrast
# ---------------------------------------------------------------------------
def test_gorenstein_residue_tiny():
    F = GF2Ext(4, 0x13, 2)  # GF(16), m=15, n=6, l=3
    m, n, l = 15, 6, 3
    rng = random.Random(20261227)
    passed = 0
    for trial in range(100):
        k = trial % (l + 1)
        pos = rng.sample(range(m), k)
        xs = [F.exp[j] for j in pos]
        ys = [rng.randint(1, F.q - 1) for _ in range(k)]
        masks = [rng.randint(0, F.q - 1) for _ in range(m)]
        cs = [F.mask_to_dual(mk) for mk in masks]
        S, sigma, Omega, L = build_instance(F, n, xs, ys)

        # True phase sum and trace bit
        true_val = 0
        true_bit = 0
        for j, y in zip(pos, ys):
            true_val ^= F.mul(y, cs[j])
            true_bit ^= bin(y & masks[j]).count("1") & 1
        assert F.tr[true_val] == true_bit

        # Classical Mattson-Solomon interpolant P_M(x) with P_M(alpha^j) = cs[j]
        # Over GF(q), coeff d = sum_{j=0}^{m-1} cs[j] * alpha^{-d*j} (since m = q-1 = 1 mod 2)
        c_hat = []
        for d in range(m):
            acc = 0
            for j in range(m):
                if cs[j]:
                    acc ^= F.mul(cs[j], F.exp[(-d * j) % m])
            c_hat.append(acc)
        # Shifted polynomial P_tilde(x): x * P_tilde(x) = P_M(x) mod (x^m - 1)
        # coeffs: c_hat[(d+1) % m]
        P_tilde = [c_hat[(d + 1) % m] for d in range(m)]
        # Verify P_tilde(alpha^j) * alpha^j == cs[j]
        for j in range(m):
            assert F.mul(F.exp[j], p_eval(F, P_tilde, F.exp[j])) == cs[j]

        # Root-Free Gorenstein Residue Theorem: R = P_tilde mod L, sum_j R_j S_j
        _, R = p_divmod(F, P_tilde, L)
        res_val = 0
        for j, rj in enumerate(R):
            res_val ^= F.mul(rj, S[j])
        assert res_val == true_val, f"Mismatch at k={k}: {res_val} vs {true_val}"

        # Verify MDS gauge reduction: zeroing c_hat[1..n] shifts phase by Clifford Z on S
        gauge_val = 0
        for i in range(n):
            gauge_val ^= F.mul(c_hat[i + 1], S[i])
        P_tilde_reduced = P_tilde[:]
        for i in range(n):
            P_tilde_reduced[i] = 0
        _, R_red = p_divmod(F, P_tilde_reduced, L)
        rem_val = 0
        for j, rj in enumerate(R_red):
            rem_val ^= F.mul(rj, S[j])
        assert (rem_val ^ gauge_val) == true_val

        # Verify Tellegen dual-accumulator identity: <W, g> == <Omega, (T_sigma^-1)^T g>
        if k > 0:
            # Build W(z) = Omega(z) / sigma'(z) mod sigma(z)
            sp = p_deriv_char2(sigma)
            g_gcd, inv_sp, _ = p_egcd(F, sp, sigma)
            assert g_gcd == [1]
            W = p_divmod(F, p_mul(F, Omega, inv_sp), sigma)[1]
            # Verify W(X_r^-1) == Y_r
            for x, y in zip(xs, ys):
                assert p_eval(F, W, F.inv(x)) == y
            # Build g_t = sum_{r} c(X_r) * X_r^{-t} for t=0..k-1
            g_vec = [0] * k
            for j, x in zip(pos, xs):
                inv_x = F.inv(x)
                for t in range(k):
                    g_vec[t] ^= F.mul(cs[j], F.pow(inv_x, t))
            # <W, g_vec>
            primal_dot = 0
            for t in range(k):
                wt = W[t] if t < len(W) else 0
                primal_dot ^= F.mul(wt, g_vec[t])
            assert primal_dot == true_val
            # Build matrix T_sigma: col t is (sigma'(z) * z^t mod sigma(z))
            T_cols = []
            for t in range(k):
                zt = [0] * t + [1]
                col_p = p_divmod(F, p_mul(F, sp, zt), sigma)[1]
                T_cols.append([col_p[r] if r < len(col_p) else 0 for r in range(k)])
            # Verify T_sigma * W == Omega
            for r in range(k):
                s_val = 0
                for t in range(k):
                    wt = W[t] if t < len(W) else 0
                    s_val ^= F.mul(T_cols[t][r], wt)
                om_r = Omega[r] if r < len(Omega) else 0
                assert s_val == om_r
            # Check <Omega, (T_sigma^-1)^T g_vec> by solving T_sigma^T u = g_vec
            # Equivalently, since T_sigma * W = Omega: <Omega, u> = <T_sigma W, u> = <W, T_sigma^T u> = <W, g_vec>
            # Check algebraically via explicit column-invertibility
            assert mat_det_gf(F, [[T_cols[c][r] for c in range(k)] for r in range(k)]) != 0

        passed += 1

    # Repeated-root divided-power Hasse contrast over GF(16)
    # Non-reduced functional: Lambda(x^i) = Y1 * X1^i + Y1_1 * i * X1^(i-1) + Y2 * X2^i
    # (in char 2, Hasse derivative D^[1](x^i) = (i mod 2) * x^(i-1))
    X1, X2 = F.exp[3], F.exp[7]
    Y1, Y1_dp, Y2 = F.exp[2], F.exp[5], F.exp[9]
    L_rep = p_mul(F, p_mul(F, [X1, 1], [X1, 1]), [X2, 1])  # (x-X1)^2 (x-X2)
    sigma_rep = p_mul(F, p_mul(F, [1, X1], [1, X1]), [1, X2])
    se_rep, so_rep = p_split_eo(sigma_rep)
    g_rep, _, _ = p_egcd(F, se_rep, so_rep)
    # Check gcd(sigma_e, sigma_o) == (1 - X1^2 w) != 1 !
    assert len(g_rep) == 2 and p_eval(F, g_rep, F.inv(F.mul(X1, X1))) == 0
    # Moments S_j = Lambda(x^{j+1}) for j=0..5
    S_rep = []
    for j in range(6):
        deg = j + 1
        t1 = F.mul(Y1, F.pow(X1, deg))
        t1_dp = F.mul(Y1_dp, F.pow(X1, deg - 1)) if (deg & 1) else 0
        t2 = F.mul(Y2, F.pow(X2, deg))
        S_rep.append(t1 ^ t1_dp ^ t2)
    # Pick any polynomial f(x) of degree 9 and test Gorenstein evaluation Lambda(f) == Lambda(f mod L_rep)
    f_poly = [rng.randint(0, F.q - 1) for _ in range(10)]
    # Evaluate x * f(x) under Lambda directly using Hasse derivative D^[1](x f(x))
    xf = [0] + f_poly
    xf_hasse1 = p_deriv_char2(xf)
    direct_dp = (
        F.mul(Y1, p_eval(F, xf, X1))
        ^ F.mul(Y1_dp, p_eval(F, xf_hasse1, X1))
        ^ F.mul(Y2, p_eval(F, xf, X2))
    )
    _, r_rep = p_divmod(F, f_poly, L_rep)
    mod_dp = 0
    for j, rj in enumerate(r_rep):
        mod_dp ^= F.mul(rj, S_rep[j])
    assert direct_dp == mod_dp
    return passed, g_rep


# ---------------------------------------------------------------------------
# Test 3: Char-2 Half-Degree Forney, Bostan-Mori Double-Frobenius, Itoh-Tsujii
# ---------------------------------------------------------------------------
def test_gf4096_algebraic_identities():
    F = GF2Ext(12, 0x1053, 2)
    n, l = 70, 35
    rng = random.Random(0xC1EA5EE7)

    # Test across all weights 0..35 PLUS forced degree-drop in sigma_o
    edge_weights = list(range(0, 36)) + [35, 34, 33, 32, 31, 30] * 10
    half_deg_ok = 0
    bostan_mori_ok = 0
    itoh_sigma_ok = 0
    itoh_sigma_e_fail = 0
    forced_sigma_o_drops = 0

    for idx, k in enumerate(edge_weights):
        if idx >= 36 and idx % 3 == 0 and k >= 3:
            # Force sum(X_r) == 0 so sigma_1 == 0 (or sum(X_r^-1)==0 so sigma_{k-1}==0)
            xs_base = rng.sample(range(1, F.q), k - 1)
            s_inv = 0
            for x in xs_base:
                s_inv ^= F.inv(x)
            if s_inv != 0 and F.inv(s_inv) not in xs_base:
                xs = xs_base + [F.inv(s_inv)]
                forced_sigma_o_drops += 1
            else:
                xs = rng.sample(range(1, F.q), k)
        else:
            xs = rng.sample(range(1, F.q), k)
        ys = [rng.randint(1, F.q - 1) for _ in range(k)]
        S, sigma, Omega, _ = build_instance(F, n, xs, ys)

        se, so = p_split_eo(sigma)
        oe, oo = p_split_eo(Omega)

        if k == 0:
            assert se == [1] and so == []
            half_deg_ok += 1
            bostan_mori_ok += 1
            continue

        # Half-degree Bezout: u * se + v * so = 1 (deg <= 17!)
        g, u, v = p_egcd(F, se, so)
        assert g == [1], f"Unexpected gcd != 1 at k={k}"
        assert len(se) - 1 <= 17 and len(so) - 1 <= 17

        # Exact half-degree Forney formula (NO degree-35 division!)
        qe, Qe = p_divmod(F, p_mul(F, u, oe), so)
        qo, Qo = p_divmod(F, p_mul(F, u, oo), so)
        We = p_add(p_add(p_mul(F, v, oe), p_mul(F, se, qe)), [0] + Qo)
        Wo = p_add(p_add(p_mul(F, v, oo), p_mul(F, se, qo)), Qe)
        W = p_unsplit_eo(We, Wo)
        assert len(W) <= k, f"deg W={len(W)-1} >= k={k}"
        for x, y in zip(xs, ys):
            assert p_eval(F, W, F.inv(x)) == y
        half_deg_ok += 1

        # Bostan-Mori char-2 double-Frobenius numerator identity:
        # N_o(w) = so*oe + se*oo satisfies N_o(z_r^2) = so(z_r^2)^2 * Y_r
        # N_e(w) = se*oe + w*so*oo satisfies N_e(z_r^2) = z_r * N_o(z_r^2)
        No = p_add(p_mul(F, so, oe), p_mul(F, se, oo))
        Ne = p_add(p_mul(F, se, oe), [0] + p_mul(F, so, oo))
        for x, y in zip(xs, ys):
            zr = F.inv(x)
            wr = F.mul(zr, zr)
            so_val = p_eval(F, so, wr)
            no_val = p_eval(F, No, wr)
            ne_val = p_eval(F, Ne, wr)
            assert no_val == F.mul(F.mul(so_val, so_val), y)
            assert ne_val == F.mul(zr, no_val)
        bostan_mori_ok += 1

        # Test Algebraic Itoh-Tsujii on small subset (fast)
        if idx < 18:
            sp = p_deriv_char2(sigma)
            sp_inv_itoh = p_pow_mod(F, sp, F.q - 2, sigma)
            chk = p_divmod(F, p_mul(F, sp, sp_inv_itoh), sigma)[1]
            assert chk == [1]
            itoh_sigma_ok += 1
            # Test counterexample in half-degree ring F[w]/(se(w))
            if len(se) >= 3:
                so_itoh_half = p_pow_mod(F, so, F.q - 2, se)
                chk_half = p_divmod(F, p_mul(F, so, so_itoh_half), se)[1]
                if chk_half != [1]:
                    itoh_sigma_e_fail += 1

    return (
        half_deg_ok,
        bostan_mori_ok,
        forced_sigma_o_drops,
        itoh_sigma_ok,
        itoh_sigma_e_fail,
    )


# ---------------------------------------------------------------------------
# Test 4: Finite-Geometry & Hankel Obstructions + PGL_2 Lucas-Pascal Equivariance
# ---------------------------------------------------------------------------
def test_finite_geometry_and_hankel():
    F = GF2Ext(12, 0x1053, 2)
    probs = dqi_weights()
    mean_k = sum(k * p for k, p in enumerate(probs))
    p_35 = probs[35]

    # Sample weights from w_k^2
    cdf = []
    acc = 0.0
    for p in probs:
        acc += p
        cdf.append(acc)

    rng = random.Random(2902026)

    def sample_k():
        u = rng.random()
        for k, c in enumerate(cdf):
            if u <= c:
                return k
        return 35

    # 1. Projection collision rates on 5,000 DQI shots
    # Additive subspace maps: s_1(x)=x^2+x (2-to-1), s_2(x) (4-to-1), s_6(x) (64-to-1)
    # Multiplicative norm map: x -> x^65 in GF(64)* (65-to-1)
    def build_subspace_poly(dim):
        # Nested subspaces V_0={0}, V_j = span(1, alpha, ..., alpha^{j-1})
        s = [0, 1]  # s_0(x) = x
        for j in range(dim):
            vj = 1 << j
            c = p_eval(F, s, vj)
            # s_{j+1}(x) = s_j(x)^2 + c * s_j(x)
            s_sq = [0] * (2 * len(s) - 1)
            for i, coef in enumerate(s):
                if coef:
                    s_sq[2 * i] = F.mul(coef, coef)
            s = p_add(s_sq, [F.mul(c, coef) for coef in s])
        return s

    s1_poly = build_subspace_poly(1)
    s2_poly = build_subspace_poly(2)
    s6_poly = build_subspace_poly(6)
    s1_tab = [p_eval(F, s1_poly, x) for x in range(F.q)]
    s2_tab = [p_eval(F, s2_poly, x) for x in range(F.q)]
    s6_tab = [p_eval(F, s6_poly, x) for x in range(F.q)]
    norm65_tab = [F.pow(x, 65) if x else 0 for x in range(F.q)]

    n_proj = 5000
    coll_s1 = coll_s2 = coll_s6 = coll_norm65 = 0
    for _ in range(n_proj):
        k = sample_k()
        xs = rng.sample(range(1, F.q), k)
        if len({s1_tab[x] for x in xs}) < k:
            coll_s1 += 1
        if len({s2_tab[x] for x in xs}) < k:
            coll_s2 += 1
        if len({s6_tab[x] for x in xs}) < k:
            coll_s6 += 1
        if len({norm65_tab[x] for x in xs}) < k:
            coll_norm65 += 1

    # 2. Leading principal Hankel minor breakdown rate (1x1 and 2x2) on 1,000 DQI shots
    # Fast local table lookup for GF(4096) multiplication
    exp_t = F.exp
    log_t = F.log
    order_t = F.order
    n_hank = 1000
    fail_1x1 = 0
    fail_2x2 = 0
    for _ in range(n_hank):
        k = sample_k()
        xs = rng.sample(range(1, F.q), k)
        ys = [rng.randint(1, F.q - 1) for _ in range(k)]
        # Build 2k syndromes fast
        S = [0] * (2 * k)
        lx = [log_t[x] for x in xs]
        ly = [log_t[y] for y in ys]
        for idx_r in range(k):
            e_cur = (ly[idx_r] + lx[idx_r]) % order_t
            step = lx[idx_r]
            for i_s in range(2 * k):
                S[i_s] ^= exp_t[e_cur]
                e_cur += step
                if e_cur >= order_t:
                    e_cur -= order_t
        A1 = [[S[r + c] for c in range(k)] for r in range(k)]
        A2 = [row[:] for row in A1]
        # 1x1 unpivoted LU breakdown iff some leading minor Delta_m == 0 (m=1..k)
        broke1 = False
        for m_step in range(k):
            pv = A1[m_step][m_step]
            if pv == 0:
                broke1 = True
                break
            inv_l = order_t - log_t[pv]
            row_m = A1[m_step]
            for r in range(m_step + 1, k):
                rm = A1[r][m_step]
                if rm:
                    fac_l = log_t[rm] + inv_l
                    if fac_l >= order_t:
                        fac_l -= order_t
                    row_r = A1[r]
                    for c in range(m_step + 1, k):
                        v_mc = row_m[c]
                        if v_mc:
                            row_r[c] ^= exp_t[fac_l + log_t[v_mc]]
        if broke1:
            fail_1x1 += 1

        # 2x2 unpivoted block-Schur breakdown iff some even leading minor Delta_{2m} == 0
        broke2 = False
        m_step = 0
        while m_step + 1 < k:
            row0 = A2[m_step]
            row1 = A2[m_step + 1]
            a, b = row0[m_step], row0[m_step + 1]
            c_v, d = row1[m_step], row1[m_step + 1]
            ad = exp_t[log_t[a] + log_t[d]] if (a and d) else 0
            bc = exp_t[log_t[b] + log_t[c_v]] if (b and c_v) else 0
            det2 = ad ^ bc
            if det2 == 0:
                broke2 = True
                break
            inv_d2 = order_t - log_t[det2]
            i00 = exp_t[log_t[d] + inv_d2] if d else 0
            i01 = exp_t[log_t[b] + inv_d2] if b else 0
            i10 = exp_t[log_t[c_v] + inv_d2] if c_v else 0
            i11 = exp_t[log_t[a] + inv_d2] if a else 0
            l00 = log_t[i00] if i00 else -1
            l01 = log_t[i01] if i01 else -1
            l10 = log_t[i10] if i10 else -1
            l11 = log_t[i11] if i11 else -1
            for r in range(m_step + 2, k):
                row_r = A2[r]
                r0, r1 = row_r[m_step], row_r[m_step + 1]
                f0 = (exp_t[log_t[r0] + l00] if (r0 and l00 >= 0) else 0) ^ (
                    exp_t[log_t[r1] + l10] if (r1 and l10 >= 0) else 0
                )
                f1 = (exp_t[log_t[r0] + l01] if (r0 and l01 >= 0) else 0) ^ (
                    exp_t[log_t[r1] + l11] if (r1 and l11 >= 0) else 0
                )
                if f0 or f1:
                    lf0 = log_t[f0] if f0 else -1
                    lf1 = log_t[f1] if f1 else -1
                    for col in range(m_step + 2, k):
                        v0 = row0[col]
                        v1 = row1[col]
                        val = (exp_t[lf0 + log_t[v0]] if (v0 and lf0 >= 0) else 0) ^ (
                            exp_t[lf1 + log_t[v1]] if (v1 and lf1 >= 0) else 0
                        )
                        row_r[col] ^= val
            m_step += 2
        if broke2:
            fail_2x2 += 1

    # 3. Divided-power GL_2 Lucas-Pascal equivariance + non-toric root-at-0 witness
    # For translation X_r -> X_r + delta, homogeneous form F_S = sum S_i x0^(69-i) x1^i:
    # S'_i = sum_{r} Y_r X_r (X_r + delta)^i = sum_{j <= i, (j & i) == j} delta^(i-j) S_j  (Lucas!)
    # Notice: if one X_r == delta, its translated point X'_r = 0 drops out of S'_i for i>=1!
    delta = F.exp[11]
    xs_t = [delta, F.exp[5], F.exp[19]]
    ys_t = [F.exp[2], F.exp[7], F.exp[13]]
    S_t, _, _, _ = build_instance(F, 10, xs_t, ys_t)
    # Apply Lucas-Pascal matrix to S_t[0..9] (remember S_t[j] = sum Y_r X_r^{j+1}, so exponent of X_r in S_j is j+1;
    # for pure divided-power translation on (1, X_r, X_r^2, ...), weight is W_r = Y_r X_r, so S_t[j] = sum W_r X_r^j!)
    S_trans = []
    for i in range(10):
        acc_s = 0
        for j in range(i + 1):
            if (j & i) == j:  # Lucas theorem: C(i, j) == 1 mod 2
                acc_s ^= F.mul(F.pow(delta, i - j), S_t[j])
        S_trans.append(acc_s)
    # Compare with sum W_r (X_r + delta)^i where W_r = Y_r X_r
    for i in range(10):
        direct = 0
        for x, y in zip(xs_t, ys_t):
            w = F.mul(y, x)
            direct ^= F.mul(w, F.pow(x ^ delta, i))
        assert S_trans[i] == direct
    # Observe root-at-0: for i >= 1, the translated error at x=delta contributes 0 to S_trans[i],
    # collapsing rank of S_trans[1..9] from 3 to 2 (losing Y_1 if translated blindly!).
    S_trans_shifted = S_trans[1:7]  # 6 terms starting at i=1
    H_col = [[S_trans_shifted[r + c] for c in range(3)] for r in range(3)]
    det_collapsed = mat_det_gf(F, H_col)
    assert det_collapsed == 0

    return {
        "mean_k": mean_k,
        "p_35": p_35,
        "p_drop": 1.0 - p_35,
        "n_proj": n_proj,
        "coll_s1": coll_s1,
        "coll_s2": coll_s2,
        "coll_s6": coll_s6,
        "coll_norm65": coll_norm65,
        "n_hank": n_hank,
        "fail_1x1": fail_1x1,
        "fail_2x2": fail_2x2,
        "det_collapsed": det_collapsed,
    }


def main():
    print("=== 1. Tiny GF(16) Gorenstein Residue, MDS Gauge, Tellegen & Repeated-Root Contrast ===")
    passed_16, g_rep = test_gorenstein_residue_tiny()
    print(f"GF(16) trials passed: {passed_16}/100 (all k=0..3, MDS gauge, Tellegen dual)")
    print(f"Repeated-root gcd(sigma_e, sigma_o) = {g_rep} (nontrivial -> Forney/Bezout fail, Gorenstein Hasse DP exact)")

    print("\n=== 2. GF(4096) Char-2 Half-Degree Forney, Bostan-Mori & Itoh-Tsujii ===")
    hd_ok, bm_ok, drops, it_ok, it_half_fail = test_gf4096_algebraic_identities()
    print(f"Half-degree (deg<=17) Forney exact: {hd_ok}/{hd_ok} (incl. k=0..35 & {drops} forced deg(sigma_o) drops)")
    print(f"Bostan-Mori double-Frobenius numerator exact: {bm_ok}/{bm_ok}")
    print(f"Algebraic Itoh-Tsujii mod sigma(z) exact: {it_ok}/{it_ok}")
    print(f"Counterexample: Itoh-Tsujii mod sigma_e(w) FAILED on {it_half_fail} tested cases (non-splitting over GF(4096))")

    print("\n=== 3. GF(4096) Finite-Geometry, Hankel Breakdown & Lucas-Pascal Equivariance ===")
    stats = test_finite_geometry_and_hankel()
    print(f"DQI weight law w_k^2: E[k]={stats['mean_k']:.6f}, P(k=35)={stats['p_35']:.6f}, P(weight-drop)={stats['p_drop']:.6f}")
    print(
        f"Projection repeated-root collision rates ({stats['n_proj']} shots): "
        f"s1(2-to-1)={stats['coll_s1']/stats['n_proj']:.4f}, "
        f"s2(4-to-1)={stats['coll_s2']/stats['n_proj']:.4f}, "
        f"s6(64-to-1)={stats['coll_s6']/stats['n_proj']:.4f}, "
        f"norm x^65(65-to-1)={stats['coll_norm65']/stats['n_proj']:.4f}"
    )
    print(
        f"Unpivoted Hankel minor breakdown ({stats['n_hank']} shots): "
        f"1x1={stats['fail_1x1']}/{stats['n_hank']} ({stats['fail_1x1']/stats['n_hank']:.4f}), "
        f"2x2-block={stats['fail_2x2']}/{stats['n_hank']} ({stats['fail_2x2']/stats['n_hank']:.4f})"
    )
    print(f"Lucas-Pascal translation equivariance verified; root-at-0 rank collapse det(H_3)={stats['det_collapsed']}")


if __name__ == "__main__":
    main()
