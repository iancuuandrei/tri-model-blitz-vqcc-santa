# SPDX-License-Identifier: Apache-2.0
"""Finite-geometry analysis and verification for E35+E34 with 16 high bins (neon_bins).

Verifies:
1. GF(2^12) (0x1053) relative-trace 16-bin geometry Tr_{12/4}(x) = x + x^16 + x^256,
   0-T basis change, Linear Kneser no-compression on dim-8 and dim-7 subspaces,
   and 6-Frobenius support of all 1-bit linear functionals.
2. Positive exact constructions (immune to equal amplitudes and Lagrange family):
   - Locator-free 4k x 4k block-Hankel empty-bin invariant B_k(alpha) for k <= 3
     (with explicit k=4 and k=35 Lagrange failure counterexamples).
   - F_16-bin characteristic polynomial chi_h(Y) and (chi_h(alpha), chi_h'(alpha))
     exact {0, 1, >=2} slot detector, 4-step bin-bit idempotent selection, Krylov rank
     k_{h0}, instant singleton/pair extraction, and joint E35+E34 + Schur tail erasure.
   - Direct rank-sensitive Hankel pencil tests at k=35 (deg 1) and k=34 (deg 3).
3. Decisive counterexamples and exact integer obstruction certificates:
   - Equal-amplitude and Lagrange-in-bin cancellation of compressed partial moments & power sums.
   - Scaling-translate covering degree lower bounds for empty-bin invariants (k=35, k=34).
   - Generalized FILTERS.md bound for position-folding F_2-linear filters (b=2,3,4).
   - Generalized Walsh-Fourier parity & T-gate bounds for 16-bin-relaxed and order-free E35+E34.
   - Exact F_2-rank 888 affine-access width bound under 16-bin relaxation.
   - Empirical and exact binomial first-bin occupancy distribution on the w_k^2 law.
"""
from __future__ import annotations

import json
import math
import time
from fractions import Fraction
from pathlib import Path
import numpy as np

MOD = 0x1053
N = 4095

# --- GF(2^12) arithmetic ---
EXP = [0] * (2 * N + 2)
LOG = [-1] * 4096
_v = 1
for _i in range(N):
    EXP[_i] = _v
    EXP[_i + N] = _v
    LOG[_v] = _i
    _v <<= 1
    if _v & 0x1000:
        _v ^= MOD
assert _v == 1 and len(set(EXP[:N])) == N


def mul(a: int, b: int) -> int:
    if a == 0 or b == 0:
        return 0
    return EXP[LOG[a] + LOG[b]]


def inv(a: int) -> int:
    if a == 0:
        return 0
    return EXP[N - LOG[a]]


def fpow(a: int, e: int) -> int:
    if a == 0:
        return 1 if e == 0 else 0
    return EXP[(LOG[a] * (e % N)) % N]


def tr12_1(x: int) -> int:
    r = 0
    cur = x
    for _ in range(12):
        r ^= cur
        cur = mul(cur, cur)
    return r


def tr12_4(x: int) -> int:
    return x ^ fpow(x, 16) ^ fpow(x, 256)


def tr12_6(x: int) -> int:
    return x ^ fpow(x, 64)


# --- Polynomial arithmetic over GF(2^12), little-endian [c0, c1, ...] ---
def ptrim(p: list[int]) -> list[int]:
    q = list(p)
    while q and q[-1] == 0:
        q.pop()
    return q


def padd(a: list[int], b: list[int]) -> list[int]:
    m = max(len(a), len(b))
    out = [0] * m
    for i in range(len(a)):
        out[i] ^= a[i]
    for i in range(len(b)):
        out[i] ^= b[i]
    return ptrim(out)


def pmul(a: list[int], b: list[int]) -> list[int]:
    a = ptrim(a)
    b = ptrim(b)
    if not a or not b:
        return []
    out = [0] * (len(a) + len(b) - 1)
    for i, ai in enumerate(a):
        if ai:
            la = LOG[ai]
            for j, bj in enumerate(b):
                if bj:
                    out[i + j] ^= EXP[la + LOG[bj]]
    return ptrim(out)


def pdivmod(a: list[int], b: list[int]) -> tuple[list[int], list[int]]:
    r = ptrim(a)
    b = ptrim(b)
    assert b, "division by zero polynomial"
    db = len(b) - 1
    inv_lc = inv(b[-1])
    if len(r) - 1 < db:
        return [], r
    q = [0] * (len(r) - db)
    for i in range(len(r) - 1, db - 1, -1):
        c = r[i]
        if c:
            fac = mul(c, inv_lc)
            q[i - db] = fac
            lf = LOG[fac]
            for j, bj in enumerate(b):
                if bj:
                    r[i - db + j] ^= EXP[lf + LOG[bj]]
    return ptrim(q), ptrim(r)


def pmod(a: list[int], m: list[int]) -> list[int]:
    return pdivmod(a, m)[1]


def pmulmod(a: list[int], b: list[int], m: list[int]) -> list[int]:
    return pmod(pmul(a, b), m)


def peval(p: list[int], x: int) -> int:
    acc = 0
    for c in reversed(p):
        acc = mul(acc, x) ^ c
    return acc


def pderiv(p: list[int]) -> list[int]:
    # Formal derivative in char 2: keep odd-degree terms shifted down by 1.
    out = [0] * max(0, len(p) - 1)
    for i in range(1, len(p), 2):
        out[i - 1] = p[i]
    return ptrim(out)


def pfrom_roots(roots: list[int]) -> list[int]:
    p = [1]
    for r in roots:
        p = pmul(p, [r, 1])
    return p


def syndromes(xs: list[int], gs: list[int], count: int = 70) -> list[int]:
    S = [0] * count
    cur = list(gs)
    for j in range(count):
        s = 0
        for g in cur:
            s ^= g
        S[j] = s
        if j + 1 < count:
            cur = [mul(cur[i], xs[i]) for i in range(len(xs))]
    return S


def lagrange_g(xs: list[int]) -> list[int]:
    D = pfrom_roots(xs)
    Dp = pderiv(D)
    gs = []
    for x in xs:
        dpx = peval(Dp, x)
        assert dpx != 0
        gs.append(inv(dpx))
    return gs


# --- Linear algebra over GF(2^12) and GF(2) ---
def gf_det(mat: list[list[int]]) -> int:
    n = len(mat)
    if n == 0:
        return 1
    A = [row[:] for row in mat]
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
        det = mul(det, pv)
        inv_pv = inv(pv)
        row_c = A[col]
        for r in range(col + 1, n):
            v = A[r][col]
            if v:
                fac = mul(v, inv_pv)
                lf = LOG[fac]
                row_r = A[r]
                for c in range(col + 1, n):
                    rc = row_c[c]
                    if rc:
                        row_r[c] ^= EXP[lf + LOG[rc]]
    return det


def gf_rank(mat: list[list[int]]) -> int:
    if not mat:
        return 0
    A = [row[:] for row in mat]
    m = len(A)
    n = len(A[0])
    r = 0
    for col in range(n):
        piv = -1
        for i in range(r, m):
            if A[i][col] != 0:
                piv = i
                break
        if piv == -1:
            continue
        if piv != r:
            A[r], A[piv] = A[piv], A[r]
        inv_pv = inv(A[r][col])
        row_r = A[r]
        for i in range(r + 1, m):
            v = A[i][col]
            if v:
                fac = mul(v, inv_pv)
                lf = LOG[fac]
                row_i = A[i]
                for c in range(col, n):
                    rc = row_r[c]
                    if rc:
                        row_i[c] ^= EXP[lf + LOG[rc]]
        r += 1
        if r == m:
            break
    return r


def gf_solve(mat: list[list[int]], rhs: list[int]) -> list[int]:
    n = len(mat)
    A = [mat[i][:] + [rhs[i]] for i in range(n)]
    for col in range(n):
        piv = -1
        for r in range(col, n):
            if A[r][col] != 0:
                piv = r
                break
        assert piv != -1, "singular matrix"
        if piv != col:
            A[col], A[piv] = A[piv], A[col]
        inv_pv = inv(A[col][col])
        row_c = A[col]
        for c in range(col, n + 1):
            row_c[c] = mul(row_c[c], inv_pv)
        for r in range(n):
            if r != col and A[r][col] != 0:
                fac = A[r][col]
                lf = LOG[fac]
                row_r = A[r]
                for c in range(col, n + 1):
                    rc = row_c[c]
                    if rc:
                        row_r[c] ^= EXP[lf + LOG[rc]]
    return [A[i][n] for i in range(n)]


def gf_charpoly(M: list[list[int]]) -> list[int]:
    """Exact characteristic polynomial det(Y*I + M) over GF(2^12) via Hessenberg reduction."""
    n = len(M)
    if n == 0:
        return [1]
    A = [row[:] for row in M]
    # Reduce A to upper Hessenberg form by similarity transformations
    for j in range(n - 2):
        piv = -1
        for i in range(j + 1, n):
            if A[i][j] != 0:
                piv = i
                break
        if piv == -1:
            continue
        if piv != j + 1:
            A[j + 1], A[piv] = A[piv], A[j + 1]
            for r in range(n):
                A[r][j + 1], A[r][piv] = A[r][piv], A[r][j + 1]
        inv_pv = inv(A[j + 1][j])
        for i in range(j + 2, n):
            v = A[i][j]
            if v:
                fac = mul(v, inv_pv)
                # Row_i += fac * Row_{j+1}; Col_{j+1} += fac * Col_i (char 2)
                for c in range(j, n):
                    if A[j + 1][c]:
                        A[i][c] ^= mul(fac, A[j + 1][c])
                for r in range(n):
                    if A[r][i]:
                        A[r][j + 1] ^= mul(fac, A[r][i])
    # Compute characteristic polynomial of upper Hessenberg A via recurrence:
    # p_0 = 1, p_m(Y) = (Y + A[m-1][m-1]) p_{m-1}(Y) + sum_{i=0}^{m-2} (prod_{t=i+1}^{m-1} A[t][t-1]) A[i][m-1] p_i(Y)
    ps: list[list[int]] = [[1]]
    for m in range(1, n + 1):
        # (Y + A[m-1][m-1]) * p_{m-1}
        pm = pmul([A[m - 1][m - 1], 1], ps[m - 1])
        subprod = 1
        for i in range(m - 2, -1, -1):
            subprod = mul(subprod, A[i + 1][i])
            if subprod == 0:
                break
            coeff = mul(subprod, A[i][m - 1])
            if coeff:
                pm = padd(pm, [mul(coeff, c) for c in ps[i]])
        ps.append(pm)
    return ps[n]


def gf2_rank(rows: list[int]) -> int:
    basis: dict[int, int] = {}
    for x in rows:
        while x:
            b = x.bit_length() - 1
            if b in basis:
                x ^= basis[b]
            else:
                basis[b] = x
                break
    return len(basis)


def gf2_span_dim_product(subspace_basis: list[int]) -> int:
    prods = []
    for i, a in enumerate(subspace_basis):
        for j in range(i, len(subspace_basis)):
            prods.append(mul(a, subspace_basis[j]))
    return gf2_rank(prods)


def berlekamp_massey_locator(S: list[int], max_k: int = 35) -> list[int]:
    """Reference locator D(X) = prod_{x in U} (X + x) from S_0..S_{2*max_k - 1}."""
    # Find true rank k = rank(H_{max_k})
    H = [[S[i + j] for j in range(max_k)] for i in range(max_k)]
    k = gf_rank(H)
    if k == 0:
        return [1]
    Hk = [[S[i + j] for j in range(k)] for i in range(k)]
    rhs = [S[k + i] for i in range(k)]
    d = gf_solve(Hk, rhs)
    return d + [1]


def eval_mod_matrix(V: list[int], D: list[int]) -> list[list[int]]:
    """Multiplication matrix M_V in F[X]/(D(X)) in monomial basis 1, X, ..., X^{k-1}."""
    k = len(D) - 1
    cols = []
    cur = pmod(V, D)
    for _ in range(k):
        col = cur + [0] * (k - len(cur))
        cols.append(col)
        cur = pmod([0] + cur, D)
    # Return M[row][col]
    return [[cols[c][r] for c in range(k)] for r in range(k)]


def mod_pow_x(exp_pow2: int, D: list[int]) -> list[int]:
    """Compute X^{2^exp_pow2} mod D(X) in char 2."""
    if len(D) <= 1:
        return []
    cur = pmod([0, 1], D)
    for _ in range(exp_pow2):
        # Square polynomial in char 2: sum c_i^2 X^{2i}
        sq = [0] * (2 * len(cur) - 1) if cur else []
        for i, c in enumerate(cur):
            if c:
                sq[2 * i] = mul(c, c)
        cur = pmod(sq, D)
    return cur


def moment_functional(poly: list[int], S: list[int]) -> int:
    acc = 0
    for j, c in enumerate(poly):
        if c:
            acc ^= mul(c, S[j])
    return acc


def hankel_block(S: list[int], k: int, shift: int) -> list[list[int]]:
    return [[S[i + j + shift] for j in range(k)] for i in range(k)]


def build_B_matrix(S: list[int], k: int, alpha: int) -> list[list[int]]:
    """Locator-free 4k x 4k block-Hankel matrix B_k(alpha) for k <= 3 (uses S_0..S_{2k+62})."""
    H0 = hankel_block(S, k, 0)
    H1 = hankel_block(S, k, 1)
    H16 = hankel_block(S, k, 16)
    H64 = hankel_block(S, k, 64)
    Hbot = [[H16[i][j] ^ H1[i][j] ^ mul(alpha, H0[i][j]) for j in range(k)] for i in range(k)]
    M = [[0] * (4 * k) for _ in range(4 * k)]
    for b in range(4):
        for i in range(k):
            for j in range(k):
                M[b * k + i][b * k + j] = H64[i][j]
    for b in range(3):
        for i in range(k):
            for j in range(k):
                M[b * k + i][(b + 1) * k + j] = H0[i][j]
    for i in range(k):
        for j in range(k):
            M[3 * k + i][j] = Hbot[i][j]
    return M


def weights_wk2() -> np.ndarray:
    j = np.arange(36, dtype=np.float64)
    sub = np.sqrt(j[1:] * (4096 - j[1:]))
    J = np.diag(j * (64 / (2016 * 2080) ** 0.5)) + np.diag(sub, 1) + np.diag(sub, -1)
    lam, U = np.linalg.eigh(J)
    w = U[:, -1]
    assert np.linalg.norm(J @ w - w * lam[-1]) < 1e-10
    return w * w / (w @ w)


def section1_finite_geometry() -> dict:
    GF16 = sorted({tr12_4(x) for x in range(4096)})
    assert len(GF16) == 16
    GF16_set = set(GF16)
    for a in GF16:
        assert fpow(a, 16) == a
        for b in GF16:
            assert (a ^ b) in GF16_set and mul(a, b) in GF16_set
    # Bin sizes under Tr_{12/4}
    bins_tr = {a: [] for a in GF16}
    for x in range(1, 4096):
        bins_tr[tr12_4(x)].append(x)
    assert len(bins_tr[0]) == 255
    assert all(len(bins_tr[a]) == 256 for a in GF16 if a != 0)
    # Verify W8_tr is a 2-dim GF16 subspace (8-dim GF2 subspace)
    W8_tr = [0] + bins_tr[0]
    W8_tr_set = set(W8_tr)
    for a in GF16:
        for w in W8_tr:
            assert mul(a, w) in W8_tr_set

    # Construct explicit 0-T invertible 12x12 F2 basis change x -> (4 bits of Tr_{12/4}(x), 8 low bits)
    # Represent GF16 in a 4-bit F2 basis of GF16
    gf16_basis = []
    for a in GF16[1:]:
        if gf2_rank(gf16_basis + [a]) > len(gf16_basis):
            gf16_basis.append(a)
        if len(gf16_basis) == 4:
            break
    assert len(gf16_basis) == 4
    # Map each element of GF16 to its 4-bit index 0..15 (with 0 -> 0)
    gf16_to_idx = {}
    for idx in range(16):
        val = 0
        for b in range(4):
            if (idx >> b) & 1:
                val ^= gf16_basis[b]
        gf16_to_idx[val] = idx
    assert len(gf16_to_idx) == 16 and gf16_to_idx[0] == 0
    # Dual basis of GF16 over F2 for Tr_{4/1}(gamma_m * v) == bit m of gf16_to_idx[v]
    def tr4_1(v: int) -> int:
        return v ^ fpow(v, 2) ^ fpow(v, 4) ^ fpow(v, 8)
    gamma = []
    for m in range(4):
        found = [g for g in GF16 if all(tr4_1(mul(g, a)) == ((gf16_to_idx[a] >> m) & 1) for a in GF16)]
        assert len(found) == 1
        gamma.append(found[0])
    # Check 12-bit invertible linear map rows: 4 trace-bit rows + 8 independent complement rows
    tr_rows = []
    for m in range(4):
        row = 0
        for bit in range(12):
            if tr4_1(mul(gamma[m], tr12_4(1 << bit))):
                row |= 1 << bit
        tr_rows.append(row)
    assert gf2_rank(tr_rows) == 4
    full_rows = list(tr_rows)
    for bit in range(12):
        cand = 1 << bit
        if gf2_rank(full_rows + [cand]) > len(full_rows):
            full_rows.append(cand)
        if len(full_rows) == 12:
            break
    assert gf2_rank(full_rows) == 12

    # Linear Kneser no-compression verification
    V8_basis = [1 << i for i in range(8)]
    V7_basis = [1 << i for i in range(7)]
    W8_tr_basis = []
    for w in W8_tr[1:]:
        if gf2_rank(W8_tr_basis + [w]) > len(W8_tr_basis):
            W8_tr_basis.append(w)
        if len(W8_tr_basis) == 8:
            break
    assert len(W8_tr_basis) == 8
    GF64 = [x for x in range(4096) if fpow(x, 64) == x]
    assert len(GF64) == 64
    GF64_basis = []
    for w in GF64[1:]:
        if gf2_rank(GF64_basis + [w]) > len(GF64_basis):
            GF64_basis.append(w)
        if len(GF64_basis) == 6:
            break
    assert gf2_span_dim_product(V8_basis) == 12
    assert gf2_span_dim_product(W8_tr_basis) == 12
    assert gf2_span_dim_product(V7_basis) == 12
    assert gf2_span_dim_product(GF64_basis) == 6
    assert gf2_span_dim_product(gf16_basis) == 4

    rng = np.random.default_rng(20261227)
    for dim in (8, 7):
        for _ in range(200):
            basis = []
            while len(basis) < dim:
                cand = int(rng.integers(1, 4096))
                if gf2_rank(basis + [cand]) > len(basis):
                    basis.append(cand)
            assert gf2_span_dim_product(basis) == 12

    # Exhaustive check: every nonzero 1-bit functional Tr_{12/1}(beta * X) has all 6 R_6..R_11 nonzero
    min_high_terms = 12
    for beta in range(1, 4096):
        cnt = sum(1 for i in range(6, 12) if fpow(beta, 1 << i) != 0)
        if cnt < min_high_terms:
            min_high_terms = cnt
    assert min_high_terms == 6

    return {
        "GF16_elements": GF16,
        "GF16_basis": gf16_basis,
        "GF16_dual_gamma": gamma,
        "GF16_to_bin_idx": {str(k): v for k, v in gf16_to_idx.items()},
        "W8_tr_bin0_size": len(bins_tr[0]),
        "W8_tr_other_bin_size": 256,
        "zero_T_basis_change_rank": 12,
        "kneser_product_dim_V8": 12,
        "kneser_product_dim_W8_tr": 12,
        "kneser_product_dim_V7": 12,
        "kneser_random_dim8_checked": 200,
        "kneser_random_dim7_checked": 200,
        "kneser_product_dim_GF64": 6,
        "kneser_product_dim_GF16": 4,
        "min_R6_to_R11_nonzero_terms_all_4095_1bit_functionals": min_high_terms,
    }


def section2_positive_constructions(geom: dict) -> dict:
    GF16 = geom["GF16_elements"]
    gamma = geom["GF16_dual_gamma"]
    gf16_to_idx = {int(k): v for k, v in geom["GF16_to_bin_idx"].items()}
    idx_to_gf16 = {v: k for k, v in gf16_to_idx.items()}
    bins_tr = {a: [] for a in GF16}
    for x in range(1, 4096):
        bins_tr[tr12_4(x)].append(x)

    rng = np.random.default_rng(314159)

    # --- Construction A: Locator-free 4k x 4k block-Hankel B_k(alpha) for k=1,2,3 ---
    Bk_cases = 0
    for k in (1, 2, 3):
        test_list = []
        # Lagrange singular
        xs_lag = list(range(1, k + 1))
        test_list.append((xs_lag, lagrange_g(xs_lag)))
        # Equal amplitudes inside B_0
        xs_eq = bins_tr[0][:k]
        test_list.append((xs_eq, [777] * k))
        # Equal amplitudes inside B_1
        xs_eq1 = bins_tr[idx_to_gf16[1]][:k]
        test_list.append((xs_eq1, [1234] * k))
        # Lagrange inside B_0
        test_list.append((xs_eq, lagrange_g(xs_eq)))
        # Random
        for _ in range(25):
            xs = [int(v) for v in rng.choice(np.arange(1, 4096), size=k, replace=False)]
            gs = [int(v) for v in rng.integers(1, 4096, size=k)]
            test_list.append((xs, gs))
        for xs, gs in test_list:
            S = syndromes(xs, gs, 70)
            detH0 = gf_det(hankel_block(S, k, 0))
            assert detH0 != 0
            detH0_4 = fpow(detH0, 4)
            for a in GF16:
                B = build_B_matrix(S, k, a)
                detB = gf_det(B)
                rhs = detH0_4
                for x in xs:
                    rhs = mul(rhs, tr12_4(x) ^ a)
                assert detB == rhs
                is_empty = all(tr12_4(x) != a for x in xs)
                assert (detB != 0) == is_empty
            Bk_cases += 1

    # Explicit failure counterexamples for B_3(alpha) at k=4 (generic & Lagrange) and k=35 (Lagrange)
    B3_failures = {}
    fail_specs = [
        ("k=4_generic_all_B0", bins_tr[0][:4], [3, 17, 251, 1029]),
        ("k=4_lagrange", list(range(1, 5)), lagrange_g(list(range(1, 5)))),
        ("k=35_lagrange", list(range(1, 36)), lagrange_g(list(range(1, 36)))),
    ]
    for fname, xs, gs in fail_specs:
        S = syndromes(xs, gs, 70)
        vals = [gf_det(build_B_matrix(S, 3, a)) for a in GF16]
        true_empty = [all(tr12_4(x) != a for x in xs) for a in GF16]
        pred_empty = [v != 0 for v in vals]
        mismatches = sum(1 for t, p in zip(true_empty, pred_empty) if t != p)
        assert mismatches > 0, f"expected B3 failure on {fname}"
        if fname == "k=35_lagrange":
            assert len(set(vals)) == 1  # H0=H1=H16=0 => completely blind to alpha!
        B3_failures[fname] = {
            "distinct_det_B3_values": len(set(vals)),
            "mismatched_bins_out_of_16": mismatches,
            "true_occupied_bin_count": sum(1 for e in true_empty if not e),
            "empty_bin_detection_failed": True,
        }

    # --- Construction B: F_16 charpoly chi_h(Y), 4-step bin-idempotent & Krylov rank ---
    def bin_rank_order_key(x: int) -> tuple[int, int]:
        return (gf16_to_idx[tr12_4(x)], x)

    cases_B = []
    # k = 0
    cases_B.append(("k=0_empty", [], []))
    # All 35 Lagrange singular x=1..k
    for k in range(1, 36):
        xs = list(range(1, k + 1))
        cases_B.append((f"lagrange_1..{k}", xs, lagrange_g(xs)))
    # Lagrange all inside B_0 (k=34, k=35) and inside B_1 (k=35)
    for k in (34, 35):
        xs0 = bins_tr[0][:k]
        cases_B.append((f"lagrange_all_B0_k={k}", xs0, lagrange_g(xs0)))
    xs1 = bins_tr[idx_to_gf16[1]][:35]
    cases_B.append(("lagrange_all_B1_k=35", xs1, lagrange_g(xs1)))
    # 34 Lagrange in B_0 + 1 in B_1
    xs34_1 = bins_tr[0][:34] + [bins_tr[idx_to_gf16[1]][0]]
    gs34_1 = lagrange_g(bins_tr[0][:34]) + [999]
    cases_B.append(("34_lagrange_B0_plus_1_B1", xs34_1, gs34_1))
    # Equal amplitudes: 2 in B_0 + 33 elsewhere; 3 in B_0 + 32 elsewhere; all 35 in B_0; all 35 in B_15
    other_pts = [x for x in range(1, 4096) if tr12_4(x) != 0]
    cases_B.append(("eq_amp_2_in_B0_k=35", bins_tr[0][:2] + other_pts[:33], [555] * 35))
    cases_B.append(("eq_amp_3_in_B0_k=35", bins_tr[0][:3] + other_pts[:32], [555] * 35))
    cases_B.append(("eq_amp_all_35_B0", bins_tr[0][:35], [1] * 35))
    cases_B.append(("eq_amp_all_35_B15", bins_tr[idx_to_gf16[15]][:35], [4095] * 35))
    # Singleton in B_0 + singleton in B_1 + 33 in B_2..B_15 (for both k=34 and k=35)
    other2 = [x for x in range(1, 4096) if gf16_to_idx[tr12_4(x)] >= 2]
    cases_B.append(("single_B0_single_B1_k=35", [bins_tr[0][5], bins_tr[idx_to_gf16[1]][7]] + other2[:33], lagrange_g([bins_tr[0][5], bins_tr[idx_to_gf16[1]][7]] + other2[:33])))
    cases_B.append(("single_B0_k=34", [bins_tr[0][9]] + other2[:33], lagrange_g([bins_tr[0][9]] + other2[:33])))
    # 4 extreme shared directed patterns (power-of-2 mapped as in pair_council_02/chair/check.py)
    # plus raw numeric [4061..4095] (all inside numeric Bin 15)
    pow2 = [0, 1]
    for _ in range(4094):
        pow2.append(mul(2, pow2[-1]))
    shared_ext = [
        ("shared_dir_exp_1..35", [pow2[j] for j in range(1, 36)], [1] * 35),
        ("shared_dir_exp_4061..4095", [pow2[j] for j in range(4061, 4096)], [4095] * 35),
        ("shared_dir_exp_stride117", [pow2[i * 117 + 1] for i in range(35)], [1 << (i % 12) for i in range(35)]),
        ("shared_dir_exp_110..144", [pow2[j] for j in range(110, 145)], list(range(1, 36))),
        ("numeric_bin15_4061..4095", list(range(4061, 4096)), lagrange_g(list(range(4061, 4096)))),
    ]
    for dname, xs_d, es_d in shared_ext:
        gs_d = [mul(x, e) for x, e in zip(xs_d, es_d)] if dname.startswith("shared_dir") else es_d
        cases_B.append((dname, xs_d, gs_d))

    # Random cases across k=33, 34, 35 and w_k^2
    p_w = weights_wk2()
    for idx in range(40):
        k = int(rng.choice(36, p=p_w)) if idx < 20 else [33, 34, 35, 35][idx % 4]
        xs = [int(v) for v in rng.choice(np.arange(1, 4096), size=k, replace=False)]
        gs = [int(v) for v in rng.integers(1, 4096, size=k)]
        cases_B.append((f"rand_{idx}_k={k}", xs, gs))

    GF16_set = set(GF16)
    singleton_extracted = 0
    pair_extracted = 0
    schur_tail_checked = 0

    for label, xs, gs in cases_B:
        k = len(xs)
        S = syndromes(xs, gs, 70)
        D = berlekamp_massey_locator(S, 35)
        assert D == pfrom_roots(xs), f"BM mismatch on {label}"

        if k == 0:
            chi = [1]
        else:
            R8 = mod_pow_x(8, D)
            # V(X) = X + X^16 + R8(X) mod D
            x16 = pmod([0] * 16 + [1], D)
            x1 = pmod([0, 1], D)
            V = padd(padd(x1, x16), R8)
            MV = eval_mod_matrix(V, D)
            chi = gf_charpoly(MV)
            # Check exact match with prod_{x in U} (Y + Tr_{12/4}(x)) and all coeffs in GF16
            expected_chi = pfrom_roots([tr12_4(x) for x in xs])
            assert chi == expected_chi, f"chi mismatch on {label}"
            assert all(c in GF16_set for c in chi)

        # Verify (chi(alpha), chi'(alpha)) recovers min(k_alpha, 2) for all 16 bins
        chi_p = pderiv(chi)
        true_counts = {a: sum(1 for x in xs if tr12_4(x) == a) for a in GF16}
        for a in GF16:
            v0 = peval(chi, a)
            v1 = peval(chi_p, a)
            pred = 0 if v0 != 0 else (1 if v1 != 0 else 2)
            assert pred == min(true_counts[a], 2), f"occ mismatch on {label} bin {a}"

        # Verify 4-step bin-bit idempotent splitting when k > 0
        if k > 0:
            V2 = pmulmod(V, V, D)
            V4 = pmulmod(V2, V2, D)
            V8 = pmulmod(V4, V4, D)
            # 4 bin-bit idempotents b_m = gamma_m V + gamma_m^2 V2 + gamma_m^4 V4 + gamma_m^8 V8
            bm = []
            for m in range(4):
                g1 = gamma[m]
                g2 = mul(g1, g1)
                g4 = mul(g2, g2)
                g8 = mul(g4, g4)
                p = padd(
                    padd([mul(g1, c) for c in V], [mul(g2, c) for c in V2]),
                    padd([mul(g4, c) for c in V4], [mul(g8, c) for c in V8]),
                )
                bm.append(p)
            # MSB-first 4-step bin selection (m = 3, 2, 1, 0)
            p_cur = [1]
            h0_idx = 0
            for m in (3, 2, 1, 0):
                q = pmulmod(p_cur, padd([1], bm[m]), D)
                if not q:
                    h0_idx |= 1 << m
                else:
                    p_cur = q
            h0_val = idx_to_gf16[h0_idx]
            expected_h0_idx = min(gf16_to_idx[tr12_4(x)] for x in xs)
            assert h0_idx == expected_h0_idx, f"h0 mismatch on {label}"
            E_h0 = p_cur
            # Check exact idempotent values on all x in U
            for x in xs:
                assert peval(E_h0, x) == (1 if tr12_4(x) == h0_val else 0)

            # Krylov rank test: dim span{X^t E_h0 mod D} == k_{h0}
            k_h0 = true_counts[h0_val]
            krylov_vecs = []
            cur_w = E_h0
            for _ in range(k_h0 + 1):
                krylov_vecs.append(cur_w + [0] * (k - len(cur_w)))
                cur_w = pmod([0] + cur_w, D)
            assert gf_rank(krylov_vecs[:k_h0]) == k_h0
            assert gf_rank(krylov_vecs) == k_h0

            # Instant singleton extraction when k_h0 == 1
            if k_h0 == 1:
                W1 = pmod([0] + E_h0, D)
                # Find any nonzero entry of E_h0
                j0 = next(j for j, c in enumerate(E_h0) if c != 0)
                a_ext = mul(W1[j0], inv(E_h0[j0]))
                g_ext = moment_functional(E_h0, S)
                x_true = next(x for x in xs if tr12_4(x) == h0_val)
                g_true = gs[xs.index(x_true)]
                assert a_ext == x_true and g_ext == g_true
                singleton_extracted += 1

            # Exact bin-restricted moments U_0..U_3 when k_h0 == 2
            if k_h0 == 2:
                U_mom = []
                w = E_h0
                for _ in range(4):
                    U_mom.append(moment_functional(w, S))
                    w = pmod([0] + w, D)
                # Check det(H_2(U)) != 0 even when amplitudes are equal!
                det_U2 = mul(U_mom[0], U_mom[2]) ^ mul(U_mom[1], U_mom[1])
                assert det_U2 != 0
                # Solve quadratic from Krylov dependence of [E_h0, X E_h0, X^2 E_h0]
                W0 = E_h0 + [0] * (k - len(E_h0))
                W1 = pmod([0] + E_h0, D)
                W1 = W1 + [0] * (k - len(W1))
                W2 = pmod([0, 0] + E_h0, D)
                W2 = W2 + [0] * (k - len(W2))
                # Pick 2 independent coordinates of (W0, W1)
                idx_pair = None
                for r1 in range(k):
                    for r2 in range(r1 + 1, k):
                        if (mul(W0[r1], W1[r2]) ^ mul(W0[r2], W1[r1])) != 0:
                            idx_pair = (r1, r2)
                            break
                    if idx_pair:
                        break
                r1, r2 = idx_pair
                p_coef, s_coef = gf_solve([[W0[r1], W1[r1]], [W0[r2], W1[r2]]], [W2[r1], W2[r2]])
                bin_xs = sorted(x for x in xs if tr12_4(x) == h0_val)
                assert s_coef == (bin_xs[0] ^ bin_xs[1]) and p_coef == mul(bin_xs[0], bin_xs[1])
                # Recover amplitudes from U_0, U_1: g0 + g1 = U_0, g0*x0 + g1*x1 = U_1
                g0_rec = mul(U_mom[1] ^ mul(U_mom[0], bin_xs[1]), inv(s_coef))
                g1_rec = U_mom[0] ^ g0_rec
                assert g0_rec == gs[xs.index(bin_xs[0])] and g1_rec == gs[xs.index(bin_xs[1])]
                pair_extracted += 1

        # Verify joint E35+E34 residual S'_0..S'_65 and Schur tail erasure S'_66 when k'==33
        if k == 35:
            ordered = sorted(zip(xs, gs), key=lambda t: bin_rank_order_key(t[0]))
            (a, u), (b, v) = ordered[0], ordered[1]
            rem_xs = [t[0] for t in ordered[2:]]
            rem_gs = [t[1] for t in ordered[2:]]
            Sp = [S[j] ^ mul(u, fpow(a, j)) ^ mul(v, fpow(b, j)) for j in range(70)]
            assert Sp[:66] == syndromes(rem_xs, rem_gs, 66)
            # Schur complement S'_66 = s'^T H_33(S')^{-1} s'
            H33 = hankel_block(Sp, 33, 0)
            svec = Sp[33:66]
            sol = gf_solve(H33, svec)
            s66_schur = 0
            for j in range(33):
                s66_schur ^= mul(svec[j], sol[j])
            assert s66_schur == Sp[66]
            schur_tail_checked += 1

    # --- Construction C: Direct rank-sensitive Hankel pencil tests at k=35 (deg 1) and k=34 (deg 3) ---
    # k=35 Lagrange (34 zero leading minors!)
    xs35 = list(range(1, 36))
    S35 = syndromes(xs35, lagrange_g(xs35), 70)
    assert all(S35[j] == 0 for j in range(34)) and S35[34] == 1
    H0_35 = hankel_block(S35, 35, 0)
    H1_35 = hankel_block(S35, 35, 1)
    assert gf_rank(H0_35) == 35
    for alpha in (1, 17, 35, 36, 256, 4095):
        pencil = [[H1_35[i][j] ^ mul(alpha, H0_35[i][j]) for j in range(35)] for i in range(35)]
        assert gf_rank(pencil) == 35 - (1 if alpha in xs35 else 0)

    # k=34 Lagrange (33 zero leading minors!) + degree-3 test P(X) = (X+a)(X+b)(X+c)
    xs34 = list(range(1, 35))
    S34 = syndromes(xs34, lagrange_g(xs34), 70)
    assert all(S34[j] == 0 for j in range(33)) and S34[33] == 1
    for triple in ((1, 100, 200), (1, 2, 3), (35, 100, 200), (500, 1000, 2000)):
        P = pfrom_roots(list(triple))  # degree 3
        Hp = [[0] * 34 for _ in range(34)]
        for i in range(34):
            for j in range(34):
                val = 0
                for t, c in enumerate(P):
                    val ^= mul(c, S34[i + j + t])
                Hp[i][j] = val
        hits = sum(1 for a in triple if a in xs34)
        assert gf_rank(Hp) == 34 - hits

    return {
        "B_k_locator_free_cases_verified": Bk_cases,
        "B_k_total_bin_checks": Bk_cases * 16,
        "B3_failure_counterexamples": B3_failures,
        "chi_h_and_idempotent_cases_verified": len(cases_B),
        "singleton_bin_1ratio_extractions_verified": singleton_extracted,
        "pair_bin_E2_moment_extractions_verified": pair_extracted,
        "schur_tail_erasure_k33_verified": schur_tail_checked,
        "hankel_pencil_k35_deg1_and_k34_deg3_verified": True,
    }


def section3_counterexamples_and_degree_bounds(geom: dict) -> dict:
    GF16 = geom["GF16_elements"]
    gf16_to_idx = {int(k): v for k, v in geom["GF16_to_bin_idx"].items()}
    idx_to_gf16 = {v: k for k, v in gf16_to_idx.items()}
    bins_tr = {a: [] for a in GF16}
    for x in range(1, 4096):
        bins_tr[tr12_4(x)].append(x)

    # 1. Compressed partial moments & power sums counterexamples
    other = [x for x in range(1, 4096) if tr12_4(x) != 0]
    xs_eq = bins_tr[0][:2] + other[:33]
    gs_eq = [777, 777] + [1 + i for i in range(33)]
    # Weighted bin moments for bin 0: sum_{x in U cap B0} g_x == 0
    bin0_g_sum = gs_eq[0] ^ gs_eq[1]
    assert bin0_g_sum == 0
    # Unweighted power sum contribution of B0 (k_0 = 2 even): 2 * 0^j = 0, and for B1 with 2 points: 2 * alpha^j = 0
    xs_eq1 = bins_tr[idx_to_gf16[1]][:2] + [x for x in range(1, 4096) if tr12_4(x) != idx_to_gf16[1]][:33]
    p_contrib_B1 = [mul(idx_to_gf16[1], 0) for _ in range(16)]  # 1^j ^ 1^j == 0 in char 2
    for j in range(16):
        s_b1 = fpow(idx_to_gf16[1], j) ^ fpow(idx_to_gf16[1], j)
        assert s_b1 == 0

    # Lagrange in B_0 (k=35): all partial moments a = 0..33 are ZERO!
    xs_lag35_B0 = bins_tr[0][:35]
    gs_lag35_B0 = lagrange_g(xs_lag35_B0)
    S_lag35_B0 = syndromes(xs_lag35_B0, gs_lag35_B0, 70)
    assert all(S_lag35_B0[a] == 0 for a in range(34)) and S_lag35_B0[34] == 1

    # 34 Lagrange in B_0 + 1 in B_1: B_0 contributes 0 to all partial moments a = 0..32!
    xs_34_B0 = bins_tr[0][:34]
    gs_34_B0 = lagrange_g(xs_34_B0)
    S_B0_only = syndromes(xs_34_B0, gs_34_B0, 35)
    assert all(S_B0_only[a] == 0 for a in range(33)) and S_B0_only[33] == 1

    # 2. Scaling-Translate Covering Degree Lower Bounds (k=35 and k=34)
    # Build sets for both numeric V8 and trace W8_tr, for B_0 and B_1
    bin_defs = {
        "numeric_B0": set(range(1, 256)),
        "numeric_B1": set(range(256, 512)),
        "trace_B0": set(bins_tr[0]),
        "trace_B1": set(bins_tr[idx_to_gf16[1]]),
    }

    def greedy_max_cover(B: set[int], k: int) -> tuple[list[int], int]:
        # Choose k distinct c_i outside B so t=1 is UNCOVERED (1 not in c_i^{-1} B)
        # and |union_{i=1}^k c_i^{-1} B| is maximized.
        B_log = [LOG[x] for x in B]
        cands = [x for x in range(1, 4096) if x not in B]
        covered = np.zeros(N, dtype=np.bool_)
        chosen = []
        B_arr = np.array(B_log, dtype=np.int32)
        for _ in range(k):
            best_c = -1
            best_gain = -1
            # Test candidates deterministically (stride 1 for exact greedy)
            # Vectorize over candidates in chunks? Only 3840 cands x 256 = 983k ops, super fast with numpy!
            uncov_idx = np.flatnonzero(~covered)
            if len(uncov_idx) <= 1:
                # Only t=1 left (log=0), pick any remaining cand
                for c in cands:
                    if c not in chosen:
                        chosen.append(c)
                        break
                continue
            # Count hits: t in c^{-1} B <=> (log(t) + log(c)) mod N in B_log
            # Equivalently, for each u in uncov_idx, c contributes 1 iff log(c) in (B_log - u) mod N.
            # Histogram of (b - u) mod N over all b in B_log, u in uncov_idx!
            # Wait: for fast exact greedy, convolve indicator of ~covered and B_log via FFT or simple loop over uncov_idx!
            # Since len(uncov_idx) shrinks fast (4095 -> 3840 -> ... -> 200), use numpy bincount or FFT!
            # Exact integer correlation using np.fft.rfft is O(N log N) ~ 0.1 ms per step!
            # Actually, check exactness: let's compute exact counts for top candidates!
            a_vec = (~covered).astype(np.float64)
            b_vec = np.zeros(N, dtype=np.float64)
            b_vec[B_arr] = 1.0
            # gain(c) = sum_u a_vec[u] * b_vec[(u + log(c)) % N] = irfft(conj(rfft(a)) * rfft(b))[log(c)]
            corr = np.fft.irfft(np.conj(np.fft.rfft(a_vec)) * np.fft.rfft(b_vec), n=N)
            gains = np.rint(corr).astype(np.int32)
            for c in chosen:
                gains[LOG[c]] = -1
            for b in B_log:
                gains[b] = -1  # c must not be in B
            best_log = int(np.argmax(gains))
            best_c = EXP[best_log]
            chosen.append(best_c)
            covered[(B_arr - best_log) % N] = True
        assert not covered[0]  # t=1 (log 0) is strictly uncovered!
        return chosen, int(covered.sum())

    scaling_bounds = {}
    for bname, Bset in bin_defs.items():
        for k in (35, 34):
            U_witness, cov_sz = greedy_max_cover(Bset, k)
            assert len(set(U_witness)) == k and all(c not in Bset for c in U_witness)
            # Independently verify Z = union c^{-1} B directly in GF(2^12)
            Z = set()
            for c in U_witness:
                ci = inv(c)
                for b in Bset:
                    Z.add(mul(ci, b))
            assert len(Z) == cov_sz and 1 not in Z
            # Verify scaling identity S_{k-1+r}(t*U) = t^r * S_{k-1+r}(U) directly on syndromes for sample t's
            # (and verify all 4095 t's for trace_B0 k=35!)
            S_base = syndromes(U_witness, lagrange_g(U_witness), 70)
            assert all(S_base[j] == 0 for j in range(k - 1)) and S_base[k - 1] == 1
            t_check = list(range(1, 4096)) if (bname == "trace_B0" and k == 35) else [1, 2, 7, 137, 2048, 4095]
            for t in t_check:
                tU = [mul(t, c) for c in U_witness]
                # Check membership in Z matches tU cap B != empty
                assert (t in Z) == any(x in Bset for x in tU)
                if t in (1, 2, 7, 137, 4095):
                    St = syndromes(tU, lagrange_g(tU), 70)
                    assert all(St[j] == 0 for j in range(k - 1)) and St[k - 1] == 1
                    for j in range(k, 70):
                        assert St[j] == mul(S_base[j], fpow(t, j - (k - 1)))
            max_t_deg = 70 - k  # 35 for k=35, 36 for k=34
            deg_lb = (cov_sz + max_t_deg - 1) // max_t_deg
            scaling_bounds[f"{bname}_k={k}"] = {
                "bin_size": len(Bset),
                "Z_covered_zeros": cov_sz,
                "max_t_degree_of_S_on_Lagrange_slice": max_t_deg,
                "min_F_poly_or_matrix_degree": deg_lb,
                "witness_U_first5": U_witness[:5],
            }

    # Reverse vanishing direction (F=0 <=> U cap B_0 == empty) for trace_B0 using GF16 closure
    # Choose 15 elements in GF16* (all give same translate B_0!), 15 in a*GF16*, 5 in b*GF16*
    GF16_nz = [a for a in GF16 if a != 0]
    B0_tr = set(bins_tr[0])
    # Pick coset reps: 1 (in B0? check if 1 in B0!), find one element in B0 and two outside
    c1 = next(x for x in B0_tr)  # c1 in B0 so t=1 IS in Z!
    coset1 = [mul(c1, a) for a in GF16_nz]
    c2 = next(x for x in range(1, 4096) if x not in coset1)
    coset2 = [mul(c2, a) for a in GF16_nz]
    c3 = next(x for x in range(1, 4096) if x not in coset1 and x not in coset2)
    coset3 = [mul(c3, a) for a in GF16_nz][:5]
    U_rev = coset1 + coset2 + coset3
    assert len(set(U_rev)) == 35
    Z_rev = set()
    for c in U_rev:
        ci = inv(c)
        for b in B0_tr:
            Z_rev.add(mul(ci, b))
    assert 1 in Z_rev
    zeros_rev = N - len(Z_rev)
    deg_lb_rev = (zeros_rev + 35 - 1) // 35
    scaling_bounds["trace_B0_reverse_vanish_k=35"] = {
        "Z_nonempty_count": len(Z_rev),
        "empty_zeros_count": zeros_rev,
        "min_F_poly_or_matrix_degree": deg_lb_rev,
    }

    return {
        "equal_amp_bin0_sum": bin0_g_sum,
        "lagrange_B0_k35_zero_prefix_len": 34,
        "lagrange_34_B0_zero_prefix_len": 33,
        "scaling_translate_degree_bounds": scaling_bounds,
    }


def section4_generalized_filters() -> dict:
    """Exact integer selector-bit lower bounds for position-folding F_2-linear filters."""
    k = 35
    universe = math.comb(N, k) * (N ** k)
    results = {}
    for b in (2, 3, 4):
        c_max = 69 // (2 * b - 1)
        by_c = {}
        min_bits_all_c = None
        min_c = None
        for c in range(1, c_max + 1):
            d = 69 - (2 * b - 1) * c
            # Max Frobenius span D <= floor(c_max / c), D power of 2
            ratio = c_max // c
            D = 1 << (ratio.bit_length() - 1)
            h = D - 1
            m = N - d
            q, rem = divmod(m, c)
            good = 0
            for i in range(min(d, k) + 1):
                r = k - i
                # Sum over j = 0..r surviving live points
                tail = 0
                for j in range(r + 1):
                    if j <= b:
                        nsub = math.comb(m, j)
                    else:
                        ub = math.comb(q, b) * math.comb(b * c, j)
                        if rem > 0 and b >= 1:
                            ub += math.comb(q, b - 1) * math.comb((b - 1) * c + rem, j)
                        nsub = min(math.comb(m, j), ub)
                    if nsub == 0:
                        continue
                    term = nsub * math.comb(m - j, r - j) * ((N - h) ** j) * (h ** (r - j))
                    tail += term
                good += math.comb(d, i) * (N ** i) * tail
            bits = ((universe - 1) // good).bit_length()
            assert (good << (bits - 1)) < universe <= (good << bits)
            by_c[str(c)] = {
                "dead_d": d,
                "frob_span_D": D,
                "amp_kernel_h": h,
                "minimum_selector_bits": bits,
            }
            if min_bits_all_c is None or bits < min_bits_all_c:
                min_bits_all_c = bits
                min_c = c
        results[f"b={b}"] = {
            "c_max": c_max,
            "global_min_selector_bits_over_all_nonconstant_folding": min_bits_all_c,
            "arg_min_c": min_c,
            "sample_c": {str(cc): by_c[str(cc)] for cc in sorted({1, 2, 3, min_c, c_max}) if str(cc) in by_c},
        }
    return results


def section5_walsh_fourier_bounds() -> dict:
    """Exact rational/integer Walsh-Fourier parity & T-gate bounds for canonical, 16-bin, and order-free."""
    def exact_lambda(N_tail: int, k_tail: int = 33, max_z: int = 69) -> tuple[Fraction, int]:
        # Compute max_{0<=z<=max_z} |[t^k_tail] (1+t)^z (1 - t/N)^{N_tail - z}| / C(N_tail, k_tail)
        denom = math.comb(N_tail, k_tail) * (N ** k_tail)
        best_num = -1
        best_z = -1
        for z in range(max_z + 1):
            # Coefficient of t^k_tail in (1+t)^z * (N - t)^{N_tail - z} * N^{z - N_tail}...
            # Multiply by N^{k_tail}: coeff of t^k_tail in (1 + t)^z * (1 - t/N)^{N_tail - z} * N^{k_tail}
            # = sum_{j=0}^{min(z, k_tail)} C(z, j) * N^j * C(N_tail - z, k_tail - j) * (-1)^{k_tail - j}
            s = 0
            for j in range(min(z, k_tail) + 1):
                c1 = math.comb(z, j)
                c2 = math.comb(N_tail - z, k_tail - j)
                term = c1 * c2 * (N ** j)
                if (k_tail - j) & 1:
                    s -= term
                else:
                    s += term
            ab = abs(s)
            if ab > best_num:
                best_num = ab
                best_z = z
        return Fraction(best_num, denom), best_z

    def solve_bounds(P: Fraction, M_count: int, lam: Fraction, c_bits: int) -> dict:
        C = 1 << c_bits
        # 1) Adaptive: P <= C * (1 + 2^d * lam) <=> (P - C) / (C * lam) <= 2^d
        rhs_ad = (P - C) / (C * lam)
        assert rhs_ad > 0
        # Smallest integer d with 2^d >= rhs_ad
        d_ad = 0
        while Fraction(1 << d_ad, 1) < rhs_ad:
            d_ad += 1
        assert Fraction(1 << (d_ad - 1), 1) < rhs_ad <= Fraction(1 << d_ad, 1)

        # 2) Two groups after c: P <= C * (1 + lam * sqrt(2^d * M_count))
        # <=> ((P - C) / (C * lam))^2 / M_count <= 2^d
        rhs_2g = ((P - C) / (C * lam)) ** 2 / M_count
        d_2g = 0
        while Fraction(1 << d_2g, 1) < rhs_2g:
            d_2g += 1
        assert Fraction(1 << (d_2g - 1), 1) < rhs_2g <= Fraction(1 << d_2g, 1)

        # 3) Non-adaptive (independent of c): P <= C + lam * sqrt(2^d * M_count * C)
        # <=> ((P - C) / lam)^2 / (M_count * C) <= 2^d
        rhs_na = ((P - C) / lam) ** 2 / (M_count * C)
        d_na = 0
        while Fraction(1 << d_na, 1) < rhs_na:
            d_na += 1
        assert Fraction(1 << (d_na - 1), 1) < rhs_na <= Fraction(1 << d_na, 1)

        # Consequence for T-gates: 2*t + 48 >= d_na
        t_min = max(0, (d_na - 48 + 1) // 2)
        return {
            "c_bits": c_bits,
            "d_adaptive": d_ad,
            "d_two_groups": d_2g,
            "d_nonadaptive": d_na,
            "t_min_nonadaptive": t_min,
        }

    lam_3839, z_3839 = exact_lambda(3839)
    lam_3840, z_3840 = exact_lambda(3840)
    lam_4093, z_4093 = exact_lambda(4093)

    P_canon = Fraction(math.comb(256, 2) * (N ** 2), 1)
    P_bin16 = Fraction(math.comb(255, 2) * (N ** 2), 1)
    M_unord = math.comb(N, 2) * (N ** 2)
    P_orderfree = Fraction(M_unord, math.comb(35, 2))  # M_unord / 595

    out = {
        "lambda_3839": {"z_max": z_3839, "float_approx": float(lam_3839)},
        "lambda_3840": {"z_max": z_3840, "float_approx": float(lam_3840)},
        "lambda_4093": {"z_max": z_4093, "float_approx": float(lam_4093)},
        "canonical_numeric_astra_cross_check": {
            "Q877_c37": solve_bounds(P_canon, int(P_canon), lam_3839, 37),
            "Q876_c36": solve_bounds(P_canon, int(P_canon), lam_3839, 36),
        },
        "bin16_relaxed": {
            "Q877_c37": solve_bounds(P_bin16, int(P_bin16), lam_3840, 37),
            "Q876_c36": solve_bounds(P_bin16, int(P_bin16), lam_3840, 36),
        },
        "order_free_any_pair": {
            "Q877_c37": solve_bounds(P_orderfree, M_unord, lam_4093, 37),
            "Q876_c36": solve_bounds(P_orderfree, M_unord, lam_4093, 36),
        },
    }
    # Assert exact reproduction of Astra's published thresholds (208, 376, 413, t>=183)
    ac = out["canonical_numeric_astra_cross_check"]["Q877_c37"]
    assert (ac["d_adaptive"], ac["d_two_groups"], ac["d_nonadaptive"], ac["t_min_nonadaptive"]) == (208, 376, 413, 183)
    return out


def section6_affine_width_888_and_occupancy(geom: dict) -> dict:
    """Verify F_2-rank 888 under 16-bin relaxation + empirical/exact first-bin occupancy on w_k^2."""
    GF16 = geom["GF16_elements"]
    gf16_to_idx = {int(k): v for k, v in geom["GF16_to_bin_idx"].items()}
    idx_to_gf16 = {v: k for k, v in gf16_to_idx.items()}
    bins_tr = {a: [] for a in GF16}
    for x in range(1, 4096):
        bins_tr[tr12_4(x)].append(x)

    def pack_words(words: list[int]) -> int:
        res = 0
        for i, w in enumerate(words):
            res |= (w & 0xFFF) << (12 * i)
        return res

    # Generate 1000 valid 16-bin-relaxed weight-35 instances spanning all bin pairs (h_a <= h_b)
    # and check F_2-rank of (S_0..S_69, a, u, b, v) AND (D_0..D_34, N_0..N_34, a, u, b, v)
    rng = np.random.default_rng(8882026)
    rows_S = []
    rows_DN = []
    # Include base point with all 0? No, test affine rank = rank of differences (v_i - v_0) + 1?
    # Better: check linear rank of [1 | v_i] (homogeneous 889 bits => affine dim 888 iff rank == 889!)
    for idx in range(1050):
        # Choose h_a <= h_b systematically for first 256 cases, then random
        if idx < 136:
            # All pairs 0 <= ha <= hb <= 15
            pairs = [(ha, hb) for ha in range(16) for hb in range(ha, 16)]
            ha, hb = pairs[idx]
        else:
            ha = int(rng.integers(0, 15))
            hb = int(rng.integers(ha, 16))
        pool_a = bins_tr[idx_to_gf16[ha]]
        pool_b = bins_tr[idx_to_gf16[hb]]
        pool_tail = [x for h in range(hb, 16) for x in bins_tr[idx_to_gf16[h]]]
        if ha == hb:
            # Put 2 in ha, 33 strictly above if hb < 15 else all 35 in bin 15
            if hb < 15:
                tail_strict = [x for h in range(hb + 1, 16) for x in bins_tr[idx_to_gf16[h]]]
                ab = [int(v) for v in rng.choice(pool_a, size=2, replace=False)]
                rest = [int(v) for v in rng.choice(tail_strict, size=33, replace=False)]
                a, b = ab[0], ab[1]
            else:
                pts = [int(v) for v in rng.choice(pool_a, size=35, replace=False)]
                a, b, rest = pts[0], pts[1], pts[2:]
        else:
            a = int(rng.choice(pool_a))
            b = int(rng.choice(pool_b))
            tail_strict = [x for h in range(hb + 1, 16) for x in bins_tr[idx_to_gf16[h]]]
            if len(tail_strict) >= 33:
                rest = [int(v) for v in rng.choice(tail_strict, size=33, replace=False)]
            else:
                rem_pool = [x for x in pool_tail if x != a and x != b]
                rest = [int(v) for v in rng.choice(rem_pool, size=33, replace=False)]
        xs = [a, b] + rest
        gs = [int(v) for v in rng.integers(1, 4096, size=35)]
        u, v = gs[0], gs[1]
        S = syndromes(xs, gs, 70)
        D = pfrom_roots(xs)
        # N(X) = sum g_i D(X)/(X+x_i), degree <= 34: compute via D_rev * S_rev? Simpler: S(t) * D_rev(t) mod t^35!
        D_rev = list(reversed(D))
        N_rev = pmul(D_rev, S[:35])[:35]
        N_rev += [0] * (35 - len(N_rev))
        N_poly = list(reversed(N_rev))
        # Append constant bit 1 to verify full AFFINE dimension 888 (rank 889)
        rows_S.append((pack_words(S + [a, u, b, v]) << 1) | 1)
        rows_DN.append((pack_words(D[:35] + N_poly + [a, u, b, v]) << 1) | 1)

    aff_dim_S = gf2_rank(rows_S) - 1
    aff_dim_DN = gf2_rank(rows_DN) - 1
    assert aff_dim_S == 888 and aff_dim_DN == 888

    # Exact first-bin occupancy distribution under w_k^2 (Monte Carlo 102400 draws + exact analytical k=35)
    p_w = weights_wk2()
    rng2 = np.random.default_rng(0x76D310)
    ks = rng2.choice(36, size=102400, p=p_w)
    # Exact analytical distribution of k_{h0} (count in FIRST occupied bin) at k=35 on 16 bins (sizes 255, 256*15)
    # Pr[first occupied bin is h and has m points] = sum_{h=0}^{15} C(s_h, m) C(rem_h, 35-m) / C(4095, 35)
    total_35 = math.comb(4095, 35)
    exact_k35_first_bin = {}
    for m in range(1, 10):
        ways = 0
        rem = 4095
        for h in range(16):
            sh = 255 if h == 0 else 256
            rem -= sh
            ways += math.comb(sh, m) * math.comb(rem, 35 - m)
        exact_k35_first_bin[str(m)] = ways / total_35
    p_ge4_k35 = 1.0 - sum(exact_k35_first_bin[str(m)] for m in (1, 2, 3))
    # Also exact probability that Bin 0 itself has m points at k=35
    exact_k35_bin0 = {str(m): math.comb(255, m) * math.comb(3840, 35 - m) / total_35 for m in range(5)}
    exact_k35_bin0["ge4"] = 1.0 - sum(exact_k35_bin0[str(m)] for m in range(4))

    return {
        "affine_dimension_S_plus_two_pairs_bin16": aff_dim_S,
        "affine_dimension_DN_plus_two_pairs_bin16": aff_dim_DN,
        "wk2_102400_sample_k35_fraction": float(np.mean(ks == 35)),
        "wk2_102400_sample_k34_fraction": float(np.mean(ks == 34)),
        "wk2_102400_sample_k_le33_fraction": float(np.mean(ks <= 33)),
        "exact_k35_first_occupied_bin_count_prob": {
            "m=1": round(exact_k35_first_bin["1"], 6),
            "m=2": round(exact_k35_first_bin["2"], 6),
            "m=3": round(exact_k35_first_bin["3"], 6),
            "m>=4": round(p_ge4_k35, 6),
        },
        "exact_k35_bin0_count_prob": {k_: round(v_, 6) for k_, v_ in exact_k35_bin0.items()},
    }


def main() -> None:
    t0 = time.monotonic()
    geom = section1_finite_geometry()
    pos = section2_positive_constructions(geom)
    cex = section3_counterexamples_and_degree_bounds(geom)
    flt = section4_generalized_filters()
    wf = section5_walsh_fourier_bounds()
    aff = section6_affine_width_888_and_occupancy(geom)

    # Budget projection constants (from pair_council_02/RESULTS.json and BRIEF.md)
    R0 = 1.1912604648115832
    partial_T = 112357
    missing_budget_876 = 290e9 / (R0 * 876 * 876) - partial_T
    missing_budget_889 = 290e9 / (R0 * 889 * 889) - partial_T
    e35_e34_share_ex_upd = missing_budget_876 / 16.0
    e35_e34_share_inc_upd = e35_e34_share_ex_upd + 2 * (2325 + 2283)

    # Projected cost audit for Tr_{12/4} bin-idempotent selector (using 42 T/mul12)
    # R6 (157) + R7 (135) + R8 (135) = 427 mul12 -> V(X); plus V2,V4,V8 = R9,R10,R11 (3*135 = 405 mul12);
    # plus 4 bin-idempotent modular multiplies (4*139 = 556 mul12) = 1388 mul12 one way (before D recon & intra-bin!).
    proj = {
        "R0": R0,
        "partial_T_Q876": partial_T,
        "missing_budget_Q876": round(missing_budget_876, 6),
        "missing_budget_Q889": round(missing_budget_889, 6),
        "diagnostic_E35_E34_share_ex_updates_both_ways": round(e35_e34_share_ex_upd, 6),
        "diagnostic_E35_E34_share_inc_updates_both_ways": round(e35_e34_share_inc_upd, 6),
        "Tr12_4_V_only_R6_R7_R8_mul12_one_way": 427,
        "Tr12_4_V_only_T_both_ways": 427 * 42 * 2,
        "Tr12_4_4bit_bin_idempotent_mul12_one_way_excluding_D_and_intrabin": 1388,
        "Tr12_4_4bit_bin_idempotent_T_both_ways_excluding_D_and_intrabin": 1388 * 42 * 2,
        "Tr12_4_min_width_Q_with_active_operator": 1260,
        "budget_290B_at_Q1260": round(290e9 / (R0 * 1260 * 1260), 2),
        "build_approved": False,
    }

    receipt = {
        "VERIFIED": {
            "scope": "Exact finite-geometry proofs, algebraic constructions, counterexamples, and exact integer lower bounds over GF(2^12) (0x1053). No gate-level circuit synthesized or verified on 100k HMR shots.",
            "section1_finite_geometry": geom,
            "section2_positive_constructions": pos,
            "section3_counterexamples_and_degree_bounds": cex,
            "section4_generalized_filters": flt,
            "section5_walsh_fourier_bounds": wf,
            "section6_affine_width_888_and_occupancy": aff,
            "elapsed_s": round(time.monotonic() - t0, 3),
        },
        "PROJECTED": proj,
    }
    Path("receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print("ALL ASSERTIONS PASSED in", receipt["VERIFIED"]["elapsed_s"], "s")
    print("Scaling-translate degree bounds:", json.dumps(cex["scaling_translate_degree_bounds"], indent=2))
    print("Generalized FILTERS bounds:", json.dumps(flt, indent=2))
    print("Walsh-Fourier bounds:", json.dumps(wf, indent=2))
    print("Affine width & occupancy:", json.dumps(aff, indent=2))


if __name__ == "__main__":
    main()
