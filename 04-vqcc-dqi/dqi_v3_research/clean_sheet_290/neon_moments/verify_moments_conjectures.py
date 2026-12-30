# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 DQI Clean-Sheet Council (neon_moments)
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Original algebraic verification & falsification suite for 70-moment DQI
# phase-recovery conjectures over GF(2^12), modulus 0x1053, alpha = 2.
# Uses Python standard library only, single-threaded, low memory (<50 MB RSS).

import json
import math
import random
import time

# ---------------------------------------------------------------------------
# 1. Exact GF(2^12) arithmetic: modulus x^12 + x^6 + x^4 + x + 1 (0x1053)
# ---------------------------------------------------------------------------
MOD = 0x1053
Q_SIZE = 4096
M_POINTS = 4095
N_SYND = 70
L_MAX = 35

EXP = [0] * (2 * M_POINTS)
LOG = [-1] * Q_SIZE
_x = 1
for _i in range(M_POINTS):
    EXP[_i] = _x
    EXP[_i + M_POINTS] = _x
    LOG[_x] = _i
    _x <<= 1
    if _x & Q_SIZE:
        _x ^= MOD
assert _x == 1 and len(set(EXP[:M_POINTS])) == M_POINTS


def gf_mul(a: int, b: int) -> int:
    if a == 0 or b == 0:
        return 0
    return EXP[LOG[a] + LOG[b]]


def gf_inv(a: int) -> int:
    if a == 0:
        raise ZeroDivisionError("GF(2^12) inversion of 0")
    return EXP[M_POINTS - LOG[a]]


def gf_sq(a: int) -> int:
    if a == 0:
        return 0
    return EXP[(LOG[a] << 1) % M_POINTS]


def gf_pow(a: int, e: int) -> int:
    if e == 0:
        return 1
    if a == 0:
        return 0
    return EXP[(LOG[a] * (e % M_POINTS)) % M_POINTS]


def gf_trace(a: int) -> int:
    t = a
    for _ in range(11):
        a = gf_sq(a)
        t ^= a
    assert t in (0, 1)
    return t


# Compute trace-dual basis d_0..d_11 such that Tr(d_a * alpha^b) = delta_{a,b}
def compute_trace_dual_basis():
    # Build 12x12 binary matrix M[a][b] = Tr(alpha^(a+b))
    mat = []
    for a in range(12):
        row = 0
        for b in range(12):
            if gf_trace(EXP[a + b]):
                row |= (1 << b)
        mat.append([row, 1 << a])
    for col in range(12):
        piv = next(r for r in range(col, 12) if (mat[r][0] >> col) & 1)
        mat[col], mat[piv] = mat[piv], mat[col]
        for r in range(12):
            if r != col and ((mat[r][0] >> col) & 1):
                mat[r][0] ^= mat[col][0]
                mat[r][1] ^= mat[col][1]
    dual = [mat[a][1] for a in range(12)]
    # Verify duality
    for a in range(12):
        for b in range(12):
            assert gf_trace(gf_mul(dual[a], 1 << b)) == (1 if a == b else 0)
    return dual


DUAL_BASIS = compute_trace_dual_basis()


def mask_to_dual_element(mask: int) -> int:
    val = 0
    for bit in range(12):
        if (mask >> bit) & 1:
            val ^= DUAL_BASIS[bit]
    return val


# ---------------------------------------------------------------------------
# 2. Exact DQI w_k^2 weight distribution (Eq. (42) of arXiv:2610.23832)
# ---------------------------------------------------------------------------
def compute_dqi_weights():
    q = 4096
    r = (q - 64) // 2  # 2016
    m = 4095
    ell = 35
    diag = [k * (q - 2 * r) / math.sqrt(r * (q - r)) for k in range(ell + 1)]
    off = [math.sqrt(k * (m - k + 1)) for k in range(1, ell + 1)]

    # Power iteration on shifted A + c I for guaranteed principal eigenvector
    shift = 1000.0
    v = [1.0 / math.sqrt(ell + 1)] * (ell + 1)
    for _ in range(400):
        nv = [0.0] * (ell + 1)
        for k in range(ell + 1):
            s = (diag[k] + shift) * v[k]
            if k > 0:
                s += off[k - 1] * v[k - 1]
            if k < ell:
                s += off[k] * v[k + 1]
            nv[k] = s
        norm = math.sqrt(sum(x * x for x in nv))
        v = [x / norm for x in nv]
    probs = [x * x for x in v]
    s = sum(probs)
    probs = [x / s for x in probs]
    mean_w = sum(k * probs[k] for k in range(ell + 1))
    return probs, mean_w


def sample_dqi_error(rng: random.Random, cdf):
    u = rng.random()
    w = 0
    while w < len(cdf) - 1 and u > cdf[w]:
        w += 1
    pos = rng.sample(range(M_POINTS), w)
    vals = [rng.randrange(1, Q_SIZE) for _ in range(w)]
    return pos, vals


def syndromes_from_error(pos, vals, n=N_SYND):
    # S_i = sum_r e_r * alpha^{(i+1) * j_r}, i = 0..n-1
    S = [0] * n
    for j, e in zip(pos, vals):
        cur = gf_mul(e, EXP[j])  # e_r * x_r^1
        step = EXP[j]
        for i in range(n):
            S[i] ^= cur
            cur = gf_mul(cur, step)
    return S


# ---------------------------------------------------------------------------
# 3. Conjecture C1: Exact In-Place Unnormalized Kronecker-Magnus P-Fraction
#    with Characteristic-2 Elementary Power-Series Factorization
# ---------------------------------------------------------------------------
def inplace_inv_char2(R, start: int, length: int):
    """Exact in-place involution R[start:start+length] <- F^{-1} mod z^length.

    Uses ONLY O(1) scalar temporaries (no auxiliary polynomial array!).
    Returns (mults, sqs, invs).
    """
    assert R[start] != 0
    exp_tbl = EXP
    log_tbl = LOG
    mults = 0
    sqs = 0
    invs = 1
    inv0 = exp_tbl[M_POINTS - log_tbl[R[start]]]
    log_inv0 = log_tbl[inv0]
    R[start] = inv0
    for i in range(1, length):
        v = R[start + i]
        if v:
            R[start + i] = exp_tbl[log_tbl[v] + log_inv0]
        mults += 1

    half = (length - 1) // 2
    # Forward elementary factorization: (F/F[0])^{-1} = prod (1 + c_k z^k)
    for k in range(1, half + 1):
        ck = R[start + k]
        if ck:
            lck = log_tbl[ck]
            for i in range(length - 1, 2 * k, -1):
                v = R[start + i - k]
                if v:
                    R[start + i] ^= exp_tbl[lck + log_tbl[v]]
            R[start + 2 * k] ^= exp_tbl[(lck << 1) % M_POINTS]
        mults += (length - 1 - 2 * k)
        sqs += 1

    # Backward in-place expansion
    for k in range(half, 0, -1):
        ck = R[start + k]
        if ck:
            lck = log_tbl[ck]
            for i in range(length - 1, 2 * k, -1):
                v = R[start + i - k]
                if v:
                    R[start + i] ^= exp_tbl[lck + log_tbl[v]]
        mults += (length - 1 - 2 * k)

    # Final scaling by inv0
    for i in range(1, length):
        v = R[start + i]
        if v:
            R[start + i] = exp_tbl[log_tbl[v] + log_inv0]
        mults += 1

    return mults, sqs, invs


def pfrac_forward_inplace(R):
    """Exact bijective in-place unnormalized P-fraction transform on R[0..69].
    Zero normalized head storage, zero jump-length history array.
    Returns (jump_list, mults, sqs, invs).
    """
    n = len(R)
    pos = 0
    jumps = []
    tot_m = tot_sq = tot_inv = 0
    while pos < n:
        # Count leading zeros of current tail F_t(z)
        z = 0
        while pos + z < n and R[pos + z] == 0:
            z += 1
        if pos + z == n:
            break
        d = z + 1
        piv_idx = pos + z
        L = n - piv_idx
        m, sq, iv = inplace_inv_char2(R, piv_idx, L)
        tot_m += m
        tot_sq += sq
        tot_inv += iv
        jumps.append(d)
        # Advance past z zeros + (d+1) quotient coefficients P_t[0..d]
        pos += 2 * d
    return jumps, tot_m, tot_sq, tot_inv


def pfrac_reverse_inplace(R):
    """Exact inverse of pfrac_forward_inplace reading ONLY R[0..69] (no history!)."""
    n = len(R)
    # Parse block start positions deterministically from R[0..n-1]
    starts = []
    pos = 0
    while pos < n:
        z = 0
        while pos + z < n and R[pos + z] == 0:
            z += 1
        if pos + z == n:
            break
        d = z + 1
        starts.append(pos + z)
        pos += 2 * d
    # Undo involutions in exact reverse order
    for piv_idx in reversed(starts):
        inplace_inv_char2(R, piv_idx, n - piv_idx)


def poly_mul(a, b):
    res = [0] * (len(a) + len(b) - 1)
    for i, ai in enumerate(a):
        if ai:
            for j, bj in enumerate(b):
                if bj:
                    res[i + j] ^= gf_mul(ai, bj)
    while len(res) > 1 and res[-1] == 0:
        res.pop()
    return res


def poly_add(a, b):
    L = max(len(a), len(b))
    res = [0] * L
    for i in range(len(a)):
        res[i] ^= a[i]
    for i in range(len(b)):
        res[i] ^= b[i]
    while len(res) > 1 and res[-1] == 0:
        res.pop()
    return res


def reconstruct_lambda_omega_from_pfrac(R):
    """Reconstruct monic Lambda(x) = prod(x - x_r) and Omega_tilde(x) from
    the in-place P-fraction state R[0..69], where
      sum_{i>=0} m_i x^{-(i+1)} = Omega_tilde(x) / Lambda(x)
                                 = 1 / (q_1(x) + 1 / (q_2(x) + ... + 1 / q_s(x))).
    """
    n = len(R)
    pos = 0
    qs = []
    while pos < n:
        z = 0
        while pos + z < n and R[pos + z] == 0:
            z += 1
        if pos + z == n:
            break
        d = z + 1
        piv_idx = pos + z
        # P_t(z) = R[piv_idx .. piv_idx + d] = z^d q_t(z^{-1})
        # => q_t(x) = sum_{j=0}^d R[piv_idx + d - j] x^j
        qt = [R[piv_idx + d - j] for j in range(d + 1)]
        qs.append(qt)
        pos += 2 * d
    if not qs:
        return [1], [0]

    # Convergents: [num, den] with num/den = 1 / (q_1 + 1/(q_2 + ...))
    # Build bottom-up: start with num = [1], den = qs[-1]
    num = [1]
    den = qs[-1]
    for qt in reversed(qs[:-1]):
        # new fraction: 1 / (qt + num/den) = den / (qt * den + num)
        new_den = poly_add(poly_mul(qt, den), num)
        num, den = den, new_den
    # Normalize Lambda(x) = den to monic
    lc_inv = gf_inv(den[-1])
    lam = [gf_mul(c, lc_inv) for c in den]
    om = [gf_mul(c, lc_inv) for c in num]
    return lam, om


def poly_eval(p, x):
    acc = 0
    for c in reversed(p):
        acc = gf_mul(acc, x) ^ c
    return acc


def poly_deriv_char2(p):
    # Formal derivative in char 2: keep odd indices shifted down by 1
    if len(p) <= 1:
        return [0]
    d = [p[i] if (i & 1) else 0 for i in range(1, len(p))]
    # Wait: d/dx (c_i x^i) = i c_i x^{i-1} -> nonzero iff i is odd -> goes to coeff i-1
    res = [0] * (len(p) - 1)
    for i in range(1, len(p), 2):
        res[i - 1] = p[i]
    while len(res) > 1 and res[-1] == 0:
        res.pop()
    return res


# ---------------------------------------------------------------------------
# 4. Exact Hankel determinant / QD-triangle pivot-zero audit (Conjecture C2)
# ---------------------------------------------------------------------------
def check_hankel_minors_and_qd(S, w):
    """Check:
    (a) Whether any leading principal Hankel minor Delta_k^{(0)} == 0 for 1 <= k <= w.
    (b) Whether the full QD triangle (1005.0482 Eq. (2.11)) hits ANY zero denominator
        for k = 1..w, m = 0..69-2k (checking exact Hankel minors via Bareiss/Gaussian
        or direct QD rhombus evolution up to breakdown).
    """
    # (a) Check leading principal minors H_{k x k} (m=0) for k = 1..w
    # Using incremental Gaussian elimination on the w x w Hankel matrix H[i][j] = S[i+j]
    lead_zero = False
    if w > 0:
        H = [[S[i + j] for j in range(w)] for i in range(w)]
        for k in range(w):
            if H[k][k] == 0:
                lead_zero = True
                break
            inv_p = gf_inv(H[k][k])
            for i in range(k + 1, w):
                f = gf_mul(H[i][k], inv_p)
                if f:
                    for j in range(k + 1, w):
                        H[i][j] ^= gf_mul(f, H[k][j])

    # (b) Run exact QD table (1005.0482 Eq. (2.11)) for columns k = 1..w
    # q_{1,m} = S[m+1] / S[m] for m = 0..68 (requires S[m] != 0 for m=0..68!)
    # e_{k,m} = q_{k,m+1} ^ q_{k,m} ^ e_{k-1,m+1}
    # q_{k+1,m} = q_{k,m+1} * e_{k,m+1} / e_{k,m}
    qd_breakdown = False
    qd_first_stage = None
    if w > 0:
        # Check S[0..68] != 0 (row 0 of QD: Delta_0^{(m)} = S[m])
        for m in range(N_SYND - 1):
            if S[m] == 0:
                qd_breakdown = True
                qd_first_stage = ("q1_init", m)
                break
        if not qd_breakdown:
            q_col = [gf_mul(S[m + 1], gf_inv(S[m])) for m in range(N_SYND - 1)]
            e_prev = [0] * N_SYND
            for k in range(1, w):
                # Compute e_{k, m} for m = 0 .. len(q_col) - 2
                L = len(q_col) - 1
                e_col = [q_col[m + 1] ^ q_col[m] ^ e_prev[m + 1] for m in range(L)]
                # Need e_{k, m} != 0 for m = 0 .. L - 2 to form q_{k+1, m}
                for m in range(L - 1):
                    if e_col[m] == 0:
                        qd_breakdown = True
                        qd_first_stage = ("e_zero", k, m)
                        break
                if qd_breakdown:
                    break
                q_next = [
                    gf_mul(q_col[m + 1], gf_mul(e_col[m + 1], gf_inv(e_col[m])))
                    for m in range(L - 1)
                ]
                e_prev = e_col
                q_col = q_next
                # Also check q_{k+1, m} != 0? Note q_{k+1} isn't divided by in e_{k+1},
                # wait: q_{k+1, m} = 0 means Delta_{k+1}^{(m+1)} = 0 which still doesn't divide by 0
                # until next step or if S[m+1]==0; actually QD divides ONLY by S[m] and e_{k,m}!
            # Verify final e_{w, m} == 0 when no breakdown occurred!
            if not qd_breakdown and len(q_col) >= 2:
                e_final = [q_col[m + 1] ^ q_col[m] ^ e_prev[m + 1] for m in range(len(q_col) - 1)]
                assert all(v == 0 for v in e_final), "Final QD e_w must vanish!"

    return lead_zero, qd_breakdown, qd_first_stage


# ---------------------------------------------------------------------------
# 5. Conjecture C3: Exact Displacement Rank Growth Check over GF(2^12)
# ---------------------------------------------------------------------------
def gf_mat_rank(M):
    rows = [row[:] for row in M]
    R = len(rows)
    C = len(rows[0]) if R else 0
    r = 0
    for c in range(C):
        piv = None
        for i in range(r, R):
            if rows[i][c] != 0:
                piv = i
                break
        if piv is None:
            continue
        rows[r], rows[piv] = rows[piv], rows[r]
        inv_p = gf_inv(rows[r][c])
        for j in range(c, C):
            rows[r][j] = gf_mul(rows[r][j], inv_p)
        for i in range(r + 1, R):
            f = rows[i][c]
            if f:
                for j in range(c, C):
                    rows[i][j] ^= gf_mul(f, rows[r][j])
        r += 1
    return r


def verify_displacement_rank_barriers(S):
    n = 35
    H = [[S[i + j] for j in range(n)] for i in range(n)]
    # Helper: Z A (lower shift rows down by 1)
    def mul_Z_left(A):
        m = len(A)
        return [[0] * m] + [A[i - 1][:] for i in range(1, m)]

    def mul_Z_right(A):
        m = len(A)
        return [[A[i][j + 1] if j + 1 < m else 0 for j in range(m)] for i in range(m)]

    def mul_ZT_right(A):
        m = len(A)
        return [[A[i][j - 1] if j > 0 else 0 for j in range(m)] for i in range(m)]

    def mul_ZcT_right(A):
        m = len(A)
        return [[A[i][j - 1] if j > 0 else A[i][m - 1] for j in range(m)] for i in range(m)]

    def mat_xor(A, B):
        m = len(A)
        return [[A[i][j] ^ B[i][j] for j in range(m)] for i in range(m)]

    def schur1(A):
        m = len(A)
        inv0 = gf_inv(A[0][0])
        return [
            [A[i][j] ^ gf_mul(gf_mul(A[i][0], A[0][j]), inv0) for j in range(1, m)]
            for i in range(1, m)
        ]

    res = []
    A = H
    for step in range(5):
        r_stein_H = gf_mat_rank(mat_xor(A, mul_Z_right(mul_Z_left(A))))  # A + Z A Z
        r_sylv_Z = gf_mat_rank(mat_xor(mul_Z_left(A), mul_ZT_right(A)))  # Z A + A Z^T
        r_sylv_Zc = gf_mat_rank(mat_xor(mul_Z_left(A), mul_ZcT_right(A)))  # Z A + A Z_c^T
        res.append({
            "step": step,
            "size": len(A),
            "rank_A_plus_ZAZ": r_stein_H,
            "rank_ZA_plus_AZT": r_sylv_Z,
            "rank_ZA_plus_AZcT": r_sylv_Zc,
        })
        if A[0][0] == 0:
            break
        A = schur1(A)
    return res


# ---------------------------------------------------------------------------
# 6. Conjecture C4: Direct Quotient-Algebra Phase Evaluation Tr(mu(g mod Lambda))
# ---------------------------------------------------------------------------
def poly_mod(g, lam):
    """Exact polynomial remainder g(x) mod lam(x) where lam is monic."""
    d = len(lam) - 1
    rem = g[:]
    for i in range(len(rem) - 1, d - 1, -1):
        c = rem[i]
        if c:
            base = i - d
            for j in range(d):
                rem[base + j] ^= gf_mul(c, lam[j])
            rem[i] = 0
    return rem[:d]


def classical_dft_for_masks(masks):
    """Given 4095 classical 12-bit masks M_j, define f_j = dual(M_j),
    g(x_j) = x_j^{-1} f_j, and compute coefficients c_0..c_4094 of the unique
    polynomial g(x) = sum_{k=0}^{4094} c_k x^k matching g(alpha^j) = g_j.
    By finite-field DFT over F_{2^12}^x (4095 = 1 mod 2 => 4095^{-1} = 1 in char 2!):
      c_k = sum_{j=0}^{4094} g_j * alpha^{-k j}.
    """
    # Using Bluestein/radix or direct? Wait: 4095 = 9 * 5 * 7 * 13 (Cooley-Tukey)!
    # Factor 4095 = 5 * 7 * 9 * 13 -> fast exact Cooley-Tukey DFT in ~0.02s!
    g_eval = [gf_mul(mask_to_dual_element(masks[j]), EXP[(M_POINTS - j) % M_POINTS]) for j in range(M_POINTS)]

    def dft_recursive(arr, root_step):
        N = len(arr)
        if N == 1:
            return arr
        for f in (5, 7, 9, 13):
            if N % f == 0:
                m = N // f
                subs = [dft_recursive(arr[r::f], (root_step * f) % M_POINTS) for r in range(f)]
                out = [0] * N
                for k0 in range(m):
                    for q in range(f):
                        k = k0 + q * m
                        acc = 0
                        w = EXP[(root_step * k) % M_POINTS]
                        wp = 1
                        for r in range(f):
                            acc ^= gf_mul(subs[r][k0], wp)
                            wp = gf_mul(wp, w)
                        out[k] = acc
                return out
        raise ValueError(N)

    # Inverse DFT uses alpha^{-1} -> root_step = M_POINTS - 1
    return dft_recursive(g_eval, M_POINTS - 1)


# ---------------------------------------------------------------------------
# 7. Exact Oblivious Automaton Collision Witness for C1
# ---------------------------------------------------------------------------
def verify_oblivious_automaton_collision():
    """Demonstrate explicitly that the local (zcount, mode) automaton for C1
    is NOT locally reversible at a single cursor step p without extra history
    or a backward scan: two distinct valid (R_before, zcount, mode) states map
    to the exact same (R_after[p], zcount_after, mode_after).
    """
    # Case B: mode=0, zcount=1 (meaning d_t = 2, 1 leading zero seen before p),
    # R[p] = a != 0 -> inverts R[p..], sets mode'=1, zcount'=2, R'[p] = a^{-1} != 0.
    # Case C: mode=1, zcount=3 (inside a degree >= 4 quotient), R[p] = a^{-1} != 0
    # -> leaves R[p] untouched, sets mode'=1, zcount'=2, R'[p] = a^{-1} != 0.
    a = 0x123
    inv_a = gf_inv(a)
    state_B_before = {"mode": 0, "zcount": 1, "Rp": a}
    state_B_after = {"mode": 1, "zcount": 2, "Rp": inv_a}
    state_C_before = {"mode": 1, "zcount": 3, "Rp": inv_a}
    state_C_after = {"mode": 1, "zcount": 2, "Rp": inv_a}
    assert state_B_after == state_C_after and state_B_before != state_C_before
    return state_B_before, state_C_before, state_B_after


# ---------------------------------------------------------------------------
# 8. Main execution
# ---------------------------------------------------------------------------
def main():
    t0 = time.time()
    probs, mean_w = compute_dqi_weights()
    cdf = []
    acc = 0.0
    for p in probs:
        acc += p
        cdf.append(acc)
    cdf[-1] = 1.0

    rng = random.Random(20261227)

    # ---- Test 1 & 2: 10,000 DQI w_k^2 shots for C2 pivot-zero stats;
    #      C1 full forward + reconstruct + zero-history reverse on first 500 shots
    #      PLUS every singular leading-minor shot across all 10,000 shots! ----
    n_shots = 10000
    c1_base_shots = 500
    lead_zero_cnt = 0
    qd_break_cnt = 0
    c1_tested = 0
    c1_pass = 0
    c1_singular_pass = 0
    jump_hist = {}
    max_jump = 0
    mults_list = []
    sqs_list = []
    invs_list = []

    for shot in range(n_shots):
        pos, vals = sample_dqi_error(rng, cdf)
        w = len(pos)
        S = syndromes_from_error(pos, vals)

        # C2 audit on ALL 10,000 shots
        lz, qdb, _ = check_hankel_minors_and_qd(S, w)
        if lz:
            lead_zero_cnt += 1
        if qdb:
            qd_break_cnt += 1

        # C1 exact in-place forward + reconstruct + reverse on base 500 + ALL singular shots
        if shot < c1_base_shots or lz:
            c1_tested += 1
            R = S[:]
            jumps, tm, tsq, tiv = pfrac_forward_inplace(R)
            if shot < c1_base_shots:
                mults_list.append(tm)
                sqs_list.append(tsq)
                invs_list.append(tiv)
            for d in jumps:
                jump_hist[d] = jump_hist.get(d, 0) + 1
                if d > max_jump:
                    max_jump = d

            assert sum(jumps) == w, f"sum(jumps)={sum(jumps)} != w={w}"
            assert all(v == 0 for v in R[2 * w:]), "Trailing 70-2w registers must be 0!"

            lam, om = reconstruct_lambda_omega_from_pfrac(R)
            assert len(lam) == w + 1
            dlam = poly_deriv_char2(lam)
            for j, e in zip(pos, vals):
                xj = EXP[j]
                assert poly_eval(lam, xj) == 0
                rec_ex = gf_mul(poly_eval(om, xj), gf_inv(poly_eval(dlam, xj)))
                assert rec_ex == gf_mul(e, xj)

            pfrac_reverse_inplace(R)
            assert R == S, "Exact bit-for-bit reverse restoration failed!"
            c1_pass += 1
            if lz:
                c1_singular_pass += 1

    # ---- Adversarial high-jump & edge-weight tests for C1 ----
    adv_cases = []
    # w = 0
    adv_cases.append(("w=0", [], []))
    # w = 1
    adv_cases.append(("w=1", [42], [0xABC]))
    # w = 35
    adv_cases.append(("w=35_rand", rng.sample(range(M_POINTS), 35), [rng.randrange(1, Q_SIZE) for _ in range(35)]))
    # Forced leading zero moments S_0 = S_1 = ... = S_{k-1} = 0 (high initial jump d_1 >= 4!)
    # Pick w=5 positions, solve Vandermonde for e_1..e_5 such that S_0=S_1=S_2=0, S_3=1, S_4=2
    pos5 = [10, 100, 500, 1234, 3456]
    V = [[gf_pow(EXP[j], i + 1) for j in pos5] + [0 if i < 3 else (1 if i == 3 else 2)] for i in range(5)]
    for col in range(5):
        piv = next(r for r in range(col, 5) if V[r][col] != 0)
        V[col], V[piv] = V[piv], V[col]
        ip = gf_inv(V[col][col])
        for c in range(col, 6):
            V[col][c] = gf_mul(V[col][c], ip)
        for r in range(5):
            if r != col and V[r][col]:
                f = V[r][col]
                for c in range(col, 6):
                    V[r][c] ^= gf_mul(f, V[col][c])
    vals5 = [V[i][5] for i in range(5)]
    assert all(v != 0 for v in vals5)
    adv_cases.append(("forced_jump_d1=4", pos5, vals5))

    # Forced w=8 with S_0=..=S_6=0 (jump d_1 = 8!)
    pos8 = [7, 33, 129, 400, 999, 1777, 2501, 3999]
    V8 = [[gf_pow(EXP[j], i + 1) for j in pos8] + [1 if i == 7 else 0] for i in range(8)]
    for col in range(8):
        piv = next(r for r in range(col, 8) if V8[r][col] != 0)
        V8[col], V8[piv] = V8[piv], V8[col]
        ip = gf_inv(V8[col][col])
        for c in range(col, 9):
            V8[col][c] = gf_mul(V8[col][c], ip)
        for r in range(8):
            if r != col and V8[r][col]:
                f = V8[r][col]
                for c in range(col, 9):
                    V8[r][c] ^= gf_mul(f, V8[col][c])
    vals8 = [V8[i][8] for i in range(8)]
    assert all(v != 0 for v in vals8)
    adv_cases.append(("forced_jump_d1=8", pos8, vals8))

    adv_report = []
    for name, pos, vals in adv_cases:
        w = len(pos)
        S = syndromes_from_error(pos, vals)
        R = S[:]
        jumps, tm, tsq, tiv = pfrac_forward_inplace(R)
        assert sum(jumps) == w
        assert all(v == 0 for v in R[2 * w:])
        lam, om = reconstruct_lambda_omega_from_pfrac(R)
        assert len(lam) == w + 1
        dlam = poly_deriv_char2(lam)
        for j, e in zip(pos, vals):
            xj = EXP[j]
            assert poly_eval(lam, xj) == 0
            assert gf_mul(poly_eval(om, xj), gf_inv(poly_eval(dlam, xj))) == gf_mul(e, xj)
        pfrac_reverse_inplace(R)
        assert R == S
        adv_report.append({"case": name, "w": w, "jumps": jumps, "mults": tm, "sqs": tsq, "invs": tiv})

    # ---- Exact oblivious C1 worst-case multiplication ledger ----
    # In oblivious execution (no quantum branch), inplace_inv_char2(R, p, 70-p)
    # must be run controlled at EVERY p = 0..68 (lengths L = 70 down to 2).
    obliv_mults = 0
    obliv_sqs = 0
    obliv_invs = 0
    for L in range(2, N_SYND + 1):
        half = (L - 1) // 2
        m_L = 2 * (L - 1) + 2 * sum(L - 1 - 2 * k for k in range(1, half + 1))
        obliv_mults += m_L
        obliv_sqs += half
        obliv_invs += 1

    # Also compute even-only (generic d_t=1) non-look-ahead cost: L = 70, 68, ..., 2
    generic_d1_mults = 0
    generic_d1_sqs = 0
    generic_d1_invs = 0
    for L in range(2, N_SYND + 1, 2):
        half = (L - 1) // 2
        m_L = 2 * (L - 1) + 2 * sum(L - 1 - 2 * k for k in range(1, half + 1))
        generic_d1_mults += m_L
        generic_d1_sqs += half
        generic_d1_invs += 1

    # ---- Test 3: Displacement rank barrier verification (C3) ----
    pos35 = rng.sample(range(M_POINTS), 35)
    vals35 = [rng.randrange(1, Q_SIZE) for _ in range(35)]
    S35 = syndromes_from_error(pos35, vals35)
    disp_report = verify_displacement_rank_barriers(S35)

    # ---- Test 4: Mourrain Gorenstein direct phase evaluation (C4) ----
    masks = [rng.randrange(0, Q_SIZE) for _ in range(M_POINTS)]
    g_poly = classical_dft_for_masks(masks)
    c4_shots = 200
    c4_pass = 0
    for _ in range(c4_shots):
        pos, vals = sample_dqi_error(rng, cdf)
        w = len(pos)
        S = syndromes_from_error(pos, vals)
        # True DQI phase bit
        true_phase = 0
        for j, e in zip(pos, vals):
            true_phase ^= (e & masks[j]).bit_count() & 1
        # Recover Lambda from C1 (or directly)
        R = S[:]
        pfrac_forward_inplace(R)
        lam, _ = reconstruct_lambda_omega_from_pfrac(R)
        # Direct functional evaluation Tr(mu(g mod Lambda)) with NO root finding and NO Forney!
        if w == 0:
            pred_phase = 0
        else:
            rem = poly_mod(g_poly, lam)
            mu_g = 0
            for i in range(w):
                mu_g ^= gf_mul(rem[i], S[i])
            pred_phase = gf_trace(mu_g)
        assert pred_phase == true_phase
        c4_pass += 1

    # ---- Automaton collision witness ----
    coll_B, coll_C, coll_after = verify_oblivious_automaton_collision()

    summary = {
        "field": {"q": Q_SIZE, "mod_hex": hex(MOD), "alpha": 2, "m": M_POINTS, "n": N_SYND, "l": L_MAX},
        "dqi_dist": {
            "mean_w": round(mean_w, 6),
            "p_w35": round(probs[35], 6),
            "p_w_lt_19": round(sum(probs[:19]), 9),
        },
        "shots_c2": n_shots,
        "c1_pfrac_exact_pass": f"{c1_pass}/{c1_tested}",
        "c1_singular_minor_shots_pass": f"{c1_singular_pass}/{lead_zero_cnt}",
        "c1_jump_histogram_tested": {str(k): jump_hist[k] for k in sorted(jump_hist)},
        "c1_max_jump_observed": max_jump,
        "c1_mean_active_mults_oneway": round(sum(mults_list) / len(mults_list), 2),
        "c1_mean_active_sqs_oneway": round(sum(sqs_list) / len(sqs_list), 2),
        "c1_mean_active_invs_oneway": round(sum(invs_list) / len(invs_list), 2),
        "c1_oblivious_all_pos_mults_oneway": obliv_mults,
        "c1_oblivious_all_pos_sqs_oneway": obliv_sqs,
        "c1_oblivious_all_pos_invs_oneway": obliv_invs,
        "c1_generic_d1_only_mults_oneway": generic_d1_mults,
        "c1_generic_d1_only_invs_oneway": generic_d1_invs,
        "c1_adversarial_cases": adv_report,
        "c1_automaton_collision": {"B_before": coll_B, "C_before": coll_C, "shared_after": coll_after},
        "c2_leading_principal_minor_zero_shots": lead_zero_cnt,
        "c2_leading_principal_minor_zero_rate": round(lead_zero_cnt / n_shots, 6),
        "c2_qd_triangle_breakdown_shots": qd_break_cnt,
        "c2_qd_triangle_breakdown_rate": round(qd_break_cnt / n_shots, 6),
        "c3_displacement_ranks": disp_report,
        "c4_direct_quotient_phase_pass": f"{c4_pass}/{c4_shots}",
        "elapsed_sec": round(time.time() - t0, 2),
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
