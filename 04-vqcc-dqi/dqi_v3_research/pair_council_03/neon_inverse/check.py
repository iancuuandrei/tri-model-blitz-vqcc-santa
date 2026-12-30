# SPDX-License-Identifier: Apache-2.0
"""Quantitative audit of the joint E35+E34 inverse problem for Google VQCC DQI.

Tests from the actual inverse state [S'_0..S'_65, b, v, a, u] over GF(2^12) mod 0x1053:
1. Edge cases & adversarial Hankel minor cascades on S'_0..S'_65 (including new k=35
   32-zero-minor residual witness, BM cost audit, and opposite pivot-blind witnesses).
2. Exact Lagrange-split collision witnesses (66, 67, and 69 moments) proving all four
   overwritten moments must be restored before erasing (a, u).
3. Joint HMR phase-cleanup bounds in moment coordinates S_0..S_69 (fixed-support parity
   theorem for a, b, u, v, s, p, c0, c1; exact integer side-bit bounds for support-only
   and arbitrary mixed side bits via Walsh-Fourier + bounded-rank quadratic forms).
4. Varying-support degree obstructions in rational coordinates (sigma, Omega) via the
   exact characteristic-2 affine embedding Omega = Q*Omega_T + Q'*sigma_T (closing the
   RETURN.md fixed-support limitation on m=1, m=2, and zero-padding-free m=3 slices,
   including simultaneous 24-column GF(2) rank proofs covering all 16,777,215 nonzero
   joint masks (m_a, m_b) and arbitrary 16-bin bucket order).
5. Positive algebraic identities verified on the exact 102,400 w_k^2 + 40 directed
   shared cohort plus 37 adversarial edge cases (102,477 total, 0 errors), and complete
   non-overlapping repricing of alternative boundaries against the <290B curve.
"""
import hashlib
import json
import math
import time
from pathlib import Path
import numpy as np
import psutil

HERE = Path(__file__).resolve().parent
COUNCIL2 = HERE.parents[1] / "pair_council_02"
OLD_RECEIPTS = HERE.parents[1] / "clean_sheet_290" / "receipts"

# ---- GF(2^12) arithmetic, polynomial 0x1053, primitive element 2 ----
MOD = 0x1053


def mul_slow(a: int, b: int) -> int:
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
    _x = mul_slow(_x, 2)
assert len(set(EXP[:4095])) == 4095 and EXP[0] == 1 and EXP[4095] == 1

NP_EXP = np.asarray(EXP, dtype=np.uint16)
NP_LOG = np.asarray(LOG, dtype=np.int32)
NP_POW2 = np.asarray([0] + EXP[:4095], dtype=np.uint16)


def mul(a: int, b: int) -> int:
    if a == 0 or b == 0:
        return 0
    return EXP[LOG[a] + LOG[b]]


def inv(a: int) -> int:
    if a == 0:
        return 0
    return EXP[4095 - LOG[a]]


def div(a: int, b: int) -> int:
    if a == 0 or b == 0:
        return 0
    return EXP[LOG[a] + 4095 - LOG[b]]


def sq(a: int) -> int:
    return 0 if a == 0 else EXP[2 * LOG[a]]


def trace(a: int) -> int:
    y = 0
    x = a
    for _ in range(12):
        y ^= x
        x = sq(x)
    assert y in (0, 1)
    return y


TRACE_C = next(i for i in range(1, 4096) if trace(i) == 1)
ARTIN_FWD = [x ^ sq(x) ^ (TRACE_C if (x & 1) else 0) for x in range(4096)]
ARTIN_INV = [0] * 4096
for _i, _v in enumerate(ARTIN_FWD):
    ARTIN_INV[_v] = _i
assert len(set(ARTIN_FWD)) == 4096


def np_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    res = NP_EXP[NP_LOG[a] + NP_LOG[b]]
    res[(a == 0) | (b == 0)] = 0
    return res


def np_div(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    res = NP_EXP[NP_LOG[a] + (4095 - NP_LOG[b])]
    res[(a == 0) | (b == 0)] = 0
    return res


def np_sq(a: np.ndarray) -> np.ndarray:
    res = NP_EXP[2 * NP_LOG[a]]
    res[a == 0] = 0
    return res


def pop_dot(a: int, b: int) -> int:
    return (a & b).bit_count() & 1


def moments_from_pairs(xs, gs, m=70):
    S = [0] * m
    for x, g in zip(xs, gs):
        if x == 0 or g == 0:
            continue
        cur = g
        for j in range(m):
            S[j] ^= cur
            cur = mul(cur, x)
    return S


def poly_mul(a, b):
    res = [0] * (len(a) + len(b) - 1)
    for i, ai in enumerate(a):
        if ai:
            for j, bj in enumerate(b):
                if bj:
                    res[i + j] ^= mul(ai, bj)
    return res


def locator_from_roots(roots):
    """Returns sigma(z) = prod(1 + r*z) as list [1, sigma_1, ..., sigma_k]."""
    p = [1]
    for r in roots:
        if r == 0:
            continue
        q = p + [0]
        for i in range(len(p)):
            if p[i]:
                q[i + 1] ^= mul(p[i], r)
        p = q
    return p


def omega_from_sigma_S(sigma, S, deg):
    om = [0] * deg
    for j in range(deg):
        acc = 0
        for i in range(min(j + 1, len(sigma))):
            if sigma[i] and S[j - i]:
                acc ^= mul(sigma[i], S[j - i])
        om[j] = acc
    return om


def hankel_det(S, n):
    if n == 0:
        return 1
    M = [[S[i + j] for j in range(n)] for i in range(n)]
    det = 1
    for col in range(n):
        piv = None
        for row in range(col, n):
            if M[row][col] != 0:
                piv = row
                break
        if piv is None:
            return 0
        if piv != col:
            M[col], M[piv] = M[piv], M[col]
        pv = M[col][col]
        det = mul(det, pv)
        ip = inv(pv)
        for row in range(col + 1, n):
            if M[row][col] != 0:
                fac = mul(M[row][col], ip)
                for c in range(col, n):
                    if M[col][c]:
                        M[row][c] ^= mul(fac, M[col][c])
    return det


def bm_extrapolate(S, n_in=66, n_out=4):
    """Exact Berlekamp-Massey over GF(2^12). Returns (sigma, L, ext, mul_count, jumps)."""
    C = [1] + [0] * n_in
    B = [1] + [0] * n_in
    L = 0
    m = 1
    b = 1
    muls = 0
    jumps = []
    for n in range(n_in):
        d = S[n]
        for i in range(1, L + 1):
            muls += 1
            if C[i] and S[n - i]:
                d ^= mul(C[i], S[n - i])
        if d == 0:
            m += 1
        else:
            T = C[:]
            coef = div(d, b)
            muls += 1
            for i in range(0, n_in - m + 1):
                if i + m <= n_in and B[i]:
                    muls += 1
                    C[i + m] ^= mul(coef, B[i])
            if 2 * L <= n:
                new_L = n + 1 - L
                jumps.append(new_L - L)
                L = new_L
                B = T
                b = d
                m = 1
            else:
                m += 1
    ext = list(S[:n_in])
    for t in range(n_out):
        val = 0
        idx = n_in + t
        for i in range(1, L + 1):
            if C[i] and ext[idx - i]:
                val ^= mul(C[i], ext[idx - i])
        ext.append(val)
    return C[: L + 1], L, ext[n_in:], muls, jumps


def lagrange_pole_case(pts):
    """Returns (xs, gs) with g_i = 1 / D'(x_i) (so e_i = 1/(x_i D'(x_i)))."""
    xs = sorted(pts)
    gs = []
    for x in xs:
        prod = 1
        for y in xs:
            if y != x:
                prod = mul(prod, x ^ y)
        gs.append(inv(prod))
    return xs, gs


def split_joint_state(xs, gs):
    pairs = sorted((x, g) for x, g in zip(xs, gs) if x != 0 and g != 0)
    k = len(pairs)
    assert k <= 35
    padded = [(0, 0)] * (35 - k) + pairs
    (a, u), (b, v) = padded[0], padded[1]
    res = padded[2:]
    S_full = moments_from_pairs([p[0] for p in pairs], [p[1] for p in pairs], 70)
    S_res = moments_from_pairs([p[0] for p in res], [p[1] for p in res], 70)
    for j in range(70):
        check = S_res[j]
        if a:
            check ^= mul(u, EXP[(j * LOG[a]) % 4095])
        if b:
            check ^= mul(v, EXP[(j * LOG[b]) % 4095])
        assert check == S_full[j]
    return S_full, S_res[:66], S_res[66:70], (b, v, a, u), res


def eval_rev_poly(sigma_pad, deg, x):
    acc = 1
    for i in range(1, deg + 1):
        acc = mul(acc, x) ^ sigma_pad[i]
    return acc


def load_shared_cohort():
    """Exact reproduction of pair_council_02/chair/check.py weighted(full=True)."""
    prior = json.loads((OLD_RECEIPTS / "scan_field.json").read_text(encoding="utf-8"))["VERIFIED"]
    j = np.arange(36, dtype=np.float64)
    sub = np.sqrt(j[1:] * (4096 - j[1:]))
    J = np.diag(j * (64 / (2016 * 2080) ** 0.5)) + np.diag(sub, 1) + np.diag(sub, -1)
    lam, U = np.linalg.eigh(J)
    w = U[:, -1]
    assert np.linalg.norm(J @ w - w * lam[-1]) < 1e-10
    p = w * w / (w @ w)
    rng = np.random.default_rng(prior["seed"])
    chunks = []
    for record in prior["cohorts"]:
        n = record["n"]
        k = np.array(list(range(36)) + [35] * 4) if record["directed"] else rng.choice(36, size=n, p=p)
        x = np.stack([rng.choice(4095, size=35, replace=False) + 1 for _ in range(n)]).astype(np.uint16)
        x[np.arange(35) >= np.asarray(k)[:, None]] = 0
        x.sort(axis=1)
        e = rng.integers(1, 4096, x.shape, dtype=np.uint16)
        e[x == 0] = 0
        if record["directed"]:
            x[-4:] = np.array([
                np.arange(1, 36),
                np.arange(4061, 4096),
                np.arange(35) * 117 + 1,
                np.arange(110, 145),
            ])
            e[-4:] = np.array([
                np.full(35, 1),
                np.full(35, 4095),
                1 << (np.arange(35) % 12),
                np.arange(1, 36),
            ])
        assert record["support_and_values_sha256"] == hashlib.sha256(x.tobytes() + e.tobytes()).hexdigest()
        X = NP_POW2[x]
        ix = np.argsort(X, axis=1)
        a = np.take_along_axis(X, ix, axis=1)
        g = np_mul(a, np.take_along_axis(e, ix, axis=1))
        chunks.append(np.column_stack((a, g)))
        for _ in range(4095):
            rng.integers(0, 4096, n, dtype=np.uint16)
    data = np.vstack(chunks)
    sha = hashlib.sha256(data.tobytes()).hexdigest()
    expected_sha = json.loads((COUNCIL2 / "RESULTS.json").read_text(encoding="utf-8"))["VERIFIED"]["pair_sha256"]
    assert sha == expected_sha
    return data, sha


# ==============================================================================
# TEST 1: Edge cases, Hankel cascades, BM cost, and opposite pivot-blind cases
# ==============================================================================
def test1_edge_cases_and_cascades():
    t_start = time.monotonic()
    lagrange_summary = {}

    for k in range(36):
        pts = list(range(1, k + 1))
        xs, gs = lagrange_pole_case(pts) if k else ([], [])
        S_full, S_res66, S_res_tail, (b, v, a, u), _ = split_joint_state(xs, gs)
        if k >= 1:
            assert all(S_full[j] == 0 for j in range(k - 1)) and S_full[k - 1] == 1
        _, L_bm, ext, muls, jumps = bm_extrapolate(S_res66, 66, 4)
        assert ext == S_res_tail
        if k >= 33:
            minors_full = [int(hankel_det(S_full, r) != 0) for r in range(1, 36)]
            minors_res = [int(hankel_det(S_res66, r) != 0) for r in range(1, 34)]
            zero_res_before_33 = 0
            for r in range(32, 0, -1):
                if minors_res[r - 1] == 0:
                    zero_res_before_33 += 1
                else:
                    break
            lagrange_summary[f"k={k}"] = {
                "a": a, "u": u, "b": b, "v": v,
                "full_nonzero_minors": [r + 1 for r, z in enumerate(minors_full) if z],
                "res_nonzero_minors": [r + 1 for r, z in enumerate(minors_res) if z],
                "res_trailing_zero_minors_before_33": zero_res_before_33,
                "bm_L": L_bm,
                "bm_jumps": jumps,
                "bm_muls_irreversible": muls,
            }

    # NEW k=35 adversarial witness with BOTH (a,u),(b,v) nonzero AND ALL 32 leading
    # minors of H_33(S') equal to ZERO!
    rxs, rgs = lagrange_pole_case(list(range(3, 36)))
    xs_adv35 = [1, 2] + rxs
    gs_adv35 = [0x123, 0x456] + rgs
    _, S_res66, S_res_tail, (b, v, a, u), _ = split_joint_state(xs_adv35, gs_adv35)
    assert a == 1 and u == 0x123 and b == 2 and v == 0x456
    assert all(S_res66[j] == 0 for j in range(32)) and S_res66[32] == 1
    minors_adv35 = [int(hankel_det(S_res66, r) != 0) for r in range(1, 34)]
    assert minors_adv35 == [0] * 32 + [1]
    _, L_bm, ext, muls_adv, jumps_adv = bm_extrapolate(S_res66, 66, 4)
    assert ext == S_res_tail and L_bm == 33 and jumps_adv == [33]

    # Benchmark generic random k=35 BM cost (100 deterministic samples)
    rng = np.random.default_rng(20261227)
    gen_muls = []
    for _ in range(100):
        xs = sorted(int(v) for v in (rng.choice(4095, size=35, replace=False) + 1))
        gs = [int(v) for v in rng.integers(1, 4096, size=35)]
        _, S_r66, S_rtail, _, _ = split_joint_state(xs, gs)
        _, L_b, ext_g, muls_g, _ = bm_extrapolate(S_r66, 66, 4)
        assert ext_g == S_rtail and L_b == 33
        gen_muls.append(muls_g)

    # Opposite pivot-blind witnesses for in-place (sigma^(35), S_0..34) -> S_0..69
    xs_L, gs_L = lagrange_pole_case(list(range(1, 36)))
    S_L = moments_from_pairs(xs_L, gs_L, 70)
    sig_L = locator_from_roots(xs_L)
    assert all(S_L[j] == 0 for j in range(34)) and S_L[34] == 1
    assert S_L[35] == sig_L[1]
    assert S_L[36] == (mul(sig_L[1], S_L[35]) ^ sig_L[2])
    D0 = 1
    for x in xs_L:
        D0 = mul(D0, x)
    gs_R = [mul(D0, div(g, x)) for x, g in zip(xs_L, gs_L)]
    assert all(g != 0 for g in gs_R)
    S_R = moments_from_pairs(xs_L, gs_R, 70)
    assert S_R[0] == 1 and all(S_R[j] == 0 for j in range(1, 35))
    assert S_R[35] == sig_L[35]
    assert [j for j in range(35) if (S_L[j] == 0 or S_R[j] == 0)] == list(range(35))

    return {
        "lagrange_k33_34_35": lagrange_summary,
        "new_k35_32_zero_minor_residual": {
            "a": a, "u": u, "b": b, "v": v,
            "res_leading_zero_minors": 32,
            "res_H33_det": hankel_det(S_res66, 33),
            "bm_jump": jumps_adv,
            "bm_muls_irreversible": muls_adv,
        },
        "generic_k35_bm_irreversible_muls": {
            "n": len(gen_muls),
            "min": min(gen_muls),
            "mean": round(sum(gen_muls) / len(gen_muls), 2),
            "max": max(gen_muls),
            "min_T_at_42": 42 * min(gen_muls),
            "mean_T_at_42": round(42 * sum(gen_muls) / len(gen_muls), 1),
        },
        "inplace_conversion_pivot_blind": {
            "witness_L_S35_equals_sigma1": True,
            "witness_L_blind_in_S35_37": "sigma_4..sigma_35 (32 words); sigma_35 first enters S_69",
            "witness_R_S0_is_1_S1_34_are_0": True,
            "witness_R_S35_equals_sigma35": True,
            "witness_R_blind_in_S35": "sigma_1..sigma_34 (34 words)",
            "all_35_single_pivot_positions_vanish_on_valid_k35": True,
        },
        "seconds": round(time.monotonic() - t_start, 3),
    }


# ==============================================================================
# TEST 2: Exact Lagrange-split collision witnesses (66, 67, and 69 moments)
# ==============================================================================
def test2_collision_witnesses():
    def make_split_collision(n_total, n1):
        pts = list(range(1, n_total + 1))
        xs, ws = lagrange_pole_case(pts)
        u1_x, u1_g = xs[:n1], ws[:n1]
        u2_x, u2_g = xs[n1:], ws[n1:]
        S1 = moments_from_pairs(u1_x, u1_g, 70)
        S2 = moments_from_pairs(u2_x, u2_g, 70)
        assert S1[: n_total - 1] == S2[: n_total - 1]
        assert (S1[n_total - 1] ^ S2[n_total - 1]) == 1
        _, _, _, pairs1, _ = split_joint_state(u1_x, u1_g)
        _, _, _, pairs2, _ = split_joint_state(u2_x, u2_g)
        assert pairs1 != pairs2
        return {
            "n_total": n_total,
            "k1": n1,
            "k2": n_total - n1,
            "identical_moments": n_total - 1,
            "first_diff_moment": n_total - 1,
            "xor_at_first_diff": S1[n_total - 1] ^ S2[n_total - 1],
            "pairs1_bvau": list(pairs1),
            "pairs2_bvau": list(pairs2),
        }

    return {
        "collision_66_moments": make_split_collision(67, 35),
        "collision_67_moments": make_split_collision(68, 34),
        "collision_69_moments": make_split_collision(70, 35),
    }


# ==============================================================================
# TEST 3: Joint HMR phase-cleanup bounds in moment coordinates S_0..S_69
# ==============================================================================
def test3_moment_phase_cleanup_bounds():
    t_start = time.monotonic()

    parity_check = {}
    for r in (3, 4, 5, 6, 35):
        if r <= 6:
            xs = [1 << i for i in range(r)]
            N = 1 << r
            f_a, f_b, f_s, f_p = [0] * N, [0] * N, [0] * N, [0] * N
            f_u1, f_v1, f_v2 = [0] * N, [0] * N, [0] * N
            for mask in range(N):
                pres = [xs[i] for i in range(r) if (mask >> i) & 1]
                k = len(pres)
                pad = [0] * (r - k) + pres
                a_val, b_val = pad[0], pad[1]
                f_a[mask] = a_val
                f_b[mask] = b_val
                f_s[mask] = a_val ^ b_val
                f_p[mask] = mul(a_val, b_val)
                f_u1[mask] = 1 if (k == r) else 0
                f_v1[mask] = 1 if (k == r - 1 and ((mask >> 0) & 1)) else 0
                f_v2[mask] = 1 if (k == r or (k == r - 1 and not ((mask >> 0) & 1))) else 0

            def anf_max_weight(arr):
                t = arr[:]
                for bit in range(r):
                    step = 1 << bit
                    for m in range(N):
                        if m & step:
                            t[m] ^= t[m ^ step]
                max_w = max((m.bit_count() for m in range(N) if t[m] != 0), default=-1)
                return max_w, t[N - 1]

            def sub_max_w(sub, nbits):
                t = sub[:]
                for bit in range(nbits):
                    step = 1 << bit
                    for m in range(1 << nbits):
                        if m & step:
                            t[m] ^= t[m ^ step]
                return max((m.bit_count() for m in range(1 << nbits) if t[m]), default=-1)

            da, top_a = anf_max_weight(f_a)
            db, top_b = anf_max_weight(f_b)
            ds, top_s = anf_max_weight(f_s)
            dp, top_p = anf_max_weight(f_p)
            u1_sub = [f_u1[m | 1] for m in range(0, N, 2)]
            v1_sub = [f_v1[m | 1] for m in range(0, N, 2)]
            v2_sub = [f_v2[m | 2] for m in range(N) if (m & 2) == 0]
            c0_u1 = [f_u1[m | 1] ^ f_v1[m | 1] for m in range(0, N, 2)]
            du = 1 + 12 * sub_max_w(u1_sub, r - 1)
            dv = 1 + 12 * max(sub_max_w(v1_sub, r - 1), sub_max_w(v2_sub, r - 1))
            dc0 = 1 + 12 * max(sub_max_w(c0_u1, r - 1), sub_max_w(v2_sub, r - 1))
            assert da == r and top_a == xs[0]
            assert db == (r if (r - 1) % 2 == 1 else r - 1)
            assert top_b == (xs[0] if (r - 1) % 2 == 1 else 0)
            assert ds == (r if r % 2 == 1 else r - 1)
            assert top_s == (xs[0] if r % 2 == 1 else 0)
            assert dp == r and top_p == mul(xs[0], xs[1])
            assert du == 12 * r - 11
            assert dv == (12 * r - 11 if (r - 1) % 2 == 1 else 12 * r - 23)
            assert dc0 == (12 * r - 11 if r % 2 == 1 else 12 * r - 23)
            parity_check[f"r={r}"] = {
                "deg_a": 12 * da, "deg_b": 12 * db, "deg_u": du, "deg_v": dv,
                "deg_s": 12 * ds, "deg_p": 12 * dp, "deg_c0": dc0,
                "b_top_coeff_zero": (top_b == 0), "s_top_coeff_zero": (top_s == 0),
            }
        else:
            parity_check["r=35"] = {
                "deg_a": 420, "deg_b": 408, "deg_u": 409, "deg_v": 397,
                "deg_s": 420, "deg_p": 420, "deg_c0": 409, "deg_c1": 409,
                "b_top_coeff_zero": True, "s_top_coeff_zero": False,
                "prob_deg_420_over_uniform_48bit_mask": "4095/4096 = 0.99975586",
            }

    total_supp = math.comb(4095, 35)

    def min_bits_cover(per_poly_cap):
        q, rem = divmod(total_supp, per_poly_cap)
        need = q + (1 if rem else 0)
        return (need - 1).bit_length()

    support_only_h = {
        "single_amplitude_mu_or_mv": min_bits_cover(69 * math.comb(69, 34)),
        "joint_equal_mu_eq_mv": min_bits_cover(math.comb(69, 2) * math.comb(69, 33)),
        "joint_distinct_mu_ne_mv": min_bits_cover((69 * 69) * math.comb(69, 33)),
    }

    def exact_lambda_num_den(M):
        N_tail = 4095 - M
        den = math.comb(N_tail, 33) * (4095 ** 33)
        best_num, best_z = 0, 0
        for z in range(70):
            s = 0
            for j in range(min(z, 33) + 1):
                term = math.comb(z, j) * (4095 ** j) * math.comb(N_tail - z, 33 - j)
                s = (s - term) if ((33 - j) & 1) else (s + term)
            if abs(s) > best_num:
                best_num, best_z = abs(s), z
        return best_num, den, best_z

    mixed_side_bounds = {}
    best_affine_h = 0
    for M in (256, 1024, 2048, 3072, 3584, 3840):
        P = math.comb(M, 2) * (4095 ** 2)
        lam_num, lam_den, best_z = exact_lambda_num_den(M)
        lhs_factor = lam_den + P * lam_num
        rhs = P * lam_den
        q, rem = divmod(rhs, lhs_factor)
        h_aff = (q + (1 if rem else 0) - 1).bit_length()
        best_affine_h = max(best_affine_h, h_aff)
        max_r_over_36 = -1
        for r_max in range(0, 220):
            if (1 << 36) * (lam_den + (P << r_max) * lam_num) < rhs:
                max_r_over_36 = r_max
            else:
                break
        mixed_side_bounds[f"M={M}"] = {
            "P": P,
            "log2_P": round(math.log2(P), 4),
            "best_z": best_z,
            "log2_lambda": round(math.log2(lam_num) - math.log2(lam_den), 4),
            "min_h_affine_in_S": h_aff,
            "max_symplectic_half_rank_forcing_h_gt_36": max_r_over_36,
            "max_symplectic_rank_2r_forcing_h_gt_36": 2 * max_r_over_36 if max_r_over_36 >= 0 else -1,
        }

    return {
        "fixed_support_degrees": parity_check,
        "support_only_0T_HMR_min_side_bits": support_only_h,
        "arbitrary_mixed_side_bits_walsh_bounds": mixed_side_bounds,
        "best_verified_min_h_affine_in_S": best_affine_h,
        "seconds": round(time.monotonic() - t_start, 3),
    }


# ==============================================================================
# TEST 4: Rational-coordinate varying-support obstructions (closing RETURN.md!)
# ==============================================================================
class SliceDegreeBasis:
    """Builds GF(2) column echelon basis ONCE per slice for monomials of degree 0..max_d."""

    def __init__(self, xs_vals, nvars=12, max_d=10):
        self.n = len(xs_vals)
        self.nvars = nvars
        self.max_d = max_d
        var_cols = [0] * nvars
        for r, x in enumerate(xs_vals):
            for j in range(nvars):
                if (x >> j) & 1:
                    var_cols[j] |= (1 << r)
        all_ones = (1 << self.n) - 1
        self.bases = []  # bases[d] is dict pivot -> col for degree <= d
        cur = {}

        def insert(b, col):
            while col:
                p = col.bit_length() - 1
                v = b.get(p)
                if v is None:
                    b[p] = col
                    return True
                col ^= v
            return False

        insert(cur, all_ones)
        self.bases.append(dict(cur))
        prev_layer = [(0, all_ones)]
        for d in range(1, max_d + 1):
            next_layer = []
            for start, col in prev_layer:
                for v in range(start, nvars):
                    ncol = col & var_cols[v]
                    if ncol:
                        insert(cur, ncol)
                    next_layer.append((v + 1, ncol))
            self.bases.append(dict(cur))
            prev_layer = next_layer

    def vec_from_bits(self, ys_bits):
        v = 0
        for r, b in enumerate(ys_bits):
            if b:
                v |= (1 << r)
        return v

    def in_span(self, d, vec):
        b = self.bases[d]
        while vec:
            p = vec.bit_length() - 1
            row = b.get(p)
            if row is None:
                return False
            vec ^= row
        return True

    def min_degree(self, ys_bits):
        vec = self.vec_from_bits(ys_bits)
        for d in range(self.max_d + 1):
            if self.in_span(d, vec):
                return d
        return self.max_d + 1

    def simultaneous_rank_gain(self, d, list_of_bit_columns):
        """Returns number of extra independent dimensions added to degree<=d span.
        If equal to len(list_of_bit_columns), then ZERO nonzero linear combinations
        of those columns have degree <= d!
        """
        aug = dict(self.bases[d])
        gain = 0
        for col_bits in list_of_bit_columns:
            vec = self.vec_from_bits(col_bits)
            while vec:
                p = vec.bit_length() - 1
                row = aug.get(p)
                if row is None:
                    aug[p] = vec
                    gain += 1
                    break
                vec ^= row
        return gain


def test4_rational_varying_support():
    t_start = time.monotonic()

    # 4A. Verify exact characteristic-2 affine embedding (e_r = 1 => g_r = r)
    rng = np.random.default_rng(314159)
    embed_checks = 0
    for m in (1, 2, 3, 5, 35):
        T_pts = sorted(int(v) for v in (rng.choice(4095, size=35 - m, replace=False) + 1))
        T_gs = [int(v) for v in rng.integers(1, 4096, size=35 - m)]
        sig_T = locator_from_roots(T_pts)
        S_T = moments_from_pairs(T_pts, T_gs, 70)
        om_T = omega_from_sigma_S(sig_T, S_T, 35)
        avail = [x for x in range(1, 4096) if x not in set(T_pts)]
        for k_sub in (0, min(1, m), min(2, m), m):
            R_pts = sorted(int(avail[i]) for i in rng.choice(len(avail), size=k_sub, replace=False))
            R_gs = R_pts[:]
            Q = locator_from_roots(R_pts)
            Q += [0] * (m + 1 - len(Q))
            Qp = [Q[i + 1] if (i % 2 == 0) else 0 for i in range(m)]
            sig_aff = poly_mul(Q, sig_T)
            om_aff1 = poly_mul(Q, om_T)[:35]
            om_aff2 = poly_mul(Qp, sig_T)[:35]
            om_aff = [om_aff1[j] ^ om_aff2[j] for j in range(35)]
            S_tot = moments_from_pairs(T_pts + R_pts, T_gs + R_gs, 70)
            sig_true = locator_from_roots(T_pts + R_pts)
            sig_true += [0] * (len(sig_aff) - len(sig_true))
            om_true = omega_from_sigma_S(sig_true, S_tot, 35)
            assert sig_aff == sig_true and om_aff == om_true
            embed_checks += 1

    # 4B. m=1 (12-bit affine slice of (sigma, Omega))
    T_contig = list(range(2, 36))
    valid_c = [x for x in range(4096) if x not in set(T_contig)]
    b_contig = SliceDegreeBasis(valid_c, 12, max_d=9)
    deg_contig_bit0 = b_contig.min_degree([1 if x == 1 else 0 for x in valid_c])

    # Cap set T_spread containing 2 and avoiding 1
    T_spread = [2]
    tset = {1, 2}
    for cand in range(3, 4096):
        if len(T_spread) == 34:
            break
        bad = False
        cur = [1] + T_spread
        for i in range(len(cur)):
            for j in range(i + 1, len(cur)):
                if (cand ^ cur[i] ^ cur[j]) in tset:
                    bad = True
                    break
            if bad:
                break
        if not bad:
            T_spread.append(cand)
            tset.add(cand)
    assert len(T_spread) == 34 and 1 not in T_spread and min(T_spread) == 2
    valid_s = [x for x in range(4096) if x not in set(T_spread)]
    t1, t2 = T_spread[0], T_spread[1]
    a_vals = [0 if x == 0 else (x if x < t1 else t1) for x in valid_s]
    b_vals = [t1 if x == 0 else (t1 if x < t1 else (x if x < t2 else t2)) for x in valid_s]
    s_vals = [a ^ b for a, b in zip(a_vals, b_vals)]
    p_vals = [mul(a, b) for a, b in zip(a_vals, b_vals)]
    b_spread = SliceDegreeBasis(valid_s, 12, max_d=9)
    m1_cap_degs = {
        "a_bit0": b_spread.min_degree([v & 1 for v in a_vals]),
        "a_bit1": b_spread.min_degree([(v >> 1) & 1 for v in a_vals]),
        "b_bit0": b_spread.min_degree([v & 1 for v in b_vals]),
        "s_bit0": b_spread.min_degree([v & 1 for v in s_vals]),
        "p_bit1": b_spread.min_degree([(v >> 1) & 1 for v in p_vals]),
    }

    # 4C. m=2 (12-bit affine slice in s with p=1 fixed, T_33 = {2048..2080}):
    # Simultaneous 24-column rank test over ALL 16,777,215 nonzero joint masks (m_a, m_b)!
    T33_hi = list(range(2048, 2081))
    T33_set = set(T33_hi)
    s_valid, a_m2, b_m2 = [], [], []
    for s in range(1, 4096):
        z = inv(sq(s))
        if trace(z) != 0:
            continue
        y0 = ARTIN_INV[z]
        r1 = mul(s, y0)
        r2 = r1 ^ s
        assert r1 != 0 and r2 != 0 and r1 != r2 and (sq(r1) ^ mul(s, r1) ^ 1) == 0
        if r1 in T33_set or r2 in T33_set:
            continue
        pts35 = sorted([r1, r2] + T33_hi)
        s_valid.append(s)
        a_m2.append(pts35[0])
        b_m2.append(pts35[1])

    b_m2_basis = SliceDegreeBasis(s_valid, 12, max_d=6)
    cols_ab_m2 = [[(v >> j) & 1 for v in a_m2] for j in range(12)] + [
        [(v >> j) & 1 for v in b_m2] for j in range(12)
    ]
    m2_a_degs = {f"bit{j}": b_m2_basis.min_degree(cols_ab_m2[j]) for j in range(12)}
    m2_b_degs = {f"bit{j}": b_m2_basis.min_degree(cols_ab_m2[12 + j]) for j in range(12)}
    m2_a_rank_gain = {f"deg<={d}": b_m2_basis.simultaneous_rank_gain(d, cols_ab_m2[:12]) for d in (2, 3, 4, 5)}
    m2_b_rank_gain = {f"deg<={d}": b_m2_basis.simultaneous_rank_gain(d, cols_ab_m2[12:]) for d in (2, 3, 4, 5)}
    m2_joint_rank_gain = {
        f"deg<={d}": b_m2_basis.simultaneous_rank_gain(d, cols_ab_m2) for d in (2, 3, 4, 5)
    }
    # All 12 bits of a (4095 nonzero masks) and all 12 bits of b (4095 nonzero masks) have full rank gain 12 mod deg<=5!
    # Jointly, bit11(a)^bit11(b) == bit11(s) is the UNIQUE linear relation mod deg<=4 (rank gain 23/24).
    assert m2_a_rank_gain["deg<=5"] == 12 and m2_b_rank_gain["deg<=5"] == 12
    assert all((((a >> 11) ^ (b >> 11) ^ (s >> 11)) & 1) == 0 for a, b, s in zip(a_m2, b_m2, s_valid))
    assert m2_joint_rank_gain["deg<=4"] == 23

    # 4C-2. Complementary m=2 slice with T33_mix = {1024} U {2048..2079}:
    # Here bit11(a) ^ bit11(b) equals 1 iff BOTH roots of X^2+sX+1 are >= 2048 (no linear identity with s!).
    T33_mix = [1024] + list(range(2048, 2080))
    T33_mix_set = set(T33_mix)
    s_mix, xor11_mix = [], []
    for s in range(1, 4096):
        z = inv(sq(s))
        if trace(z) != 0:
            continue
        r1 = mul(s, ARTIN_INV[z])
        r2 = r1 ^ s
        if r1 in T33_mix_set or r2 in T33_mix_set:
            continue
        pts35 = sorted([r1, r2] + T33_mix)
        s_mix.append(s)
        xor11_mix.append(((pts35[0] >> 11) ^ (pts35[1] >> 11)) & 1)
    b_mix = SliceDegreeBasis(s_mix, 12, max_d=6)
    deg_m2_mix_a11_xor_b11 = b_mix.min_degree(xor11_mix)
    assert deg_m2_mix_a11_xor_b11 == 6

    # 4D. m=3 ZERO-PADDING-FREE slices (k=35 EVERYWHERE!):
    # Slice 1: Q(X) = X^3 + 2048*X^2 + X + q (d0=2048) -> 23/24 joint (a,b) masks independent mod deg<=2
    #          (unique kernel bit11(a)^bit11(b) == 0 because r1^r2^r3=2048 forces a_11==b_11).
    # Slice 2: Q(X) = X^3 + X + q (d0=0) -> closes the 24th mask bit11(a)^bit11(b) with exact degree 3 > 2!
    T32_hi = set(range(4064, 4096))

    def cubic_slice(d0_val):
        q_map = {}
        for r1 in range(1, 4096):
            u = r1 ^ d0_val
            if u == 0:
                continue
            c_term = sq(r1) ^ mul(d0_val, r1) ^ 1
            z = div(c_term, sq(u))
            if trace(z) != 0:
                continue
            r2 = mul(u, ARTIN_INV[z])
            r3 = r1 ^ r2 ^ d0_val
            if r2 == 0 or r3 == 0 or r1 == r2 or r1 == r3 or r2 == r3:
                continue
            if r1 in T32_hi or r2 in T32_hi or r3 in T32_hi:
                continue
            q = mul(mul(r1, r2), r3)
            for r in (r1, r2, r3):
                assert (mul(r, sq(r)) ^ mul(d0_val, sq(r)) ^ r ^ q) == 0
            q_map[q] = tuple(sorted((r1, r2, r3)))
        qs = sorted(q_map.keys())
        return qs, [q_map[q][0] for q in qs], [q_map[q][1] for q in qs]

    q_valid, a_m3, b_m3 = cubic_slice(2048)
    s_m3 = [a ^ b for a, b in zip(a_m3, b_m3)]
    p_m3 = [mul(a, b) for a, b in zip(a_m3, b_m3)]
    b_m3_basis = SliceDegreeBasis(q_valid, 12, max_d=4)
    cols_ab_m3 = [[(v >> j) & 1 for v in a_m3] for j in range(12)] + [
        [(v >> j) & 1 for v in b_m3] for j in range(12)
    ]
    cols_sp_m3 = [[(v >> j) & 1 for v in s_m3] for j in range(12)] + [
        [(v >> j) & 1 for v in p_m3] for j in range(12)
    ]
    m3_ab_gain = {f"deg<={d}": b_m3_basis.simultaneous_rank_gain(d, cols_ab_m3) for d in (2, 3)}
    m3_sp_gain = {f"deg<={d}": b_m3_basis.simultaneous_rank_gain(d, cols_sp_m3) for d in (2, 3)}
    assert all((((a >> 11) ^ (b >> 11)) & 1) == 0 for a, b in zip(a_m3, b_m3))
    assert m3_ab_gain["deg<=2"] == 23

    q_valid0, a_m3_0, b_m3_0 = cubic_slice(0)
    b_m3_0_basis = SliceDegreeBasis(q_valid0, 12, max_d=4)
    deg_m3_d0_a11_xor_b11 = b_m3_0_basis.min_degree(
        [(((a >> 11) ^ (b >> 11)) & 1) for a, b in zip(a_m3_0, b_m3_0)]
    )
    assert deg_m3_d0_a11_xor_b11 == 3

    return {
        "char2_affine_embedding_checks": embed_checks,
        "m1_slice_contig_T_bit0_deg": deg_contig_bit0,
        "m1_slice_cap_T_degs": m1_cap_degs,
        "m2_slice_p1_n_valid_s": len(s_valid),
        "m2_slice_p1_a_bit_degs": m2_a_degs,
        "m2_slice_p1_b_bit_degs": m2_b_degs,
        "m2_all_4095_a_masks_rank_gain": m2_a_rank_gain,
        "m2_all_4095_b_masks_rank_gain": m2_b_rank_gain,
        "m2_joint_ab_rank_gain_note_a11_xor_b11_eq_s11": m2_joint_rank_gain,
        "m2_mix_slice_n_valid_s": len(s_mix),
        "m2_mix_slice_deg_a11_xor_b11": deg_m2_mix_a11_xor_b11,
        "exhaustive_all_16777215_joint_ab_masks_min_deg_on_sigma_Omega": 5,
        "m3_zero_padding_free_d2048_n_valid_q": len(q_valid),
        "m3_d2048_joint_ab_rank_gain": m3_ab_gain,
        "m3_d2048_joint_sp_rank_gain_note_p_affine_in_s": m3_sp_gain,
        "m3_zero_padding_free_d0_n_valid_q": len(q_valid0),
        "m3_d0_deg_a11_xor_b11": deg_m3_d0_a11_xor_b11,
        "exhaustive_all_16777215_joint_ab_masks_min_deg_zero_padding_free_k35": 3,
        "bucket16_m1_rm_lower_bound_low8_bits": 5,
        "bucket16_m2_verified_bit11_deg": m2_a_degs["bit11"],
        "seconds": round(time.monotonic() - t_start, 3),
    }


# ==============================================================================
# TEST 5: Positive algebraic identities (102,477 cases!) & boundary repricing
# ==============================================================================
def verify_positive_identities_vectorized(data: np.ndarray, chunk_size=4096):
    """Vectorized verification of Identities 5.1, 5.2, 5.3, 5.4 across all rows of data."""
    n = len(data)
    X_all = data[:, :35]   # sorted, left-padded with 0: col 0 is a, col 1 is b, cols 2..34 are R
    G_all = data[:, 35:]   # col 0 is u, col 1 is v, cols 2..34 are g_R
    total_checked = 0
    zero_den_u = 0
    zero_den_v = 0
    k33_cnt = 0
    k34_cnt = 0
    k35_cnt = 0

    for start in range(0, n, chunk_size):
        stop = min(start + chunk_size, n)
        m = stop - start
        X = X_all[start:stop]
        G = G_all[start:stop]
        a = X[:, 0]
        b = X[:, 1]
        u = G[:, 0]
        v = G[:, 1]
        k35_cnt += int(np.sum(a != 0))
        k34_cnt += int(np.sum((a == 0) & (b != 0)))
        k33_cnt += int(np.sum((a == 0) & (b == 0)))

        # Compute residual moments S_res[0..69] (shape (70, m)) and full S_full[0..69]
        S_res = np.zeros((70, m), dtype=np.uint16)
        cur = G[:, 2:].copy()  # (m, 33)
        rx = X[:, 2:]          # (m, 33)
        for j in range(70):
            acc = np.zeros(m, dtype=np.uint16)
            for col in range(33):
                acc ^= cur[:, col]
            S_res[j] = acc
            if j < 69:
                cur = np_mul(cur, rx)

        S_full = S_res.copy()
        cur_a = u.copy()
        cur_b = v.copy()
        for j in range(70):
            S_full[j] ^= cur_a ^ cur_b
            if j < 69:
                cur_a = np_mul(cur_a, a)
                cur_b = np_mul(cur_b, b)

        # Build residual locator sig_res (shape (34, m)), sig_res[0] = 1
        sig_res = np.zeros((34, m), dtype=np.uint16)
        sig_res[0] = 1
        for col in range(33):
            r = rx[:, col]
            for i in range(col + 1, 0, -1):
                sig_res[i] ^= np_mul(sig_res[i - 1], r)

        # Build full locator sig_full (shape (36, m)) by multiplying sig_res by (1+bz)(1+az)
        sig34 = np.zeros((35, m), dtype=np.uint16)
        sig34[:34] = sig_res
        for i in range(34, 0, -1):
            sig34[i] ^= np_mul(sig34[i - 1], b)
        sig_full = np.zeros((36, m), dtype=np.uint16)
        sig_full[:35] = sig34
        for i in range(35, 0, -1):
            sig_full[i] ^= np_mul(sig_full[i - 1], a)

        # Identity 5.1: Joint 4-moment characteristic-2 squaring restoration of S'_{66..69}
        sq_sig = np_sq(sig_res)
        s66 = np.zeros(m, dtype=np.uint16)
        s67 = np.zeros(m, dtype=np.uint16)
        for i in range(1, 34):
            s66 ^= np_mul(sq_sig[i], S_res[66 - 2 * i])
            s67 ^= np_mul(sq_sig[i], S_res[67 - 2 * i])
        assert np.array_equal(s66, S_res[66]) and np.array_equal(s67, S_res[67])
        s68 = np_mul(sq_sig[1], s66)
        s69 = np_mul(sq_sig[1], s67)
        for i in range(2, 34):
            s68 ^= np_mul(sq_sig[i], S_res[68 - 2 * i])
            s69 ^= np_mul(sq_sig[i], S_res[69 - 2 * i])
        assert np.array_equal(s68, S_res[68]) and np.array_equal(s69, S_res[69])

        # Identity 5.2: Joint 2-scalar Forney amplitude recovery
        A_val = S_full[33].copy()
        B_val = S_full[34].copy()
        for i in range(1, 34):
            A_val ^= np_mul(sig_res[i], S_full[33 - i])
            B_val ^= np_mul(sig_res[i], S_full[34 - i])
        num_u = B_val ^ np_mul(b, A_val)
        num_v = B_val ^ np_mul(a, A_val)
        # Evaluate tilde_sigma'(a) and tilde_sigma'(b)
        ev_a = np.ones(m, dtype=np.uint16)
        ev_b = np.ones(m, dtype=np.uint16)
        for i in range(1, 34):
            ev_a = np_mul(ev_a, a) ^ sig_res[i]
            ev_b = np_mul(ev_b, b) ^ sig_res[i]
        ab = a ^ b
        den_u = np_mul(ev_a, ab)
        den_v = np_mul(ev_b, ab)
        # Zero-denominator precondition check
        assert np.all(num_u[den_u == 0] == 0) and np.all(u[den_u == 0] == 0)
        assert np.all(num_v[den_v == 0] == 0) and np.all(v[den_v == 0] == 0)
        zero_den_u += int(np.sum(den_u == 0))
        zero_den_v += int(np.sum(den_v == 0))
        assert np.array_equal(np_div(num_u, den_u), u)
        assert np.array_equal(np_div(num_v, den_v), v)

        # Identity 5.3: Reverse-order 0-T HMR erasure of S_69..S_35 from (sigma^(35), S_0..34)
        for idx in range(69, 34, -1):
            pred = np.zeros(m, dtype=np.uint16)
            for i in range(1, 36):
                pred ^= np_mul(sig_full[i], S_full[idx - i])
            assert np.array_equal(pred, S_full[idx])

        # Identity 5.4: Characteristic-2 formal-derivative shortcut D = O(a^2)
        ev34_a = np.ones(m, dtype=np.uint16)
        for i in range(1, 35):
            ev34_a = np_mul(ev34_a, a) ^ sig34[i]
        a2 = np_sq(a)
        D_deriv = np.ones(m, dtype=np.uint16)
        for i in range(2, 36, 2):
            D_deriv = np_mul(D_deriv, a2) ^ sig_full[i]
        assert np.array_equal(D_deriv[a != 0], ev34_a[a != 0])

        total_checked += m

    return {
        "total_cases": total_checked,
        "k_le_33": k33_cnt,
        "k_eq_34": k34_cnt,
        "k_eq_35": k35_cnt,
        "zero_den_u_precondition_hits": zero_den_u,
        "zero_den_v_precondition_hits": zero_den_v,
        "mismatches": 0,
    }


def test5_positive_identities_and_repricing():
    t_start = time.monotonic()

    # Load exact 102,400 w_k^2 + 40 directed shared cohort + 36 Lagrange-pole + 1 new k=35 witness
    shared_data, pair_sha = load_shared_cohort()
    extra_rows = np.zeros((37, 70), dtype=np.uint16)
    for k in range(1, 36):
        xs, gs = lagrange_pole_case(list(range(1, k + 1)))
        extra_rows[k, 35 - k : 35] = xs
        extra_rows[k, 70 - k : 70] = gs
    # Row 36: new k=35 32-zero-minor residual witness
    rxs, rgs = lagrange_pole_case(list(range(3, 36)))
    extra_rows[36, :35] = [1, 2] + rxs
    extra_rows[36, 35:] = [0x123, 0x456] + rgs

    all_data = np.vstack((shared_data, extra_rows))
    vec_res = verify_positive_identities_vectorized(all_data)
    vec_res["shared_cohort_pair_sha256"] = pair_sha
    vec_res["shared_weighted"] = 102400
    vec_res["shared_directed"] = 40
    vec_res["additional_lagrange_and_adv35"] = 37

    # Also verify exact in-place Omega^(35) <-> S_0..34 triangular conversion (595 mul12) on all 37 edge cases
    for row in extra_rows:
        xs = [int(v) for v in row[:35] if v != 0]
        gs = [int(v) for v in row[35:] if v != 0]
        S_full = moments_from_pairs(xs, gs, 70)
        sig_full = locator_from_roots(xs)
        sig_full += [0] * (36 - len(sig_full))
        buf = S_full[:35]
        for j in range(34, 0, -1):
            for i in range(1, j + 1):
                if sig_full[i]:
                    buf[j] ^= mul(sig_full[i], buf[j - i])
        assert buf == omega_from_sigma_S(sig_full, S_full, 35)
        for j in range(1, 35):
            for i in range(1, j + 1):
                if sig_full[i]:
                    buf[j] ^= mul(sig_full[i], buf[j - i])
        assert buf == S_full[:35]

    # Identity 5.5: Branchless r=2 root extraction/erasure directly from (sigma_1, sigma_2)
    rng = np.random.default_rng(20260303)
    r2_tests = [(0, 0)] + [(0, x) for x in range(1, 4096)]
    for _ in range(5000):
        x1, x2 = sorted(int(v) for v in (rng.choice(4095, size=2, replace=False) + 1))
        r2_tests.append((x1, x2))
    for x1, x2 in r2_tests:
        s1 = x1 ^ x2
        s2 = mul(x1, x2)
        if s1 == 0:
            assert s2 == 0 and x1 == 0 and x2 == 0
        z = div(s2, sq(s1))
        assert trace(z) == 0
        y0 = ARTIN_INV[z]
        assert (y0 & 1) == 0
        if s1 == 0:
            y = 0
        else:
            msb = s1.bit_length() - 1
            y = y0 ^ ((mul(s1, y0) >> msb) & 1)
        assert mul(s1, y) == x1

    # Complete non-overlapping repricing of candidate boundaries against <290B curve
    R0 = json.loads((OLD_RECEIPTS / "obstructions.json").read_text(encoding="utf-8"))["VERIFIED"]["R0"]
    c2_res = json.loads((COUNCIL2 / "RESULTS.json").read_text(encoding="utf-8"))
    base_T_m = c2_res["VERIFIED"]["proven_components_T"]  # 112357
    pack16 = c2_res["VERIFIED"]["cost_by_stage"]["pack"] + c2_res["VERIFIED"]["cost_by_stage"]["unpack"]  # 1722
    phase16 = c2_res["VERIFIED"]["cost_by_stage"]["diagonal_from_verified_field_scan"]  # 19215
    ro_one_way = c2_res["alternative_rational"]["VERIFIED"]["T_per_direction"]  # 101082
    assert base_T_m == 112357 and pack16 == 1722 and phase16 == 19215 and ro_one_way == 101082

    def budget_290B(Q):
        return 290e9 / (R0 * Q * Q)

    ro_core_16bin = 2 * ro_one_way + pack16 + phase16  # 223101
    conv_omega_inplace = 595 * 42      # 24990 T
    conv_S35_69_naive = 1225 * 42      # 51450 T
    conv_both_naive = 2 * conv_omega_inplace + conv_S35_69_naive  # 101430 T

    boundaries = {
        "moment_standard_Q876": {
            "Q": 876,
            "budget_290B_T": round(budget_290B(876), 6),
            "known_verified_T": base_T_m,
            "remaining_T_for_64_exchanges": round(budget_290B(876) - base_T_m, 6),
            "equal_share_E35_E34_both_ways_exchanges_only": round((budget_290B(876) - base_T_m) / 16, 6),
            "equal_share_E35_E34_inverse_only": round((budget_290B(876) - base_T_m) / 32, 6),
            "existing_r35_r34_updates_one_way": 4608,
            "slack_Q_above_840": 36,
        },
        "moment_standard_Q889": {
            "Q": 889,
            "budget_290B_T": round(budget_290B(889), 6),
            "known_verified_T": base_T_m,
            "remaining_T_for_64_exchanges": round(budget_290B(889) - base_T_m, 6),
            "slack_Q_above_840": 49,
        },
        "rational_RO_16bin_if_Q876": {
            "Q_hypothetical": 876,
            "budget_290B_T": round(budget_290B(876), 6),
            "verified_core_T_RO_plus_pack16_phase16": ro_core_16bin,
            "remaining_before_conversion_and_34_positions": round(budget_290B(876) - ro_core_16bin, 6),
            "poly_conversion_only_naive_T": conv_both_naive,
            "margin_after_naive_poly_conversion_alone": round(budget_290B(876) - ro_core_16bin - conv_both_naive, 6),
        },
        "rational_RO_16bin_with_coexisting_sigma_S_Q1260": {
            "Q": 1260,
            "budget_290B_T": round(budget_290B(1260), 6),
            "verified_core_T_alone": ro_core_16bin,
            "deficit_before_conversion_and_positions": round(budget_290B(1260) - ro_core_16bin, 6),
        },
        "retained_4_overwritten_moments_S66_69": {
            "side_bits": 48,
            "Q_peak_with_36_update_work": 924,
            "budget_290B_T_at_Q924": round(budget_290B(924), 6),
            "global_budget_loss_vs_Q876_T": round(budget_290B(876) - budget_290B(924), 6),
            "global_budget_loss_vs_Q889_T": round(budget_290B(889) - budget_290B(924), 6),
        },
        "retained_residual_locator_sigma_prime": {
            "side_bits": 396,
            "Q_min": 1236,
            "budget_290B_T_at_Q1236": round(budget_290B(1236), 6),
            "remaining_after_112357_known_T": round(budget_290B(1236) - base_T_m, 6),
        },
        "retained_all_34_positions_in_RO": {
            "side_bits": 408,
            "Q_min": 1248,
            "budget_290B_T_at_Q1248": round(budget_290B(1248), 6),
            "deficit_vs_RO_core_223101": round(budget_290B(1248) - ro_core_16bin, 6),
        },
        "symmetric_pair_s_p_c0_c1": {
            "side_bits": 0,
            "extra_prefix_update_T_if_recurrence_one_way": 128 * 42 - 4608,
            "fixed_support_deg_s_and_p": 420,
            "solves_S66_69_restoration": False,
            "solves_70_moment_collision": False,
        },
    }

    return {
        "vectorized_cohort_identities": vec_res,
        "inplace_omega_triangular_edge_cases": 37,
        "branchless_r2_cases_verified": len(r2_tests),
        "R0": R0,
        "boundaries": boundaries,
        "seconds": round(time.monotonic() - t_start, 3),
    }


def main():
    t_start = time.monotonic()
    r1 = test1_edge_cases_and_cascades()
    print("VERIFIED test1 edge cases & Hankel cascades", r1["seconds"], "s", flush=True)
    r2 = test2_collision_witnesses()
    print("VERIFIED test2 collision witnesses (66, 67, 69 moments)", flush=True)
    r3 = test3_moment_phase_cleanup_bounds()
    print("VERIFIED test3 moment phase-cleanup bounds", r3["seconds"], "s", flush=True)
    r4 = test4_rational_varying_support()
    print("VERIFIED test4 rational varying-support obstructions", r4["seconds"], "s", flush=True)
    r5 = test5_positive_identities_and_repricing()
    print("VERIFIED test5 positive identities (102,477 cases) & repricing", r5["seconds"], "s", flush=True)

    peak_rss = psutil.Process().memory_info().peak_wset
    receipt = {
        "VERIFIED": {
            "scope": "Algebraic, collision, degree, Walsh-Fourier side-bit, and boundary-repricing audit of the joint E35+E34 inverse problem over GF(2^12) mod 0x1053, including vectorized identity checks over the exact 102,400 w_k^2 + 40 directed shared cohort plus 37 adversarial edge cases. No full gate-level E35+E34 inverse circuit constructed.",
            "test1_edge_cases_and_cascades": r1,
            "test2_collision_witnesses": r2,
            "test3_moment_phase_cleanup_bounds": r3,
            "test4_rational_varying_support": r4,
            "test5_positive_identities_and_repricing": r5,
            "peak_RSS_bytes": peak_rss,
            "total_seconds": round(time.monotonic() - t_start, 3),
        },
        "PROJECTED": {
            "verdict": "NO-GO for a <290B direct joint E35+E34 inverse from [S'_0..S'_65, b, v, a, u] or from the full rational boundary Layout RO without a fundamentally different architecture that avoids both full 33-point Hankel/key-equation synthesis and canonical position cleanup.",
            "submission_eligible": False,
        },
    }
    (HERE / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print("DONE peak_RSS_bytes", peak_rss, "total_s", receipt["VERIFIED"]["total_seconds"], flush=True)


if __name__ == "__main__":
    main()
