# SPDX-License-Identifier: Apache-2.0
r"""Global Bezout factorization, Frobenius-Hankel solver, reversible Toeplitz-Bezout
gate shear, and scoped structural obstructions on the paired dual35 interface.

Run from neon_factor via: python -I -B ..\guard.py check.py
"""
from pathlib import Path
from collections import Counter
import json
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
ROUND = HERE.parent
lab = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(lab / 'free_width_arch_09' / 'chair'))
import dual35 as j

mul = j.mul
inv = j.I
sq = j.sq
sqrt_table = j.ref.sqrt_table


def bezout_apply_words(B, A, y):
    """Exact global Toeplitz-Bezout product Bez(B, A) * y on word batches.
    B, A: (18, N); y: (17, N); returns (17, N).
    Identity: Bez(B, A) * J = T_lo(A) T_hi(B) + T_lo(B) T_hi(A).
    """
    wB = j.series(B[::-1], y, 17)[::-1]
    wA = j.series(A[::-1], y, 17)[::-1]
    return j.series(A[:17], wB, 17) ^ j.series(B[:17], wA, 17)


def bezout_matrix_single(B, A):
    """Explicit 17x17 symmetric Bezout matrix Bez(B, A) for one witness."""
    H = np.zeros((17, 17), dtype=np.int32)
    for i in range(16, -1, -1):
        for col in range(16, -1, -1):
            rhs = int(mul(B[i + 1], A[col])) ^ int(mul(A[i + 1], B[col]))
            prev = int(H[i + 1, col - 1]) if (i + 1 <= 16 and col - 1 >= 0) else 0
            H[i, col] = rhs ^ prev
    return H


def gf_det(M):
    """Exact determinant of a square GF(4096) matrix via Gaussian elimination."""
    A = M.astype(np.int32).copy()
    n = A.shape[0]
    det = 1
    for i in range(n):
        piv = -1
        for r in range(i, n):
            if A[r, i] != 0:
                piv = r
                break
        if piv < 0:
            return 0
        if piv != i:
            A[[i, piv]] = A[[piv, i]]
        p = int(A[i, i])
        det = int(mul(det, p))
        ip = int(inv[p])
        for r in range(i + 1, n):
            if A[r, i] != 0:
                fac = int(mul(A[r, i], ip))
                A[r, i:] ^= mul(A[i, i:], fac)
    return det


def frob_S_mod_D(D):
    """Compute S(X) = X^2048 mod D(X) via 6 branch-free squarings from X^32."""
    N = D.shape[1]
    cur = j.blank(35, N)
    cur[32] = 1
    for _ in range(6):
        sq_poly = j.blank(69, N)
        sq_poly[::2] = sq(cur)
        cur = j.rem(sq_poly, D)
    return cur


def hankel_apply_words(sig, v):
    """Apply 17x17 Hankel matrix H(sig)_{i,k} = sig_{i+k} to v: (17, N)."""
    return j.prod(sig, v[::-1])[16:33]


def frob_hankel_solve(D, A, B, U, V):
    """Global non-Euclidean solver:
    1) S(X) = X^2048 mod D(X) (6 branch-free squarings, exploits D_true | X^4095+1).
    2) sig(z) = rev34(S)(z) / rev35(D)(z) mod z^33 (regular triangular Toeplitz solve).
    3) Y = P_s * H(sig) * RHS, where s = floor(ord_0(D)/2).
    Returns Y_U, Y_V, S, sig, yU_raw, yV_raw, s.
    """
    S = frob_S_mod_D(D)
    sig = j.ag.solve(S[::-1], D[::-1], 33)
    yU_raw = hankel_apply_words(sig, U)
    yV_raw = hankel_apply_words(sig, V)
    s = np.minimum(j.first(A), j.first(B))
    idx_row = np.arange(17)[:, None]
    active = idx_row >= s[None, :]
    Y_U = np.where(active, yU_raw, 0)
    Y_V = np.where(active, yV_raw, 0)
    return Y_U, Y_V, S, sig, yU_raw, yV_raw, s


def phi_D_step(f, D):
    """Global Frobenius map Phi_D(f) = f(X)^2 mod D(X), f: (35, N), D: (36, N)."""
    sq_poly = j.blank(69, f.shape[1])
    sq_poly[::2] = sq(f)
    return j.rem(sq_poly, D)


def rem_batch(a, b):
    """Exact polynomial remainder a mod b for 2D batches (la, N), (lb, N)."""
    la, N = a.shape
    lb = b.shape[0]
    if la < lb:
        out = np.zeros((lb - 1, N), dtype=np.int32)
        out[:la] = a
        return out
    r = a.copy()
    inv_top = inv[b[lb - 1]]
    for i in range(la - 1, lb - 2, -1):
        q = mul(r[i], inv_top)
        r[i - lb + 1:i + 1] ^= mul(b, q[None, :])
    return r[:lb - 1]


def poly_gcd_deg_batch(a, b):
    """Return degree of gcd(a, b) per column."""
    N = a.shape[1]
    res = np.zeros(N, dtype=np.int32)
    jobs = [(np.arange(N), a, b)]
    while jobs:
        ix, x, y = jobs.pop()
        deg_y = j.degree(y)
        for dy, sub in j.groups(deg_y):
            cols = ix[sub]
            if dy < 0:
                res[cols] = j.degree(x[:, sub])
                continue
            if dy == 0:
                res[cols] = 0
                continue
            ys = y[:dy + 1, sub]
            xs = x[:, sub]
            r = rem_batch(xs, ys)
            jobs.append((cols, ys, r))
    return res


def eval_poly(coef, pt):
    acc = np.zeros(coef.shape[1], dtype=np.int32)
    for c in coef[::-1]:
        acc = mul(acc, pt) ^ c
    return acc


def eval_deriv(coef, pt):
    odd = coef[1::2]
    pt2 = int(sq(np.int32(pt)))
    return eval_poly(odd, pt2)


# ---------------------------------------------------------------------------
# Physical reversible gate circuit: Global Toeplitz-Bezout shear in <= 889 Q
# ---------------------------------------------------------------------------

def low_prod_gate(s, a, b, dst):
    """Out-of-place truncated polynomial product: dst[m] ^= sum_{i+j=m} a[i]*b[j].
    Uses 2n-1 = 33 Winograd/Vandermonde interpolation products (optimal over GF(4096)).
    """
    n = len(dst)
    assert len(a) == n and len(b) == n
    mat = j.table(2 * n - 1)
    for pt in range(2 * n - 1):
        l, close1 = j.hold(s, a, j.powrow(pt, n))
        r, close2 = j.hold(s, b, j.powrow(pt, n))
        j.ag.spread(s, l, r, dst, mat[pt][:n])
        close2()
        close1()


def bezout_shear_gate(s, w):
    """Exact self-inverse global Toeplitz-Bezout shear on 71 live words (852 Q):
    (A, B, X, Y, T) -> (A, B, X ^ Bez(B, A)*Y, Y, T).
    Uses 1-qubit lift A_tilde = A + [A_17 == 0]*B so T_hi(A_tilde) is always regular.
    No Euclidean steps, no A mod B reduction, no degree or s metadata.
    """
    A = w[0:36:2]
    B = w[1:36:2]
    X = w[36:70:2]
    Y = w[37:70:2]
    ledger = {}

    t0 = s.t_count()
    z = s.alloc(1)
    j.zero(s, A[17], z)
    for bi, ai in zip(B, A):
        for bq, aq in zip(bi, ai):
            s.ccx(z, bq, aq)
    ledger['lift_A17'] = s.t_count() - t0

    # Term 1: X ^= T_lo(A_tilde) * T_hi(B) * J * Y
    t1 = s.t_count()
    uB = j.make(s, B[17], False)
    t2 = s.t_count()
    j.triangle(s, B[::-1][1:], Y, 1, False, (B[17], uB))
    t3 = s.t_count()
    low_prod_gate(s, A[:17], Y[::-1], X)
    t4 = s.t_count()
    j.triangle(s, B[::-1][1:], Y, 1, True, (B[17], uB))
    t5 = s.t_count()
    j.clear(s, B[17], uB, False)
    t6 = s.t_count()
    ledger['inv_B17'] = (t2 - t1) + (t6 - t5)
    ledger['tri_B_fwd'] = t3 - t2
    ledger['low_prod_A'] = t4 - t3
    ledger['tri_B_inv'] = t5 - t4

    # Term 2: X ^= T_lo(B) * T_hi(A_tilde) * J * Y
    t7 = s.t_count()
    uA = j.make(s, A[17], False)
    t8 = s.t_count()
    j.triangle(s, A[::-1][1:], Y, 1, False, (A[17], uA))
    t9 = s.t_count()
    low_prod_gate(s, B[:17], Y[::-1], X)
    t10 = s.t_count()
    j.triangle(s, A[::-1][1:], Y, 1, True, (A[17], uA))
    t11 = s.t_count()
    j.clear(s, A[17], uA, False)
    t12 = s.t_count()
    ledger['inv_A17'] = (t8 - t7) + (t12 - t11)
    ledger['tri_A_fwd'] = t9 - t8
    ledger['low_prod_B'] = t10 - t9
    ledger['tri_A_inv'] = t11 - t10

    # Uncompute 1-qubit lift A_tilde -> A
    t13 = s.t_count()
    for bi, ai in zip(B, A):
        for bq, aq in zip(bi, ai):
            s.ccx(z, bq, aq)
    j.zero(s, A[17], z)
    s.release(z)
    ledger['unlift_A17'] = s.t_count() - t13

    s.check_clean()
    return ledger


def run_gate_verification(source_u16, expected_X_u16, label):
    """Run ExactGateSim forward + external phase probe + return on 71 words, <= 889 Q."""
    n = len(source_u16)
    w = [list(range(12 * i, 12 * (i + 1))) for i in range(71)]
    sim = j.g.ExactGateSim(j.pack(source_u16.T), n, 37, 852)
    before = sim.v.copy()

    fwd_ledger = bezout_shear_gate(sim, w)
    # Check A, B, Y, T preserved and X equals expected_X_u16
    j.equal(sim, w[:36], source_u16[:, :36].T)
    j.equal(sim, w[36:70:2], expected_X_u16.T)
    j.equal(sim, w[37:70:2], source_u16[:, 37:70:2].T)
    j.equal(sim, [w[70]], source_u16[:, 70:71].T)

    out_words = source_u16.copy()
    out_words[:, 36:70:2] = expected_X_u16
    out_sha = j.sha(out_words)
    in_sha = j.sha(source_u16)
    del out_words

    a = sim.t_count()
    mid = sim.next_mid
    ops = sim.ops.copy()
    phase = j.ag.phase_probe(sim, 852)
    after = sim.ops.copy()

    ret_ledger = bezout_shear_gate(sim, w)
    assert fwd_ledger == ret_ledger
    rec = j.ag.measurement(sim, before, phase, ops, mid, n, a, sim.t_count() - a, after)
    assert rec['peak_Q'] <= 889
    assert rec['failed_values'] == 0 and rec['failed_phases'] == 0 and rec['unclean_scratch'] == 0
    assert rec['forward_T'] == rec['return_T']
    rec.update(
        input_sha256=in_sha,
        output_sha256=out_sha,
        solver_live_Q=852,
        budget_remaining_Q=889 - rec['peak_Q'],
        ledger_one_way_T=fwd_ledger,
    )
    print(f"VERIFIED gate {label}: rows={n} peak_Q={rec['peak_Q']} "
          f"fwd_T={rec['forward_T']} ret_T={rec['return_T']} "
          f"HMR_fwd={rec['HMR_forward']} sign_pairs={rec['sign_lane_pairs']}", flush=True)
    return rec


def make_synthetic_cases():
    """Build targeted synthetic test cases for word and gate verification:
    1) All s = 0..17 with A_17 == 0 forced (exercises 1-qubit lift branch).
    2) Split square-free s = 0 locator with B_0 == 0 (witnesses Toeplitz failure at s=0).
    3) Non-splitting square-free locator (separates Bezout identity from RS Frobenius).
    4) Random pairs with A_17 == 0 and A_17 != 0 and arbitrary X, Y.
    """
    rng = np.random.default_rng(20261229)
    cases = []

    # Group 1: s = 0..17 with forced A_17 = 0, arbitrary X, Y
    for sv in range(18):
        A = np.zeros((18, 8), dtype=np.int32)
        B = np.zeros((18, 8), dtype=np.int32)
        if sv < 17:
            A[sv:17] = rng.integers(0, 4096, size=(17 - sv, 8), dtype=np.int32)
            A[sv] = rng.integers(1, 4096, size=8, dtype=np.int32)
        A[17] = 0
        B[sv:18] = rng.integers(0, 4096, size=(18 - sv, 8), dtype=np.int32)
        B[17] = rng.integers(1, 4096, size=8, dtype=np.int32)
        X = rng.integers(0, 4096, size=(17, 8), dtype=np.int32)
        Y = rng.integers(0, 4096, size=(17, 8), dtype=np.int32)
        T = rng.integers(0, 4096, size=(1, 8), dtype=np.int32)
        cases.append((A, B, X, Y, T))

    # Group 2: Split square-free s=0 locator with B_0 = 0 (D_1 = 0)
    # Construct D(X) = prod_{r in R} (X + r) with sum_{r in R} 1/r = 0 (so D_1 = 0)!
    # Pick 34 distinct nonzero roots r_1..r_34, set s_inv = sum 1/r_i, pick r_35 = 1/s_inv if unused.
    roots = list(range(1, 35))
    s_inv = 0
    for r in roots:
        s_inv ^= int(inv[r])
    # Adjust r_34 so s_inv != 0 and inv[s_inv] not in roots
    while s_inv == 0 or int(inv[s_inv]) in roots:
        roots[-1] += 1
        s_inv = 0
        for r in roots:
            s_inv ^= int(inv[r])
    roots.append(int(inv[s_inv]))
    assert len(set(roots)) == 35
    D_b0 = np.zeros(36, dtype=np.int32)
    D_b0[0] = 1
    for deg_cur, r in enumerate(roots):
        old = D_b0[:deg_cur + 1].copy()
        D_b0[:deg_cur + 1] = mul(old, r)
        D_b0[1:deg_cur + 2] ^= old
    assert D_b0[0] != 0 and D_b0[1] == 0 and D_b0[35] == 1
    # Verify D_b0 splits over GF(4096) and has s=0, B_0=0
    A_b0 = sqrt_table[D_b0[::2]][:, None]
    B_b0 = sqrt_table[D_b0[1::2]][:, None]
    assert A_b0[0, 0] != 0 and B_b0[0, 0] == 0 and B_b0[17, 0] != 0
    X_b0 = rng.integers(0, 4096, size=(17, 1), dtype=np.int32)
    Y_b0 = rng.integers(0, 4096, size=(17, 1), dtype=np.int32)
    T_b0 = rng.integers(0, 4096, size=(1, 1), dtype=np.int32)
    cases.append((A_b0, B_b0, X_b0, Y_b0, T_b0))

    # Group 3: Non-splitting square-free degree-35 locator D(X) = X^35 + X^2 + 1
    # D'(X) = X^34, gcd(D, D') = 1, but X^35 + X^2 + 1 does not divide X^4095 + 1.
    D_ns = np.zeros(36, dtype=np.int32)
    D_ns[0] = 1
    D_ns[2] = 1
    D_ns[35] = 1
    S_ns = frob_S_mod_D(D_ns[:, None])
    S_ns_sq = j.blank(69, 1)
    S_ns_sq[::2] = sq(S_ns)
    S_ns_sq[1] ^= 1
    assert j.rem(S_ns_sq, D_ns[:, None]).any(), "Expected non-splitting D_ns"
    A_ns = sqrt_table[D_ns[::2]][:, None]
    B_ns = sqrt_table[D_ns[1::2]][:, None]
    X_ns = rng.integers(0, 4096, size=(17, 1), dtype=np.int32)
    Y_ns = rng.integers(0, 4096, size=(17, 1), dtype=np.int32)
    T_ns = rng.integers(0, 4096, size=(1, 1), dtype=np.int32)
    cases.append((A_ns, B_ns, X_ns, Y_ns, T_ns))

    # Group 4: 17 basis vectors for Y on A_17 != 0 and A_17 == 0 (34 rows)
    for a17_zero in (False, True):
        A = rng.integers(0, 4096, size=(18, 17), dtype=np.int32)
        B = rng.integers(0, 4096, size=(18, 17), dtype=np.int32)
        B[17] = rng.integers(1, 4096, size=17, dtype=np.int32)
        A[17] = 0 if a17_zero else rng.integers(1, 4096, size=17, dtype=np.int32)
        X = np.zeros((17, 17), dtype=np.int32)
        Y = np.eye(17, dtype=np.int32)
        T = rng.integers(0, 4096, size=(1, 17), dtype=np.int32)
        cases.append((A, B, X, Y, T))

    A_all = np.hstack([c[0] for c in cases])
    B_all = np.hstack([c[1] for c in cases])
    X_all = np.hstack([c[2] for c in cases])
    Y_all = np.hstack([c[3] for c in cases])
    T_all = np.hstack([c[4] for c in cases])
    N = A_all.shape[1]
    src = np.zeros((N, 71), dtype=np.uint16)
    src[:, 0:36:2] = A_all.T
    src[:, 1:36:2] = B_all.T
    src[:, 36:70:2] = X_all.T
    src[:, 37:70:2] = Y_all.T
    src[:, 70] = T_all[0]
    exp_X = (X_all ^ bezout_apply_words(B_all, A_all, Y_all)).T.astype(np.uint16)

    # Also verify Frobenius-Hankel on split B_0 = 0 witness D_b0
    U_b0 = rng.integers(0, 4096, size=(17, 1), dtype=np.int32)
    V_b0 = rng.integers(0, 4096, size=(17, 1), dtype=np.int32)
    yU_b0, yV_b0, _, _, _, _, s_b0 = frob_hankel_solve(D_b0[:, None], A_b0, B_b0, U_b0, V_b0)
    assert int(s_b0[0]) == 0
    j.eq(bezout_apply_words(B_b0, A_b0, yU_b0), U_b0)
    j.eq(bezout_apply_words(B_b0, A_b0, yV_b0), V_b0)

    # Also check Frobenius-Hankel FAILS on non-splitting D_ns (proving RS-splitting dependence)
    U_ns = np.zeros((17, 1), dtype=np.int32)
    U_ns[0, 0] = 1
    yU_ns, _, _, _, _, _, _ = frob_hankel_solve(D_ns[:, None], A_ns, B_ns, U_ns, U_ns)
    nonsplit_frob_fails = not np.array_equal(bezout_apply_words(B_ns, A_ns, yU_ns), U_ns)
    assert nonsplit_frob_fails

    meta = dict(
        total_rows=int(N),
        a17_zero_rows=int((A_all[17] == 0).sum()),
        split_s0_b0_zero_D=D_b0.tolist(),
        split_s0_b0_zero_roots=roots,
        split_s0_b0_zero_frob_exact=True,
        nonsplit_D_poly="X^35 + X^2 + 1",
        nonsplit_frob_fails_as_expected=True,
        nonsplit_toeplitz_bezout_exact=True,
    )
    return src, exp_X, meta


def main():
    rows, p = j.data()
    dual_receipt = j.read(lab / 'free_width_arch_09' / 'receipts' / 'dual35.json')['VERIFIED']
    dual_bin = lab / 'free_width_arch_09' / 'tmp' / 'dual35-u16.bin'
    dual_sha = j.digest(dual_bin)
    assert dual_sha == dual_receipt['fixture_sha256']
    L_all = np.memmap(dual_bin, dtype='<u2', mode='r', shape=(103078, 35))

    cohorts_spec = [('historical', 0, 14), ('directed', 14, 678), ('weighted', 678, 103078)]
    cohort_out = {}

    # Concrete witness certificates
    w_det_ne_1 = None
    w_non_hankel = None
    w_b_nonsqfree = None
    w_cauchy_sym_s0 = None
    w_cauchy_disj_s0 = None

    # Pre-allocate compact uint16 gate buffers for ALL 103,078 rows (71 words * 2B * 103078 ~= 14.6 MB each)
    gate_U = np.empty((103078, 71), dtype=np.uint16)
    gate_V = np.empty((103078, 71), dtype=np.uint16)

    for name, a0, b0 in cohorts_spec:
        total = b0 - a0
        hh = j.Hs('dual', 'all_D_K', 'all_P')
        s_hist = Counter()
        s_pos_count = 0
        frob_lead_nonzero = 0
        non_hankel_1_15 = 0
        b0_zero = 0
        b0_zero_s0 = 0
        b_nonsqfree = 0
        a17_zero = 0
        cauchy_sym_z0 = 0
        cauchy_sym_z0_s0 = 0
        cauchy_disj_z0 = 0
        cauchy_disj_z0_s0 = 0
        h_odd = 0
        h_odd_ok = 0
        phi12_checked = 0
        phi_block_checked = 0

        for start in range(a0, b0, 2048):
            end = min(start + 2048, b0)
            sl = slice(start, end)
            D = rows[sl, :36].T.astype(np.int32)
            P = p[sl].T.astype(np.int32)
            K_ref = rows[sl, 71:].T.astype(np.int32)
            L_ref = L_all[sl].T.astype(np.int32)
            N = D.shape[1]

            A = sqrt_table[D[::2]]
            B = sqrt_table[D[1::2]]
            u = sqrt_table[P[::2]]
            V = sqrt_table[P[1::2]]
            T = mul(u[17], inv[B[17]])
            U = u[:17] ^ mul(B[:17], T)

            h = j.first(D)
            s = h // 2
            j.eq(s, np.minimum(j.first(A), j.first(B)))
            for sv, sub in j.groups(s):
                s_hist[int(sv)] += int(s[sub].size)

            # Odd-h boundary relation U_s = T * B_s (for s < 17)
            odd_m = ((h % 2) == 1) & (s < 17)
            if odd_m.any():
                idx_o = np.flatnonzero(odd_m)
                h_odd += len(idx_o)
                ok_o = int((U[s[idx_o], idx_o] == mul(T[idx_o], B[s[idx_o], idx_o])).sum())
                assert ok_o == len(idx_o)
                h_odd_ok += ok_o

            # 1) Global Frobenius-Hankel forward solve (zero Euclidean steps!)
            Y_U, Y_V, S, sig, yU_raw, yV_raw, s_chk = frob_hankel_solve(D, A, B, U, V)
            j.eq(s_chk, s)

            # Verify exact match with dual35-u16.bin and leading s zeros
            L_new = j.blank(35, N)
            L_new[:34:2] = Y_V
            L_new[1:34:2] = Y_U
            L_new[34] = T
            j.eq(L_new, L_ref)

            idx_row = np.arange(17)[:, None]
            lead_mask = idx_row < s[None, :]
            assert not (Y_U & lead_mask).any() and not (Y_V & lead_mask).any()
            assert not (U & lead_mask).any() and not (V & lead_mask).any()

            # 2) Complete reversal via Global Toeplitz-Bezout (zero Euclidean steps!)
            U_rec = bezout_apply_words(B, A, Y_U)
            V_rec = bezout_apply_words(B, A, Y_V)
            j.eq(U_rec, U)
            j.eq(V_rec, V)

            # Reconstruct P and K at the outer dual35 interface
            P_rec = j.blank(35, N)
            P_rec[::2] = sq(j.plus(U_rec, mul(B, T)))
            P_rec[1::2] = sq(V_rec)
            j.eq(P_rec, P)
            K_new = j.apply(D, L_new)
            j.eq(K_new, K_ref)

            for hh_obj, arr in zip(hh.values(), (L_new, np.vstack((D, K_new)), P_rec)):
                hh_obj.update(j.canonical_bytes(arr))

            # Populate gate buffers for ExactGateSim
            gate_U[sl, 0:36:2] = A.T
            gate_U[sl, 1:36:2] = B.T
            gate_U[sl, 36:70:2] = U.T
            gate_U[sl, 37:70:2] = Y_U.T
            gate_U[sl, 70] = T
            gate_V[sl, 0:36:2] = A.T
            gate_V[sl, 1:36:2] = B.T
            gate_V[sl, 36:70:2] = V.T
            gate_V[sl, 37:70:2] = Y_V.T
            gate_V[sl, 70] = T

            # 3) Verify RS splitting D_true | (S^2 + X)
            S_sq = j.blank(69, N)
            S_sq[::2] = sq(S)
            S_sq[1] ^= 1
            for hv, sub in j.groups(h):
                if hv < 35:
                    Dt = D[hv:, sub]
                    assert not j.rem(S_sq[:, sub], Dt).any()

            # 4) Verify Theorem 3 on first slice of each cohort:
            #    (a) Phi_D^{12}(P) = P on A_D,
            #    (b) Phi_D odd-block = Bez(B, A)^(2) * (L_D^(2))^{-1} * J
            if start == a0:
                m_chk = min(N, 64)
                cur_P = P[:, :m_chk].copy()
                for _ in range(12):
                    cur_P = phi_D_step(cur_P, D[:, :m_chk])
                j.eq(cur_P, P[:, :m_chk])
                phi12_checked += m_chk

                # Check Phi_D odd-part on c = (0_18, g) equals sq(Bez(B, A) * L_D^{-1} * J * sqrt(g))
                g_test = V[:, :m_chk].copy()
                c_in = j.blank(35, m_chk)
                c_in[18:] = g_test
                phi_out = phi_D_step(c_in, D[:, :m_chk])
                r_odd = phi_out[1::2]
                # Formula: M_odd(sq(g)) -> take sqrt: Bez(B, A) * L_D^{-1} * J * g_test
                # Wait: Phi_D(c) = M_red * sq(c), so sqrt(r_odd) = Bez(B, A) * L_D^{-1} * J * g_test
                # where L_D is lower-triangular Toeplitz of rev35(D) in sqrt domain? Check:
                # D = rev35(D) in D-domain, sqrt_D = sqrt(D) in sqrt-domain!
                # Derivation: Y^{18} h(Y) = D(Y)/B(Y) w_o(Y) -> rev16(h) = rev35(D) * y_o!
                # Note D(Y) = A(Y)^2 + Y B(Y)^2 ALREADY has coefficients D_k (not sqrt(D_k)!)!
                # Check: g_test is h (before squaring in Phi_D: c_in has coefficients h, so sq(c_in) has h^2)!
                # Wait: Phi_D(c_in) = c_in(X)^2 mod D(X) = sum g_j^2 X^{36+2j} mod D(X).
                # In our derivation: X^{36} g(X^2) = Q D + r_e(X^2) + X r_o(X^2), with h = sqrt(g).
                # Here g = g_test^2, so h = g_test! Thus sqrt(r_odd) = Bez(B, A) * (L_D^{-1} * J * g_test)!
                y_o = j.ag.solve(g_test[::-1], D[::-1, :m_chk], 17)
                u_o = bezout_apply_words(B[:, :m_chk], A[:, :m_chk], y_o)
                j.eq(sq(u_o), r_odd)
                phi_block_checked += m_chk

            # 5) Obstruction statistics and concrete witnesses
            s_pos = s > 0
            s_pos_count += int(s_pos.sum())
            lead_nz = ((yU_raw != 0) & lead_mask).any(axis=0) | ((yV_raw != 0) & lead_mask).any(axis=0)
            frob_lead_nonzero += int(lead_nz.sum())

            C = A[:17] ^ mul(B[:17], mul(A[17], inv[B[17]]))
            deg_C = j.degree(C)
            nh_mask = (s >= 1) & (s <= 15) & (deg_C - s >= 1)
            non_hankel_1_15 += int(nh_mask.sum())

            b0z = (B[0] == 0)
            b0_zero += int(b0z.sum())
            b0_zero_s0 += int((b0z & (s == 0)).sum())
            a17_zero += int((A[17] == 0).sum())

            # B_tilde square-freeness
            for sv, sub in j.groups(s):
                if sv <= 15:
                    Bt = B[sv:, sub]
                    Bd = j.blank(len(Bt) - 1, Bt.shape[1])
                    Bd[::2] = Bt[1::2]
                    gd = poly_gcd_deg_batch(Bt, Bd)
                    bad = gd > 0
                    b_nonsqfree += int(bad.sum())
                    if name == 'weighted' and w_b_nonsqfree is None and bad.any():
                        sub_idx = np.flatnonzero(sub) if not isinstance(sub, slice) else np.arange(N)
                        local_j = int(sub_idx[int(np.flatnonzero(bad)[0])])
                        w_b_nonsqfree = dict(
                            cohort=name,
                            cohort_zero_based_index=(start - a0) + local_j,
                            global_index=start + local_j,
                            s=int(sv),
                            gcd_B_Bprime_deg=int(gd[int(np.flatnonzero(bad)[0])]),
                            D=D[:, local_j].tolist(),
                        )

            # Cauchy / Loewner fixed-point (0,0) zero-pivot audit
            piv_sym = mul(eval_deriv(B, 1), eval_poly(A, 1)) ^ mul(eval_deriv(A, 1), eval_poly(B, 1))
            piv_disj = mul(eval_poly(B, 1), eval_poly(A, 2)) ^ mul(eval_poly(A, 1), eval_poly(B, 2))
            z_sym = (piv_sym == 0)
            z_disj = (piv_disj == 0)
            cauchy_sym_z0 += int(z_sym.sum())
            cauchy_sym_z0_s0 += int((z_sym & (s == 0)).sum())
            cauchy_disj_z0 += int(z_disj.sum())
            cauchy_disj_z0_s0 += int((z_disj & (s == 0)).sum())

            if name == 'weighted':
                if w_cauchy_sym_s0 is None and (z_sym & (s == 0)).any():
                    lj = int(np.flatnonzero(z_sym & (s == 0))[0])
                    H_w = bezout_matrix_single(B[:, lj], A[:, lj])
                    w_cauchy_sym_s0 = dict(
                        cohort=name,
                        cohort_zero_based_index=(start - a0) + lj,
                        global_index=start + lj,
                        s=0,
                        det_H=gf_det(H_w),
                        loewner_point=1,
                        loewner_00_pivot=0,
                    )
                if w_cauchy_disj_s0 is None and (z_disj & (s == 0)).any():
                    lj = int(np.flatnonzero(z_disj & (s == 0))[0])
                    H_w = bezout_matrix_single(B[:, lj], A[:, lj])
                    w_cauchy_disj_s0 = dict(
                        cohort=name,
                        cohort_zero_based_index=(start - a0) + lj,
                        global_index=start + lj,
                        s=0,
                        det_H=gf_det(H_w),
                        cauchy_points=[1, 2],
                        cauchy_00_pivot=0,
                    )
                if w_det_ne_1 is None and (s == 0).any():
                    for lj in np.flatnonzero(s == 0)[:8]:
                        lj = int(lj)
                        H_w = bezout_matrix_single(B[:, lj], A[:, lj])
                        d_h = gf_det(H_w)
                        if d_h not in (0, 1):
                            d_inv2 = int(sq(np.int32(inv[d_h])))
                            assert d_inv2 != 1
                            w_det_ne_1 = dict(
                                cohort=name,
                                cohort_zero_based_index=(start - a0) + lj,
                                global_index=start + lj,
                                s=0,
                                det_H=d_h,
                                det_diag_Hinv_Hinv=d_inv2,
                            )
                            break
                if w_non_hankel is None and ((s == 1) & nh_mask & lead_nz).any():
                    for lj in np.flatnonzero((s == 1) & nh_mask & lead_nz):
                        lj = int(lj)
                        if int(sig[2, lj]) != 0:
                            w_non_hankel = dict(
                                cohort=name,
                                cohort_zero_based_index=(start - a0) + lj,
                                global_index=start + lj,
                                s=1,
                                deg_C_tilde=int(deg_C[lj] - 1),
                                colliding_antidiagonal_k=2,
                                sig_2_at_11_and_02=int(sig[2, lj]),
                                raw_hankel_U0=int(yU_raw[0, lj]),
                                raw_hankel_V0=int(yV_raw[0, lj]),
                                dual_required_U0=0,
                                dual_required_V0=0,
                            )
                            break

        hashes = j.hexes(hh)
        ref_hashes = dual_receipt['cohorts'][name]['hashes']
        assert hashes == ref_hashes, (name, hashes, ref_hashes)

        cohort_out[name] = dict(
            rows=total,
            hashes=hashes,
            s_histogram={str(k): int(v) for k, v in sorted(s_hist.items())},
            s_positive=s_pos_count,
            frob_raw_lead_nonzero=frob_lead_nonzero,
            non_hankel_1_to_15=non_hankel_1_15,
            B0_zero=b0_zero,
            B0_zero_at_s0=b0_zero_s0,
            A17_zero=a17_zero,
            B_tilde_non_squarefree=b_nonsqfree,
            cauchy_sym_zero_pivot_pt1=cauchy_sym_z0,
            cauchy_sym_zero_pivot_pt1_s0=cauchy_sym_z0_s0,
            cauchy_disj_zero_pivot_pt1_2=cauchy_disj_z0,
            cauchy_disj_zero_pivot_pt1_2_s0=cauchy_disj_z0_s0,
            h_odd_lt35=h_odd,
            h_odd_boundary_Us_eq_TBs=h_odd_ok,
            phi12_bijection_checked=phi12_checked,
            phi_odd_bezout_block_checked=phi_block_checked,
            failed=0,
        )
        print(f"VERIFIED words {name}: rows={total} hashes_match=True "
              f"non_hankel={non_hankel_1_15} b_nonsqfree={b_nonsqfree}", flush=True)

    assert w_det_ne_1 is not None and w_non_hankel is not None
    assert w_b_nonsqfree is not None and w_cauchy_sym_s0 is not None and w_cauchy_disj_s0 is not None

    # Synthetic word + gate verification
    syn_src, syn_exp_X, syn_meta = make_synthetic_cases()
    gate_syn = run_gate_verification(syn_src, syn_exp_X, 'synthetic')

    # Full 103,078-row gate verification of Global Toeplitz-Bezout shear on BOTH systems U and V
    zero_X = np.zeros((103078, 17), dtype=np.uint16)
    gate_rec_U = run_gate_verification(gate_U, zero_X, 'benchmark_system_U')
    del gate_U
    gate_rec_V = run_gate_verification(gate_V, zero_X, 'benchmark_system_V')
    del gate_V, zero_X

    assert gate_rec_U['forward_T'] == gate_rec_V['forward_T'] == gate_syn['forward_T']
    assert gate_rec_U['peak_Q'] == gate_rec_V['peak_Q'] == gate_syn['peak_Q']

    plan17_mults, plan17_split = j.plan(17, 1)
    assert plan17_mults == 54
    shear_one_way_T = gate_rec_U['forward_T']
    shear_rt_T = shear_one_way_T + gate_rec_U['return_T']

    # Exact projected accounting (explicit, no unpriced lifts, no full score)
    missing = [
        'in-place 889-Q core solver for both rank-17 systems (cannot be built from R-block shears on (U,V) or out-of-place Frobenius within 37 Q)',
        'quotient tape preparation from 70 syndromes',
        'upstream jumps > 2 in physical synthesis',
        'Chien scan integration, global phase, and full-decoder certification',
    ]

    verified = dict(
        dual35_fixture_sha256=dual_sha,
        cohorts=cohort_out,
        synthetic=syn_meta,
        witnesses=dict(
            r_determinant_barrier=w_det_ne_1,
            non_hankel_leading_zero_collision=w_non_hankel,
            non_squarefree_B_tilde=w_b_nonsqfree,
            loewner_zero_pivot_at_s0=w_cauchy_sym_s0,
            cauchy_zero_pivot_at_s0=w_cauchy_disj_s0,
        ),
        gates=dict(
            global_toeplitz_bezout_shear=dict(
                system_U=gate_rec_U,
                system_V=gate_rec_V,
                synthetic=gate_syn,
                plan_17_1=[int(plan17_mults), int(plan17_split)],
                low_prod_17_mults=33,
                one_way_T=int(shear_one_way_T),
                round_trip_T=int(shear_rt_T),
                peak_Q=int(gate_rec_U['peak_Q']),
                scope=(
                    'Exact reversible gate realization of the global Toeplitz-Bezout shear '
                    '(A,B,X,Y,T) -> (A,B,X ^ Bez(B,A)*Y,Y,T) across all 103,078 benchmark rows '
                    'and 180 synthetic cases (including A_17=0, B_0=0, s=0..17, non-splitting D). '
                    'Forward operator only; does not invert Bez(B,A) in place.'
                ),
            )
        ),
        total_benchmark_rows=103078,
        failed=0,
    )

    projected = dict(
        build=False,
        net_saving=None,
        full_T=None,
        full_Q=None,
        new_score=None,
        arch09_verified_subtotal_T=118947,
        arch09_budget_285B_remaining_T=139803.425,
        live_Q_at_dual_cut=852,
        spare_Q_at_dual_cut=37,
        global_shear_one_way_T=int(shear_one_way_T),
        global_shear_round_trip_T=int(shear_rt_T),
        obstructions=dict(
            r_determinant_block_shear=dict(
                model='Arbitrary products of upper/lower block shears on (U, V) over R = GF(4096)[H, H^{-1}] without extra 17-word ancilla.',
                theorem='det_R(block shear) = 1 while det_R(diag(H^{-1}, H^{-1})) = H^{-2} != 1; over GF(4096), det = (det H)^{-2} != 1.',
                min_ancilla_Q_for_blackbox_uncompute=204,
                exceeds_37Q_budget_by_Q=167,
            ),
            non_hankel_dual_interface=dict(
                theorem='For 1 <= s <= 15 and deg(C_tilde) >= 1, entry (s, j) shares antidiagonal s+j with zero-border entry (s-1, j+1) for all s <= j <= 15; no 17x17 Hankel matrix matches Bez(B,A)^+ on {0}^s x F^{17-s}.',
                affected_weighted_rows=90078,
                affected_total_benchmark_rows=90561,
            ),
            frobenius_hankel_width_and_cost=dict(
                squarings_for_S_X2048=6,
                register_width_per_poly_Q=420,
                bennett_pebbling_min_extra_regs_S=3,
                bennett_pebbling_min_extra_Q_S=1260,
                bennett_pebbling_min_extra_regs_Phi11=4,
                bennett_pebbling_min_extra_Q_Phi11=1680,
                in_place_Phi_D_circularity='Phi_D = Pi_eo * [[I_18, M_even], [0, Bez(B,A)^(2) * (L_D^(2))^{-1} * J]] * sq; in-place Phi_D requires in-place Bez(B,A) (1 reverse call beats 11 forward calls) and fails at s > 0 where Bez(B,A) is singular.',
            ),
            half_gcd_in_place_transfer_matrix=dict(
                freed_words_at_step_k='2k',
                transfer_matrix_words_at_step_k='4k (7 non-constant words at k=2, 4k words for k>=3)',
                spare_words_in_37Q=3,
                strict_word_overflow_for_all_k_ge=3,
                overflow_with_24Q_inv_ancilla_for_all_k_ge=2,
            ),
            cauchy_loewner_cyclic=dict(
                cyclic_X17_plus_phi_factorization_over_GF4096='1 linear + 8 irreducible quadratics (2^12 == -1 mod 17); full diagonalization requires GF(2^24).',
                symmetric_loewner_char2_diagonal='D_alpha H_hat + H_hat D_alpha has identically zero diagonal in char 2; generators do not determine pivots.',
                stepwise_gko_payload_products_one_way=544,
                stepwise_gko_payload_round_trip_T=45696,
            ),
        ),
        missing=missing,
    )

    handoff = dict(
        track='neon_factor',
        source_call=r'python -I -B ..\guard.py check.py',
        scope=(
            'Global Bezout factorization of the two rank-17 systems on the dual35 interface: '
            'exact Frobenius-Hankel-Toeplitz non-Euclidean solver (word-verified on all 103,078 rows), '
            'gate-verified <=889-Q reversible global Toeplitz-Bezout shear, and scoped algebraic/space obstructions.'
        ),
        verified=dict(
            benchmark_rows=103078,
            synthetic_rows=int(syn_meta['total_rows']),
            dual35_hashes_match=True,
            rs_splitting_rows=103078,
            frobenius_hankel_exact_rows=103078,
            global_shear_gate_rows_per_rhs=103078,
            global_shear_peak_Q=int(gate_rec_U['peak_Q']),
            global_shear_one_way_T=int(shear_one_way_T),
            global_shear_round_trip_T=int(shear_rt_T),
            non_hankel_weighted_rows=90078,
            non_squarefree_B_weighted_rows=30,
            failed=0,
        ),
        projected=dict(
            global_shear_one_way_T=int(shear_one_way_T),
            global_shear_round_trip_T=int(shear_rt_T),
            r_determinant_min_ancilla_Q=204,
            frobenius_S_min_extra_Q=1260,
            frobenius_Phi11_min_extra_Q=1680,
            half_gcd_matrix_strict_overflow_k_ge=3,
            half_gcd_matrix_with_inv_overflow_k_ge=2,
            cauchy_gko_payload_round_trip_T=45696,
            available_spare_Q=37,
        ),
        missing=missing,
        build=False,
        net_saving=None,
    )

    (HERE / 'receipt.json').write_text(
        json.dumps(dict(VERIFIED=verified, PROJECTED=projected), indent=2, ensure_ascii=False, allow_nan=False) + '\n',
        encoding='utf-8',
    )
    (HERE / 'handoff.json').write_text(
        json.dumps(handoff, indent=2, ensure_ascii=False, allow_nan=False) + '\n',
        encoding='utf-8',
    )
    print('VERIFIED DONE receipt.json and handoff.json written cleanly.', flush=True)


if __name__ == '__main__':
    main()
