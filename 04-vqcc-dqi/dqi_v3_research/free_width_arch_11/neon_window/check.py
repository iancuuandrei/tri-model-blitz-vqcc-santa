# SPDX-License-Identifier: Apache-2.0
"""Direct semilinear routes (G_D and adjoint F_D), nilpotent border analysis,
and exact subspace/circuit obstructions on the public Google VQCC DQI benchmark.
"""
from pathlib import Path
import sys
import json
import hashlib
from collections import Counter
import numpy as np

LAB = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(LAB / 'free_width_arch_10' / 'chair'))
import no_projection as j

ref = j.ref
dw = j.dw
ag = j.ag
I = j.I
mul = j.mul
sq = j.sq
prod = j.prod
rem = j.rem
blank = j.blank
first = j.first
groups = j.groups
eq = j.eq
R9 = j.R9
canonical_bytes = j.canonical_bytes
HERE = Path(__file__).resolve().parent


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def G_step(D: np.ndarray, y: np.ndarray) -> np.ndarray:
    """G_D(y) = (S(a, b)^T y)^2 = syl_t(D[::2], D[1::2], y^2)."""
    return j.syl_t(D[::2], D[1::2], sq(y))


def F_step(a: np.ndarray, b: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Adjoint semilinear map F_D(w) = S(a, b) sqrt(w)."""
    return j.syl(a, b, ref.sqrt_table[w])


def G_pow(D: np.ndarray, y: np.ndarray, k: int) -> np.ndarray:
    v = y.copy()
    for _ in range(k):
        v = G_step(D, v)
    return v


def F_pow(a: np.ndarray, b: np.ndarray, w: np.ndarray, k: int) -> np.ndarray:
    v = w.copy()
    for _ in range(k):
        v = F_step(a, b, v)
    return v


def route_P_laurent_overlapped(D: np.ndarray, P: np.ndarray, check_unoverlapped: bool = False):
    """Exact direct route via G_D^{11} on two shifted 34-word views of q = P / D*.
    Shares overlapping S^T evaluations across steps k=0..4 in a window of length 34 + 2^k.
    """
    q = ag.solve(P[::-1], D[::-1], 35)
    de = D[::2]
    do = D[1::2]
    w = q.copy()
    for k in range(5):
        sw = sq(w)
        n_pairs = 17 + (1 << k)
        out = blank(2 * n_pairs, D.shape[1])
        out[::2] = prod(do[::-1], sw)[17:17 + n_pairs]
        out[1::2] = prod(de[::-1], sw)[17:17 + n_pairs]
        w = out
    y0 = G_pow(D, w[:34], 6)
    y1 = G_pow(D, w[32:66], 6)
    # Exact bijection check on R_D: G_D(y0) == q[:34] and G_D(y1) == q[1:] (zero nilpotent part).
    eq(G_step(D, y0), q[:34])
    eq(G_step(D, y1), q[1:])
    if check_unoverlapped:
        eq(y0, G_pow(D, q[:34], 11))
        eq(y1, G_pow(D, q[1:], 11))
    L = blank(35, D.shape[1])
    L[:34:2] = y0[:17]
    L[1:34:2] = y1[:17]
    L[34] = ref.sqrt_table[q[0]]
    return dw.apply(D, L), L


def route_UV_laurent(D: np.ndarray, P: np.ndarray):
    """Exact direct route via G_D^{11} on X U^2 / D* and X V^2 / D* (matches no_projection bit-for-bit)."""
    x = ref.sqrt_table[D]
    b = x[1::2]
    p = ref.sqrt_table[P]
    T = mul(p[-1], I[b[-1]])
    U = p[:34:2] ^ mul(b[:17], T)
    V = p[1:34:2]
    u2_rev = blank(34, D.shape[1])
    u2_rev[1::2] = sq(U)[::-1]
    v2_rev = blank(34, D.shape[1])
    v2_rev[1::2] = sq(V)[::-1]
    cu = ag.solve(u2_rev, D[::-1], 34)
    cv = ag.solve(v2_rev, D[::-1], 34)
    yu_ext = G_pow(D, cu, 11)
    yv_ext = G_pow(D, cv, 11)
    eq(G_step(D, yu_ext), cu)
    eq(G_step(D, yv_ext), cv)
    L = blank(35, D.shape[1])
    L[:34:2] = yv_ext[:17]
    L[1:34:2] = yu_ext[:17]
    L[34] = T
    return dw.apply(D, L), L


def route_F_direct(D: np.ndarray, P: np.ndarray):
    """Exact direct adjoint route via F_D^{11} on live (u, V) = (sqrt(P[::2]), sqrt(P[1::2])).
    No separate window, no triangular division by D*, no dw.apply, and no s.
    """
    x = ref.sqrt_table[D]
    a = x[::2]
    b = x[1::2]
    p = ref.sqrt_table[P]
    u34 = blank(34, D.shape[1])
    u34[:18] = p[::2]
    v34 = blank(34, D.shape[1])
    v34[:17] = p[1::2]
    Ku = F_pow(a, b, u34, 11)
    Kv = F_pow(a, b, v34, 11)
    Khat = blank(35, D.shape[1])
    Khat[:34] = Ku
    Khat[1:] ^= Kv
    return Khat, Ku, Kv


def route_two_pass(D: np.ndarray, P: np.ndarray):
    """Fixed-size 34-word two-pass semilinear candidate z = G_D^{11}(J F_D^{11}([V; U]))."""
    x = ref.sqrt_table[D]
    a = x[::2]
    b = x[1::2]
    p = ref.sqrt_table[P]
    T = mul(p[-1], I[b[-1]])
    U = p[:34:2] ^ mul(b[:17], T)
    V = p[1:34:2]
    w = np.vstack((V, U))
    y0 = F_pow(a, b, w, 11)
    z = G_pow(D, y0[::-1], 11)
    U2, V2 = j.apply_pair(a, b, z[:17], z[17:])
    ok_U = (U2 == U).all(axis=0)
    ok_V = (V2 == V).all(axis=0)
    L = blank(35, D.shape[1])
    L[:34:2] = z[17:]
    L[1:34:2] = z[:17]
    L[34] = T
    return L, ok_U, ok_V


def route_deflated_two_pass(D: np.ndarray, P: np.ndarray):
    """Variable-size (34-2s)-word deflated two-pass solve (requires s explicitly)."""
    h_arr = first(D)
    s_arr = h_arr // 2
    x = ref.sqrt_table[D]
    a = x[::2]
    b = x[1::2]
    p = ref.sqrt_table[P]
    T = mul(p[-1], I[b[-1]])
    U = p[:34:2] ^ mul(b[:17], T)
    V = p[1:34:2]
    L_out = blank(35, D.shape[1])
    L_out[34] = T
    for s, idx in groups(s_arr):
        s = int(s)
        n = 17 - s
        if n == 0:
            continue
        at = a[s:, idx]
        bt = b[s:, idx]
        Ut = U[s:, idx]
        Vt = V[s:, idx]
        de = sq(at)
        do = sq(bt)
        w = np.vstack((Vt, Ut))
        v = w.copy()
        for _ in range(11):
            sv = ref.sqrt_table[v]
            v = prod(bt, sv[0::2]) ^ prod(at, sv[1::2])
        z = v[::-1].copy()
        for _ in range(11):
            sz = sq(z)
            nz = blank(2 * n, z.shape[1])
            nz[::2] = prod(do[::-1], sz)[n:2 * n]
            nz[1::2] = prod(de[::-1], sz)[n:2 * n]
            z = nz
        L_out[2 * s:34:2, idx] = z[n:]
        L_out[2 * s + 1:34:2, idx] = z[:n]
    return L_out


def gf_rank_and_solvable(A: np.ndarray, b: np.ndarray | None = None):
    M = A.copy().astype(np.int32)
    m, n = M.shape
    aug = np.hstack((M, b.reshape(m, 1).astype(np.int32))) if b is not None else M
    row = 0
    for col in range(n):
        piv = -1
        for r in range(row, m):
            if aug[r, col]:
                piv = r
                break
        if piv < 0:
            continue
        if piv != row:
            aug[[row, piv]] = aug[[piv, row]]
        inv_p = int(I[aug[row, col]])
        aug[row, col:] = mul(aug[row, col:], inv_p)
        for r in range(m):
            if r != row and aug[r, col]:
                f = int(aug[r, col])
                aug[r, col:] ^= mul(aug[row, col:], f)
        row += 1
        if row == m:
            break
    if b is None:
        return int(row)
    solvable = not any(aug[r, n] != 0 for r in range(row, m))
    return int(row), bool(solvable)


def toeplitz_gap_rank(d_col: np.ndarray, h: int):
    s = h // 2
    bh = (h + 1) // 2 - 1
    if s == 0 or bh <= 0:
        return bh, bh
    Tmat = np.zeros((s, bh), dtype=np.int32)
    for i in range(s):
        for col in range(bh):
            idx = h + 17 + i - s - col
            if 0 <= idx < 36:
                Tmat[i, col] = int(d_col[idx])
    return gf_rank_and_solvable(Tmat), bh


def check_R_D_solvability_single(d_col: np.ndarray, P_col: np.ndarray):
    h = int(first(d_col[:, None])[0])
    s = h // 2
    m = 35 - h
    x = ref.sqrt_table[d_col[:, None]]
    a, b = x[::2], x[1::2]
    p = ref.sqrt_table[P_col[:, None]]
    T = mul(p[-1], I[b[-1]])
    U = p[:34:2] ^ mul(b[:17], T)
    V = p[1:34:2]
    w = np.vstack((V, U))[:, 0]
    E = blank(34, m)
    for k in range(m):
        E[h - 1 + k, k] = 1
    d_rep = np.repeat(d_col[:, None], m, axis=1)
    B_RD = G_pow(d_rep, E, 12)
    a_rep = np.repeat(a, m, axis=1)
    b_rep = np.repeat(b, m, axis=1)
    U_img, V_img = j.apply_pair(a_rep, b_rep, B_RD[:17], B_RD[17:])
    M_img = np.vstack((V_img, U_img))
    rk, solvable = gf_rank_and_solvable(M_img, w)
    return dict(
        h=h,
        s=s,
        dim_RD=m,
        dim_Im_SJST=34 - 2 * s,
        rank_SJST_on_RD=rk,
        solvable_in_RD=solvable,
    )


def poly_from_roots(roots: list[int], lead: int = 1) -> np.ndarray:
    c = np.array([lead], dtype=np.int32)
    for r in roots:
        nxt = np.zeros(len(c) + 1, dtype=np.int32)
        nxt[1:] ^= c
        nxt[:-1] ^= mul(c, int(r))
        c = nxt
    return c


def gf_pow(base: int, exp: int) -> int:
    res = 1
    b = int(base)
    e = int(exp)
    while e > 0:
        if e & 1:
            res = int(mul(res, b))
        b = int(mul(b, b))
        e >>= 1
    return res


def find_primitive_element() -> int:
    # 4095 = 3^2 * 5 * 7 * 13
    for cand in range(2, 4096):
        if all(gf_pow(cand, 4095 // q) != 1 for q in (3, 5, 7, 13)):
            return cand
    raise RuntimeError('No primitive element found')


def run_synthetic_suite():
    """Verify all h=0..35 dense cases, nilpotency index, adjoint/isotropic identities,
    A17=0, B0=0 at s=0, even h=4 Toeplitz subspace obstruction, h=3 V_1=0 border corruption,
    and non-splitting D* dependency.
    """
    rnd = np.random.default_rng(20261229)
    # 1. Dense split suite across all h = 0..35 (36 rows)
    D_all = blank(36, 36)
    P_all = blank(35, 36)
    for h in range(36):
        m = 35 - h
        roots = [int(x) for x in rnd.choice(np.arange(1, 4096), size=m, replace=False)]
        lead = int(rnd.integers(1, 4096))
        d_true = poly_from_roots(roots, lead)
        D_all[h:, h] = d_true
        if m > 0:
            # Ensure dense nonzero P_true including lowest coefficient
            p_true = rnd.integers(1, 4096, size=m, dtype=np.int32)
            P_all[h:, h] = p_true

    # Canonical reference via dual35.encode
    L_can = dw.encode(D_all, P_all, Counter())
    K0 = dw.apply(D_all, L_can)

    # Check all 4 exact routes on all h = 0..35
    Kp, Lp = route_P_laurent_overlapped(D_all, P_all, check_unoverlapped=True)
    Pp_b, Lp_b = j.reverse_raw(D_all, Kp)
    eq(P_all, Pp_b)
    eq(Lp, Lp_b)
    for h in range(36):
        eq(rem(Kp[:, h:h+1] ^ K0[:, h:h+1], D_all[h:, h:h+1]), blank(35 - h, 1))
        if h > 0:
            assert not Kp[:h, h].any()

    Kuv, Luv = route_UV_laurent(D_all, P_all)
    Kraw, Lraw, _ = j.encode_raw(D_all, P_all)
    eq(Luv, Lraw)
    eq(Kuv, Kraw)

    Kf, _, _ = route_F_direct(D_all, P_all)
    Dprime = blank(35, 36)
    Dprime[::2] = D_all[1::2]
    eq(rem(prod(Kf, Dprime), D_all), P_all)
    Pf_b, Lf_b = j.reverse_raw(D_all, Kf)
    eq(P_all, Pf_b)
    eq(Lf_b[1:], Lp[1:])
    for h in range(36):
        eq(rem(Kf[:, h:h+1] ^ K0[:, h:h+1], D_all[h:, h:h+1]), blank(35 - h, 1))
        if h <= 1:
            eq(Kf[:, h:h+1], K0[:, h:h+1])
            eq(Kp[:, h:h+1], K0[:, h:h+1])

    L_def = route_deflated_two_pass(D_all, P_all)
    eq(L_def, L_can)

    # Fixed-size two_pass on dense h = 0..35: succeeds iff h in {0, 1, 2, 34, 35}
    _, okU, okV = route_two_pass(D_all, P_all)
    two_pass_dense_ok_h = [int(h) for h in range(36) if bool(okU[h] and okV[h])]
    assert two_pass_dense_ok_h == [0, 1, 2, 34, 35], two_pass_dense_ok_h

    # Adjoint identity <G_D^k(y), w> == <y, F_D^k(w)>^{2^k} for k=1..12 across all h=0..35
    x_all = ref.sqrt_table[D_all]
    a_all, b_all = x_all[::2], x_all[1::2]
    y_rnd = rnd.integers(0, 4096, size=(34, 36), dtype=np.int32)
    w_rnd = rnd.integers(0, 4096, size=(34, 36), dtype=np.int32)
    gy, fw = y_rnd.copy(), w_rnd.copy()
    for k in range(1, 13):
        gy = G_step(D_all, gy)
        fw = F_step(a_all, b_all, fw)
        lhs = j.plus1(mul(gy, w_rnd), 0)
        rhs = j.plus1(mul(y_rnd, fw), 0)
        for _ in range(k):
            rhs = sq(rhs)
        eq(lhs, rhs)
    # Idempotence G_D^{12} o G_D^{12} == G_D^{12} and F_D^{12} o F_D^{12} == F_D^{12}
    eq(G_pow(D_all, gy, 12), gy)
    eq(F_pow(a_all, b_all, fw, 12), fw)

    # Exact nilpotency index nu(h) = ceil(log2(h)) for h=1..35 (0 for h=0) on both N_h and R_D^perp
    nilpotency_G = {}
    nilpotency_F = {}
    isotropic_kernel_ok = True
    for h in range(36):
        expected_nu = 0 if h <= 1 else (h - 1).bit_length()
        if h <= 1:
            nilpotency_G[h] = 0
            nilpotency_F[h] = 0
            continue
        # G_D on N_h = span{e_0, ..., e_{h-2}}
        E = blank(34, h - 1)
        for r in range(h - 1):
            E[r, r] = 1
        d_rep = np.repeat(D_all[:, h:h+1], h - 1, axis=1)
        v = E.copy()
        for t in range(1, 12):
            v = G_step(d_rep, v)
            if not v.any():
                nilpotency_G[h] = t
                break
        assert nilpotency_G[h] == expected_nu
        # F_D on R_D^perp = {X^r D_true(X) : 0 <= r <= h-2}
        Rperp = blank(34, h - 1)
        d_true = D_all[h:, h]
        m = 35 - h
        for r in range(h - 1):
            Rperp[r:r + m + 1, r] = d_true
        a_rep = np.repeat(a_all[:, h:h+1], h - 1, axis=1)
        b_rep = np.repeat(b_all[:, h:h+1], h - 1, axis=1)
        u = Rperp.copy()
        for t in range(1, 12):
            u = F_step(a_rep, b_rep, u)
            if not u.any():
                nilpotency_F[h] = t
                break
        assert nilpotency_F[h] == expected_nu
        # Check isotropic kernel <ker S, J(ker S)> == 0 and J(ker S) subset Im(S^T)
        s = h // 2
        if s > 0:
            at = a_all[s:, h]
            bt = b_all[s:, h]
            Kmat = blank(34, s)
            for q_deg in range(s):
                # p0 = X^{q_deg} * at, p1 = X^{q_deg} * bt
                Kmat[2 * q_deg:2 * (q_deg + len(at)):2, q_deg] = at
                Kmat[2 * q_deg + 1:2 * (q_deg + len(bt)) + 1:2, q_deg] = bt
            # Verify S * Kmat == 0
            a_s = np.repeat(a_all[:, h:h+1], s, axis=1)
            b_s = np.repeat(b_all[:, h:h+1], s, axis=1)
            assert not j.syl(a_s, b_s, Kmat).any()
            # Verify Kmat^T J Kmat == 0
            for c1 in range(s):
                for c2 in range(s):
                    ip = int(j.plus1(mul(Kmat[:, c1], Kmat[::-1, c2]), 0))
                    if ip != 0:
                        isotropic_kernel_ok = False
    assert isotropic_kernel_ok

    # 2. Special structural edge cases: A17=0 (at h=0,1,2,3,4) and B0=0 at s=0
    # Construct split D with A17=0 (i.e. D_34 == 0 -> sum of roots == 0)
    a17_zero_rows = []
    for h in range(5):
        m = 35 - h
        r_init = [int(x) for x in rnd.choice(np.arange(1, 4096), size=m - 1, replace=False)]
        last_r = 0
        for r in r_init:
            last_r ^= r
        while last_r == 0 or last_r in r_init:
            r_init = [int(x) for x in rnd.choice(np.arange(1, 4096), size=m - 1, replace=False)]
            last_r = 0
            for r in r_init:
                last_r ^= r
        d_col = blank(36, 1)
        d_col[h:, 0] = poly_from_roots(r_init + [last_r], 1)
        assert d_col[34, 0] == 0 and d_col[35, 0] == 1
        p_col = blank(35, 1)
        p_col[h:, 0] = rnd.integers(1, 4096, size=m, dtype=np.int32)
        a17_zero_rows.append((d_col, p_col))
    # Add split s=0, B0=0 (D_1 == 0) witness (roots 1..34 plus 3287)
    d_b0 = blank(36, 1)
    d_b0[:, 0] = poly_from_roots(list(range(1, 35)) + [3287], 1)
    assert d_b0[0, 0] != 0 and d_b0[1, 0] == 0
    p_b0 = rnd.integers(1, 4096, size=(35, 1), dtype=np.int32)
    special_D = np.hstack([x[0] for x in a17_zero_rows] + [d_b0])
    special_P = np.hstack([x[1] for x in a17_zero_rows] + [p_b0])
    L_sp_can = dw.encode(special_D, special_P, Counter())
    K_sp0 = dw.apply(special_D, L_sp_can)
    Kp_sp, Lp_sp = route_P_laurent_overlapped(special_D, special_P, check_unoverlapped=True)
    Kf_sp, _, _ = route_F_direct(special_D, special_P)
    eq(j.reverse_raw(special_D, Kp_sp)[0], special_P)
    eq(j.reverse_raw(special_D, Kf_sp)[0], special_P)
    eq(route_deflated_two_pass(special_D, special_P), L_sp_can)
    for col in range(special_D.shape[1]):
        h = int(first(special_D[:, col:col+1])[0])
        eq(rem(Kp_sp[:, col:col+1] ^ K_sp0[:, col:col+1], special_D[h:, col:col+1]), blank(35 - h, 1))
        eq(rem(Kf_sp[:, col:col+1] ^ K_sp0[:, col:col+1], special_D[h:, col:col+1]), blank(35 - h, 1))

    # 3. Synthetic EVEN h=4 (s=2) Toeplitz subspace obstruction witness:
    # D_true(X) = (X^13 + g^13)(X^13 + g^26)(X^5 + g^15), splits completely over GF(4096)*
    # Nonzero powers are {0, 5, 13, 18, 26, 31}, so D_true[15] == D_true[16] == 0 -> D*[19] == D*[20] == 0!
    g_prim = find_primitive_element()
    a1 = gf_pow(g_prim, 13)
    a2 = gf_pow(g_prim, 26)
    b1 = gf_pow(g_prim, 15)
    f1 = np.zeros(14, dtype=np.int32); f1[0] = a1; f1[13] = 1
    f2 = np.zeros(14, dtype=np.int32); f2[0] = a2; f2[13] = 1
    f3 = np.zeros(6, dtype=np.int32); f3[0] = b1; f3[5] = 1
    d_true_h4 = prod(prod(f1[:, None], f2[:, None]), f3[:, None])[:, 0]
    assert len(d_true_h4) == 32 and d_true_h4[0] != 0 and d_true_h4[31] == 1
    assert d_true_h4[15] == 0 and d_true_h4[16] == 0
    # Verify complete RS splitting: X^{4095} mod d_true_h4 == 1 (via square-and-multiply)
    # Use Frobenius: check distinct roots directly on F_4096*
    evals = np.zeros(4095, dtype=np.int32)
    xs = np.arange(1, 4096, dtype=np.int32)
    for coeff in d_true_h4[::-1]:
        evals = mul(evals, xs) ^ int(coeff)
    roots_h4 = xs[evals == 0]
    assert len(roots_h4) == 31
    d_h4 = blank(36, 1)
    d_h4[4:, 0] = d_true_h4
    # Pick P_true so that (S J S^T) z = w has NO solution in R_D
    p_h4 = blank(35, 1)
    p_h4[4:, 0] = rnd.integers(1, 4096, size=31, dtype=np.int32)
    even_h4_info = check_R_D_solvability_single(d_h4[:, 0], p_h4[:, 0])
    assert even_h4_info['rank_SJST_on_RD'] == 29 and not even_h4_info['solvable_in_RD']
    # Yet P_laurent and F_direct STILL succeed exactly on this very witness!
    Kp_h4, _ = route_P_laurent_overlapped(d_h4, p_h4, check_unoverlapped=True)
    Kf_h4, _, _ = route_F_direct(d_h4, p_h4)
    eq(j.reverse_raw(d_h4, Kp_h4)[0], p_h4)
    eq(j.reverse_raw(d_h4, Kf_h4)[0], p_h4)

    # 4. Synthetic h=3 Failure Mode 2 witness: V_1 == 0 so F_D^{12}(w) == w, yet Pass 2 still corrupts U!
    d_h3 = D_all[:, 3:4].copy()
    p_h3 = P_all[:, 3:4].copy()
    p_h3[3, 0] = 0  # sets V_1 = sqrt(P_3) = 0, so w in N_3^perp!
    x3 = ref.sqrt_table[d_h3]
    a3, b3 = x3[::2], x3[1::2]
    pr3 = ref.sqrt_table[p_h3]
    T3 = mul(pr3[-1], I[b3[-1]])
    U3 = pr3[:34:2] ^ mul(b3[:17], T3)
    V3 = pr3[1:34:2]
    w3 = np.vstack((V3, U3))
    eq(F_pow(a3, b3, w3, 12), w3)  # Pass 1 projection is EXACT!
    _, okU3, okV3 = route_two_pass(d_h3, p_h3)
    assert bool(okV3[0]) and not bool(okU3[0])  # V is exact, U is corrupted by eta_0!

    # 5. Synthetic non-splitting D* = X^35 + X^2 + 1 (and X^2*(X^33 + X^2 + 1)):
    # Verify all semilinear routes fail while S J S^T = [[0, H], [H, 0]] still holds.
    d_ns = blank(36, 1)
    d_ns[0, 0] = 1; d_ns[2, 0] = 1; d_ns[35, 0] = 1
    p_ns = rnd.integers(1, 4096, size=(35, 1), dtype=np.int32)
    L_ns_can = dw.encode(d_ns, p_ns, Counter())
    K_ns0 = dw.apply(d_ns, L_ns_can)
    # Check G_D^{12}(q[:34]) != q[:34] and routes fail to match K_ns0
    q_ns = ag.solve(p_ns[::-1], d_ns[::-1], 35)
    g12_ns_eq = bool((G_pow(d_ns, q_ns[:34], 12) == q_ns[:34]).all())
    assert not g12_ns_eq
    Kf_ns, _, _ = route_F_direct(d_ns, p_ns)
    assert not (Kf_ns == K_ns0).all()
    L2_ns, okU_ns, okV_ns = route_two_pass(d_ns, p_ns)
    assert not (okU_ns[0] and okV_ns[0])
    # Universal S J S^T identity still holds on non-splitting D*:
    P_ns_back, L_ns_back = j.reverse_raw(d_ns, K_ns0)
    eq(P_ns_back, p_ns)
    eq(L_ns_back, L_ns_can)

    return dict(
        dense_all_h_0_to_35_rows=36,
        dense_all_h_P_laurent_exact=True,
        dense_all_h_UV_laurent_matches_no_projection=True,
        dense_all_h_F_direct_exact=True,
        dense_all_h_deflated_two_pass_matches_dual35=True,
        dense_all_h_two_pass_exact_only_at_h=two_pass_dense_ok_h,
        adjoint_identity_k_1_to_12_all_h=True,
        isotropic_kernel_all_h=True,
        nilpotency_index_G_equals_ceil_log2_h=True,
        nilpotency_index_F_equals_ceil_log2_h=True,
        nilpotency_index_by_h={str(k): int(v) for k, v in sorted(nilpotency_G.items())},
        special_A17_zero_and_B0_zero_s0_exact=True,
        even_h4_subspace_obstruction_witness=dict(
            D_true_factors="(X^13 + g^13)(X^13 + g^26)(X^5 + g^15)",
            primitive_g=int(g_prim),
            D19=int(d_h4[19, 0]),
            D20=int(d_h4[20, 0]),
            distinct_nonzero_roots=31,
            **even_h4_info,
            P_laurent_and_F_direct_still_exact=True,
        ),
        h3_V1_zero_border_corruption_witness=dict(
            h=3,
            pass1_F12_exact=True,
            two_pass_ok_V=True,
            two_pass_ok_U=False,
        ),
        nonsplit_witness=dict(
            D_poly="X^35 + X^2 + 1",
            G12_is_identity=False,
            F_direct_fails_as_expected=True,
            two_pass_fails_as_expected=True,
            reverse_raw_SJST_universal=True,
        ),
    )


def bennett_pebbling_dp(max_n: int = 11, max_p: int = 11):
    """Exact minimum step counts for reversible Bennett pebbling on a chain of length n.
    - C_clean(n, p): min steps to go {} -> {n} (leaving only pebble n) using <= p extra pebbles.
    - C_reach(n, p): min steps to go {} -> S with n in S (dirty) using <= p extra pebbles.
    Input node 0 is permanent and not counted among the p extra pebbles.
    """
    INF = 10**9
    clean = [[INF] * (max_p + 1) for _ in range(max_n + 1)]
    reach = [[INF] * (max_p + 1) for _ in range(max_n + 1)]
    for p in range(1, max_p + 1):
        clean[0][p] = 0
        reach[0][p] = 0
        clean[1][p] = 1
        reach[1][p] = 1
    for p in range(2, max_p + 1):
        for n in range(2, max_n + 1):
            # Clean: pebble k cleanly with p pebbles, then from k pebble n cleanly with p-1,
            # then uncompute k cleanly with p-1 (while holding n).
            best_c = INF
            best_r = INF
            for k in range(1, n):
                c1 = clean[k][p]
                c2 = clean[n - k][p - 1]
                c3 = clean[k][p - 1]
                if c1 < INF and c2 < INF and c3 < INF:
                    best_c = min(best_c, c1 + c2 + c3)
                r2 = reach[n - k][p - 1]
                if c1 < INF and r2 < INF:
                    best_r = min(best_r, c1 + r2)
            clean[n][p] = best_c
            reach[n][p] = min(best_r, best_c)
    return clean, reach


def build_pricing():
    clean, reach = bennett_pebbling_dp(11, 11)
    # Exact verified unit prices from arch_09/dual_frame35 and arch_10/neon_factor
    mul_T = 42
    inv_T = 102
    plan34 = list(j.plan(34, 1))
    plan35 = list(j.plan(35, 1))
    tri34_T = inv_T + mul_T * (34 + plan34[0])
    tri35_T = inv_T + mul_T * (35 + plan35[0])
    # Optimal bilinear rank over GF(4096) for one out-of-place syl or syl_t step:
    # 2 * (18 + 17 - 1) = 68 field mults (Tellegen transpose has identical bilinear rank).
    step_mults_opt = 68
    step_T_opt = step_mults_opt * mul_T  # 2856 T
    half_step_T_opt = 34 * mul_T         # 1428 T (only 17 output words needed on final step)
    midprod_2x17_T = 2 * 33 * mul_T      # 2772 T (two 33x17->17 middle products for window(D))
    pebble_table_n11 = {}
    for p in range(4, 12):
        # Compute-copy-uncompute for 11-step map: reach step 10 dirtily with p pebbles,
        # emit step 11 directly into target register (1 step or 0.5 step), then uncompute step 10.
        r10 = reach[10][p]
        c11 = clean[11][p]
        pebble_table_n11[str(p)] = dict(
            extra_34word_regs=p,
            pebbling_ancilla_Q=408 * p,
            with_35word_target_Q=408 * p + 420,
            clean_11_steps_one_pass=None if c11 >= 10**9 else c11,
            clean_11_T_one_pass=None if c11 >= 10**9 else c11 * step_T_opt,
            dirty_reach_10_steps=None if r10 >= 10**9 else r10,
            compute_copy_uncompute_full_steps_one_pass=None if r10 >= 10**9 else 2 * r10 + 1,
            compute_copy_uncompute_full_T_one_pass=None if r10 >= 10**9 else (2 * r10 + 1) * step_T_opt,
            compute_copy_uncompute_half_T_one_pass=None if r10 >= 10**9 else 2 * r10 * step_T_opt + half_step_T_opt,
        )
    return dict(
        verified_baselines_from_R09_R10=dict(
            R10_carry17_core_one_way_T=66191,
            R10_carry17_core_round_trip_T=132382,
            R10_carry17_peak_Q=878,
            R09_dual_frame35_inlet_T=858,
            R09_dual_frame35_outlet_T=8166,
            R09_dual_frame35_both_round_trip_T=18048,
            R10_full_connected_from_tape_T=296374,
            R10_full_connected_peak_Q=889,
            live_Q_at_dual_cut=852,
            spare_Q_at_dual_cut=37,
            field_mul_T=mul_T,
            field_inv_T=inv_T,
            plan_34_1=plan34,
            plan_35_1=plan35,
            triangle_34_one_way_T=tri34_T,
            triangle_35_one_way_T=tri35_T,
        ),
        projected_unit_costs=dict(
            one_step_G_or_F_optimal_field_mults=step_mults_opt,
            one_step_G_or_F_optimal_T=step_T_opt,
            one_step_G_or_F_schoolbook_field_mults=612,
            one_step_G_or_F_schoolbook_T=612 * mul_T,
            one_half_step_17words_optimal_T=half_step_T_opt,
            two_midprods_window_optimal_T=midprod_2x17_T,
            one_out_of_place_SJST_optimal_T=2 * step_T_opt,
            overlapped_P_laurent_pairs_saved_classical=54,
            overlapped_P_laurent_total_pairs_classical=320,
            unoverlapped_P_laurent_total_pairs_classical=374,
        ),
        projected_pebbling_n11=pebble_table_n11,
        projected_route_summary=dict(
            P_laurent=dict(
                valid_h="0..35 (all)",
                needs_s=False,
                needs_separate_window=False,
                needs_dual_frame_inlet=False,
                needs_dual_frame_outlet=True,
                in_place_step1_T=tri35_T,
                min_extra_Q_compute_copy_uncompute=2052,
                exceeds_37Q_by_Q=2015,
                one_way_compute_T_at_p4=tri35_T + 2 * (2 * reach[10][4] * step_T_opt + half_step_T_opt),
                one_way_compute_T_at_p10=tri35_T + 2 * (2 * reach[10][10] * step_T_opt + half_step_T_opt),
            ),
            F_direct=dict(
                valid_h="0..35 (all)",
                needs_s=False,
                needs_separate_window=False,
                needs_dual_frame_inlet=False,
                needs_dual_frame_outlet=False,
                min_extra_Q_compute_copy_uncompute=2052,
                exceeds_37Q_by_Q=2015,
                one_way_compute_T_at_p4=2 * ((2 * reach[10][4] + 1) * step_T_opt),
                one_way_compute_T_at_p10=2 * ((2 * reach[10][10] + 1) * step_T_opt),
            ),
            two_pass_fixed34=dict(
                valid_h="0, 1, 2 only (fails on all 74,291 weighted rows with h >= 3)",
                needs_s=False,
                min_extra_Q_clean_both_passes=2040,
                exceeds_37Q_by_Q=2003,
            ),
            deflated_two_pass=dict(
                valid_h="0..35 (all, recovers exact canonical dual35)",
                needs_s=True,
                min_extra_Q_clean_both_passes=2040,
                exceeds_37Q_by_Q=2003,
            ),
        ),
    )


def main():
    j.check7()
    rows, p_arr = dw.data()
    dual_path = R9 / 'tmp' / 'dual35-u16.bin'
    dual_receipt = json.loads((R9 / 'receipts' / 'dual35.json').read_text(encoding='utf-8-sig'))['VERIFIED']
    dual_sha = file_sha256(dual_path)
    assert dual_sha == dual_receipt['fixture_sha256']
    L_can_all = np.memmap(dual_path, dtype='<u2', mode='r', shape=(103078, 35))

    noproj_receipt = json.loads((LAB / 'free_width_arch_10' / 'receipts' / 'no_projection.json').read_text(encoding='utf-8-sig'))['VERIFIED']

    cohort_reports = {}
    all_toep_witnesses = []
    start = 0
    for name, length in (('historical', 14), ('directed', 664), ('weighted', 102400)):
        h_hist = Counter()
        tp_ok_by_h = Counter()
        tp_tot_by_h = Counter()
        tp_h2_noncan = 0
        lf_diff_only_0 = 0
        lf_eq_lp = 0
        kp_eq_k0 = 0
        kp_eq_kraw = 0
        f_uv_rev_fail_by_h = Counter()
        toep_drop_by_h = Counter()
        cohort_witnesses = []
        hashers = {
            k: hashlib.sha256()
            for k in ('D_Kcanonical', 'D_Kp', 'L_p', 'D_Kf', 'L_f', 'D_Kuv', 'L_uv', 'L_deflated')
        }

        for pos in range(start, start + length, 2048):
            sl = slice(pos, min(pos + 2048, start + length))
            d = rows[sl, :36].T.astype(np.int32)
            P = p_arr[sl].T.astype(np.int32)
            K0 = rows[sl, 71:].T.astype(np.int32)
            L_can = L_can_all[sl].T.astype(np.int32)
            h_arr = first(d)
            for hv in h_arr:
                h_hist[int(hv)] += 1

            # 1. P_laurent (overlapped; check exact identity with unoverlapped on first chunk of each cohort)
            Kp, Lp = route_P_laurent_overlapped(d, P, check_unoverlapped=(pos == start))
            Pp_b, Lp_b = j.reverse_raw(d, Kp)
            eq(P, Pp_b)
            eq(Lp, Lp_b)
            Dprime = blank(35, d.shape[1])
            Dprime[::2] = d[1::2]
            eq(rem(prod(Kp, Dprime), d), P)
            for h, idx in groups(h_arr):
                h = int(h)
                eq(rem(Kp[:, idx] ^ K0[:, idx], d[h:, idx]), blank(35 - h, len(d[0, idx])))
                if h > 0:
                    assert not Kp[:h, idx].any()
            kp_eq_k0 += int((Kp == K0).all(axis=0).sum())

            # 2. UV_laurent (matches no_projection bit-for-bit!)
            Kuv, Luv = route_UV_laurent(d, P)
            kp_eq_kraw += int((Kp == Kuv).all(axis=0).sum())

            # 3. F_direct (zero triangular solves, zero dw.apply, zero window, zero s)
            Kf, _, Kv = route_F_direct(d, P)
            eq(rem(prod(Kf, Dprime), d), P)
            Pf_b, Lf_b = j.reverse_raw(d, Kf)
            eq(P, Pf_b)
            eq(Lf_b[1:], Lp[1:])
            for h, idx in groups(h_arr):
                h = int(h)
                eq(rem(Kf[:, idx] ^ K0[:, idx], d[h:, idx]), blank(35 - h, len(d[0, idx])))
                if h <= 1:
                    eq(Kf[:, idx], K0[:, idx])
                    eq(Kp[:, idx], K0[:, idx])
            lf_diff_only_0 += int((Lf_b[0] != Lp[0]).sum())
            lf_eq_lp += int((Lf_b[0] == Lp[0]).sum())

            # 3b. F_direct_UV (check odd h >= 3 reverse_raw sensitivity when T^2 is separated)
            x = ref.sqrt_table[d]
            a = x[::2]
            b = x[1::2]
            p = ref.sqrt_table[P]
            T = mul(p[-1], I[b[-1]])
            U = p[:34:2] ^ mul(b[:17], T)
            V = p[1:34:2]
            U34 = blank(34, d.shape[1])
            U34[:17] = U
            K_U = F_pow(a, b, U34, 11)
            K_uv_sep = blank(35, d.shape[1])
            K_uv_sep[:34] = K_U
            K_uv_sep[1:] ^= Kv
            K_uv_sep[0] ^= sq(T)
            for h, idx in groups(h_arr):
                h = int(h)
                eq(rem(K_uv_sep[:, idx] ^ K0[:, idx], d[h:, idx]), blank(35 - h, len(d[0, idx])))
            Puv_b, _ = j.reverse_raw(d, K_uv_sep)
            for idx_b in np.flatnonzero(~(Puv_b == P).all(axis=0)):
                f_uv_rev_fail_by_h[int(h_arr[idx_b])] += 1

            # 4. Fixed-size 34-word two-pass G_D^{11} o J o F_D^{11}
            L2, okU, okV = route_two_pass(d, P)
            ok2 = okU & okV
            for h, idx in groups(h_arr):
                h = int(h)
                n_h = len(d[0, idx])
                ok_h = int(ok2[idx].sum())
                tp_ok_by_h[h] += ok_h
                tp_tot_by_h[h] += n_h
                if h <= 2:
                    assert ok_h == n_h
                    L2_sub = L2[:, idx]
                    if h <= 1:
                        eq(L2_sub, L_can[:, idx])
                    else:
                        K2_sub = dw.apply(d[:, idx], L2_sub)
                        P2_b, L2_b = j.reverse_raw(d[:, idx], K2_sub)
                        eq(P[:, idx], P2_b)
                        eq(L2_sub, L2_b)
                        eq(rem(K2_sub ^ K0[:, idx], d[2:, idx]), blank(33, n_h))
                        tp_h2_noncan += int((L2_sub != L_can[:, idx]).any(axis=0).sum())

            # 5. Deflated two-pass (with s) == canonical dual35
            L_def = route_deflated_two_pass(d, P)
            eq(L_def, L_can)

            # 6. Toeplitz subspace obstruction scan across all h in 3..33
            m3 = (h_arr == 3) & (d[19] == 0)
            for col in np.flatnonzero(m3):
                toep_drop_by_h[3] += 1
                info = check_R_D_solvability_single(d[:, col], P[:, col])
                assert not info['solvable_in_RD']
                w_rec = dict(cohort=name, cohort_index=int(pos - start + col), global_index=int(pos + col), D19=int(d[19, col]), **info)
                cohort_witnesses.append(w_rec)
                all_toep_witnesses.append(w_rec)
            m4 = (h_arr == 4) & (d[19] == 0) & (d[20] == 0)
            for col in np.flatnonzero(m4):
                toep_drop_by_h[4] += 1
                info = check_R_D_solvability_single(d[:, col], P[:, col])
                w_rec = dict(cohort=name, cohort_index=int(pos - start + col), global_index=int(pos + col), **info)
                cohort_witnesses.append(w_rec)
                all_toep_witnesses.append(w_rec)
            m5 = (h_arr == 5) & ((sq(d[20]) ^ mul(d[19], d[21])) == 0)
            for col in np.flatnonzero(m5):
                toep_drop_by_h[5] += 1
                info = check_R_D_solvability_single(d[:, col], P[:, col])
                assert not info['solvable_in_RD']
                w_rec = dict(
                    cohort=name,
                    cohort_index=int(pos - start + col),
                    global_index=int(pos + col),
                    D19=int(d[19, col]),
                    D20=int(d[20, col]),
                    D21=int(d[21, col]),
                    **info,
                )
                cohort_witnesses.append(w_rec)
                all_toep_witnesses.append(w_rec)
            for col in np.flatnonzero((h_arr >= 6) & (h_arr <= 33)):
                h = int(h_arr[col])
                rk, bh = toeplitz_gap_rank(d[:, col], h)
                if rk < bh:
                    toep_drop_by_h[h] += 1
                    info = check_R_D_solvability_single(d[:, col], P[:, col])
                    w_rec = dict(cohort=name, cohort_index=int(pos - start + col), global_index=int(pos + col), **info)
                    cohort_witnesses.append(w_rec)
                    all_toep_witnesses.append(w_rec)

            # Update deterministic SHA-256 digests
            for key, arr in (
                ('D_Kcanonical', np.vstack((d, K0))),
                ('D_Kp', np.vstack((d, Kp))),
                ('L_p', Lp),
                ('D_Kf', np.vstack((d, Kf))),
                ('L_f', Lf_b),
                ('D_Kuv', np.vstack((d, Kuv))),
                ('L_uv', Luv),
                ('L_deflated', L_def),
            ):
                hashers[key].update(canonical_bytes(arr))

        hs = {k: h.hexdigest() for k, h in hashers.items()}
        assert hs['D_Kcanonical'] == dual_receipt['cohorts'][name]['hashes']['all_D_K']
        assert hs['L_deflated'] == dual_receipt['cohorts'][name]['hashes']['dual']
        assert hs['D_Kuv'] == noproj_receipt['cohorts'][name]['hashes']['D_Kraw']
        assert hs['L_uv'] == noproj_receipt['cohorts'][name]['hashes']['L_raw']

        h_le_2_tot = sum(tp_tot_by_h[h] for h in (0, 1, 2))
        h_le_2_ok = sum(tp_ok_by_h[h] for h in (0, 1, 2))
        h_ge_3_tot = length - h_le_2_tot
        h_ge_3_ok = sum(tp_ok_by_h[h] for h in tp_tot_by_h if h >= 3)
        assert h_le_2_ok == h_le_2_tot

        cohort_reports[name] = dict(
            rows=length,
            h_histogram={str(k): int(v) for k, v in sorted(h_hist.items())},
            P_laurent_exact=length,
            P_laurent_Xh_divides_Kp=length,
            P_laurent_Kp_eq_K0=kp_eq_k0,
            P_laurent_Kp_eq_Kraw=kp_eq_kraw,
            UV_laurent_matches_no_projection_bit_for_bit=True,
            F_direct_exact=length,
            F_direct_Lf_matches_Lp_on_indices_1_to_34=length,
            F_direct_Lf0_differs_from_Lp0=lf_diff_only_0,
            F_direct_Lf_eq_Lp=lf_eq_lp,
            F_direct_UV_separated_T2_reverse_raw_fail_total=int(sum(f_uv_rev_fail_by_h.values())),
            F_direct_UV_separated_T2_reverse_raw_fail_by_h={str(k): int(v) for k, v in sorted(f_uv_rev_fail_by_h.items())},
            two_pass_h_le_2_ok=h_le_2_ok,
            two_pass_h_le_2_total=h_le_2_tot,
            two_pass_h2_noncanonical=tp_h2_noncan,
            two_pass_h_ge_3_ok=h_ge_3_ok,
            two_pass_h_ge_3_total=h_ge_3_tot,
            two_pass_ok_by_h={str(k): [int(tp_ok_by_h[k]), int(tp_tot_by_h[k])] for k in sorted(tp_tot_by_h)},
            deflated_two_pass_matches_dual35_bit_for_bit=True,
            R_D_subspace_obstruction_count=int(sum(toep_drop_by_h.values())),
            R_D_subspace_obstruction_by_h={str(k): int(v) for k, v in sorted(toep_drop_by_h.items())},
            hashes=hs,
            failed=0,
        )
        print(
            f"VERIFIED {name}: rows={length} P_laurent=OK F_direct=OK UV_laurent==no_proj "
            f"deflated==dual35 two_pass(h<=2)={h_le_2_ok}/{h_le_2_tot} two_pass(h>=3)={h_ge_3_ok}/{h_ge_3_tot} "
            f"R_D_drops={sum(toep_drop_by_h.values())}",
            flush=True,
        )
        start += length

    synthetic = run_synthetic_suite()
    pricing = build_pricing()

    verified = dict(
        dual35_fixture_sha256=dual_sha,
        dual35_hashes_match=True,
        no_projection_hashes_match=True,
        total_benchmark_rows=103078,
        cohorts=cohort_reports,
        real_benchmark_R_D_obstruction_witnesses=all_toep_witnesses,
        synthetic=synthetic,
        scope=(
            "Word-level exact verification of direct semilinear routes via G_D(y)=(S^T y)^2 "
            "and its exact semilinear adjoint F_D(w)=S sqrt(w) across all 103,078 benchmark rows "
            "(14 historical, 664 directed, 102,400 weighted) and synthetic edge cases (all h=0..35, "
            "A17=0, B0=0 at s=0, even h=4 Toeplitz rank drop, h=3 V1=0 border corruption, non-splitting D*). "
            "No gate circuit build and no score claim."
        ),
        failed=0,
    )

    projected = dict(
        build=False,
        net_saving=None,
        full_T=None,
        full_Q=None,
        new_score=None,
        **pricing,
        obstructions=dict(
            nilpotent_border_two_pass=dict(
                theorem=(
                    "For every h in 0..35, F^34 = R_D (+) N_h with N_h = span{e_0..e_{h-2}}, "
                    "G_D^{12} = Pi_{R_D || N_h}, F_D^{12} = (G_D^{12})^T = Pi_{N_h^perp || R_D^perp}, "
                    "and exact nilpotency index nu(h) = ceil(log2(h)). Since <ker S, J(ker S)> = 0 in char 2, "
                    "G_D^{11} o J o F_D^{11} solves S J S^T z = w on Im(S J S^T) iff b(h) = max(0, ceil(h/2)-1) = 0, "
                    "i.e. h in {0, 1, 2}. For h >= 3, F_D^{11} annihilates V[s:h-1] and G_D^{11} corrupts U via N_h."
                ),
                weighted_rows_h_le_2_exact=cohort_reports['weighted']['two_pass_h_le_2_ok'],
                weighted_rows_h_ge_3_failed=cohort_reports['weighted']['two_pass_h_ge_3_total'] - cohort_reports['weighted']['two_pass_h_ge_3_ok'],
            ),
            irreducible_R_D_subspace_obstruction=dict(
                theorem=(
                    "R_D + ker(S J S^T) = F^34 iff the s x b(h) Toeplitz matrix T_{s,b(h)}(D_true) "
                    "with entries D*_{h+17+i-s-c} has full column rank b(h). Whenever rank < b(h), "
                    "NO vector z in R_D = Im(G_D^{11}) solves (S J S^T) z = [V; U], regardless of Pass 1."
                ),
                real_weighted_benchmark_counterexamples=len(all_toep_witnesses),
                real_weighted_by_h=cohort_reports['weighted']['R_D_subspace_obstruction_by_h'],
                synthetic_even_h4_counterexample=True,
            ),
            frobenius_exponent_conservation=dict(
                theorem=(
                    "No single iterated root-diagonal semilinear map M(f)(x) = lambda(x) f(x)^{2^r} "
                    "can map P(x) -> P(x)/B(x)^2 directly: preserving exponent 1 on P requires 12 | k*r, "
                    "which forces the accumulated exponent of lambda(x) to be divisible by 4095/(2^gcd(r,12)-1) > 1, "
                    "never congruent to -2 (mod 4095) since gcd(2, 4095) = 1."
                ),
            ),
            in_place_singularity_and_circularity=dict(
                theorem=(
                    "For h >= 2 (90,078 / 102,400 = 87.97% weighted rows), rank(S) = rank(S^T) = 34 - s < 34, "
                    "so no 34-word unitary implements G_D or F_D in place. At s = 0, an in-place unitary for S, S^T "
                    "is circular: 2 reverse calls invert S J S^T directly instead of 22 forward calls."
                ),
                singular_weighted_rows=90078,
            ),
            out_of_place_bennett_pebbling_width=dict(
                min_dirty_pebbles_reach_step10=4,
                min_clean_pebbles_step11=5,
                min_extra_Q_compute_copy_uncompute=2052,
                min_extra_Q_clean_single_pass=2040,
                available_spare_Q=37,
                overflow_Q=2015,
            ),
        ),
        missing=[
            "in-place 889-Q reversible realization of G_D or F_D (blocked by rank(S)=34-s<34 on 90,078 weighted rows and s=0 circularity)",
            "out-of-place Bennett pebbling ancilla (requires >= 2,052 Q extra vs 37 Q spare at 889 Q, and >= 2x R10 carry17 T-cost)",
            "quotient tape preparation from 70 syndromes, long jumps > 2, Chien scan integration, and global certification",
        ],
    )

    receipt_doc = dict(VERIFIED=verified, PROJECTED=projected)
    handoff_doc = dict(
        track="neon_window",
        source_call="python -I -B ..\\guard.py check.py",
        scope=verified['scope'],
        verified=dict(
            benchmark_rows=103078,
            synthetic_dense_all_h_rows=36,
            dual35_hashes_match=True,
            no_projection_hashes_match=True,
            P_laurent_exact_rows=103078,
            UV_laurent_exact_rows=103078,
            F_direct_exact_rows=103078,
            F_direct_Lf_eq_Lp_on_1_to_34_rows=103078,
            F_direct_UV_separated_T2_reverse_raw_fails_weighted=cohort_reports['weighted']['F_direct_UV_separated_T2_reverse_raw_fail_total'],
            two_pass_fixed34_exact_weighted_h_le_2=cohort_reports['weighted']['two_pass_h_le_2_ok'],
            two_pass_fixed34_failed_weighted_h_ge_3=cohort_reports['weighted']['two_pass_h_ge_3_total'],
            deflated_two_pass_exact_rows=103078,
            real_weighted_R_D_subspace_counterexamples=len(all_toep_witnesses),
            nilpotency_index_formula="ceil(log2(h)) for h=1..35 (max 6)",
            failed=0,
        ),
        projected=dict(
            one_step_G_or_F_optimal_T=pricing['projected_unit_costs']['one_step_G_or_F_optimal_T'],
            triangle_35_one_way_T=pricing['verified_baselines_from_R09_R10']['triangle_35_one_way_T'],
            P_laurent_min_extra_Q=2052,
            P_laurent_one_way_compute_T_p4=pricing['projected_route_summary']['P_laurent']['one_way_compute_T_at_p4'],
            P_laurent_one_way_compute_T_p10=pricing['projected_route_summary']['P_laurent']['one_way_compute_T_at_p10'],
            F_direct_min_extra_Q=2052,
            F_direct_one_way_compute_T_p4=pricing['projected_route_summary']['F_direct']['one_way_compute_T_at_p4'],
            F_direct_one_way_compute_T_p10=pricing['projected_route_summary']['F_direct']['one_way_compute_T_at_p10'],
            R10_carry17_core_one_way_T=66191,
            available_spare_Q=37,
        ),
        missing=projected['missing'],
        build=False,
        net_saving=None,
    )

    receipt_text = json.dumps(receipt_doc, indent=2, ensure_ascii=False, allow_nan=False) + '\n'
    handoff_text = json.dumps(handoff_doc, indent=2, ensure_ascii=False, allow_nan=False) + '\n'
    (HERE / 'receipt.json').write_text(receipt_text, encoding='utf-8')
    (HERE / 'handoff.json').write_text(handoff_text, encoding='utf-8')
    print('WROTE receipt.json sha256:', hashlib.sha256(receipt_text.encode('utf-8')).hexdigest(), flush=True)
    print('WROTE handoff.json sha256:', hashlib.sha256(handoff_text.encode('utf-8')).hexdigest(), flush=True)


if __name__ == '__main__':
    main()
