# SPDX-License-Identifier: Apache-2.0
# Upstream credits: imports shared GF(4096) primitives, data loaders, TestSim gate
# simulator, and triangular Toeplitz primitive from ../chair/{core,direct,pivot,chart,euclid17}.py
# (Apache-2.0, council 01/08 shared read-only chair library).
"""35-dimensional payload chart investigation (neon_gram):
1. Verified zero-ancilla Horner-Bezoutian chart J_tilde = J * (1 (+) E (+) E):
   eliminates series_in/series_out (h = B/A) completely and decouples H(F) into
   1 (+) [[0, B17], [B17, 0]] where B17 = J_flip * Bez(A, B) * J_flip.
   Exact gate-level circuit both ways at 26,544 T, Q = 840, 0 HMR (-5,040 T vs chart.py).
2. Quantitative verification and concrete obstructions for:
   - Direct 35-dim continuant basis W = J * (1 (+) U (+) U) (orthogonal polynomials),
   - Christoffel-Darboux / Bezoutian kernel H(F)^-1 = B(L, M) and disjoint-point Cauchy chart,
   - Structured orthogonal wavelet factorization C_M (M = 2k+1) and Pade-banded family J_E.
The middle 17x17 Bezoutian/Hankel solve is strictly a word reference here (never credited as gates).
"""
from pathlib import Path
import sys, json, hashlib, collections
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "chair"))

from core import M, mul, S, I, sq, read, sha, data, degree, prod, plus, lift, R0, COST, FRONT, S3 as S3_OLD, limits, score
from direct import divide_one, psum
from pivot import TestSim, xorprod
from chart import triangular, sqrt_words, setwords, equal, plan, raw as chart_raw
from euclid17 import visit as euclid17_visit


def bez_word_reference(D, m):
    """Exact classical word reference in the Horner-Bezoutian chart J_tilde.
    Given monic D (36 x N) and low syndromes m (35 x N):
      L = sqrt(D) = B(X) + t*A(X), mu = sqrt(m).
      r_bez = J_tilde^T * mu = (mu_0, p1_rev, p0_tilde_rev).
      Solve two 17x17 Bezoutian systems B17 * v = r via euclid17.visit (word reference only!).
      y_bez = (mu_0, f0_rev, f1_rev), w = J_tilde * y_bez = sqrt(K_raw).
    """
    L = S[D]
    mu = S[m]
    n = D.shape[1]
    a = L[1::2]   # deg 17 monic, shape (18, n)
    b0 = L[::2]   # deg <= 17, shape (18, n)
    gamma = b0[-1]
    b = (b0 ^ mul(a, gamma))[:-1]  # shape (17, n)

    # r_bez = J_tilde^T * mu
    L_rev = L[2:35][::-1]  # L[34], L[33], ..., L[2] (33 rows)
    r_bez = mu.copy()
    for i in range(1, 35):
        # u[i-1] = sum_{s=0}^{i-1} L[35-s] * mu[i-s]
        if i > 1:
            r_bez[i] ^= psum(mul(L_rev[:i - 1], mu[1:i][::-1]))
    # Add b0[17-k] * mu[0] to odd rows 2k+1 (k=0..16)
    b_rev = b0[1:][::-1]  # b0[17], ..., b0[1] (17 rows)
    r_bez[1::2] ^= mul(b_rev, mu[0])

    # Extract polynomial RHS (p0_tilde, p1) in ascending degree order for euclid17.visit
    p1 = r_bez[1::2][::-1]
    p0_tilde = r_bez[2::2][::-1]
    rhs_poly = np.array([p0_tilde, p1])

    counts = collections.Counter()
    jumps = np.zeros(n, np.int32)
    f = euclid17_visit(a, b, rhs_poly, counts, jumps, rev=False)
    # Reverse check in word reference
    rhs_back = euclid17_visit(a, b, f, collections.Counter(), None, rev=True)
    assert np.array_equal(rhs_back, rhs_poly)

    # Assemble y_bez = (mu_0, f0_rev, f1_rev) interleaved
    y_bez = np.empty_like(mu)
    y_bez[0] = mu[0]
    y_bez[1::2] = f[0][::-1]
    y_bez[2::2] = f[1][::-1]

    # w = J_tilde * y_bez
    w = y_bez.copy()
    w[0] ^= psum(mul(b_rev, y_bez[1::2]))
    for i in range(1, 34):
        tail = y_bez[i + 1:]
        w[i] ^= psum(mul(L_rev[:len(tail)], tail))
    return r_bez, y_bez, w, counts, jumps


def test_jtilde_gates(D, m, r_bez, y_bez, w):
    """Exact reversible gate-level test of J_tilde^T, J_tilde, J_tilde^-1, J_tilde^-T.
    Zero extra qubits (Q = 840), zero HMR, read-only on D.
    The middle B17 solve is a non-circuit word boundary (only rhs[1:] changes).
    """
    sim = TestSim(np.vstack([D[:35], m]), 0, 840)
    q = [list(range(i * 12, (i + 1) * 12)) for i in range(70)]
    L_rev = q[2:35][::-1]     # L[34], L[33], ..., L[2] (33 words)
    b_rev = q[2:35:2][::-1]   # b0[17], b0[16], ..., b0[1] (17 words)
    rhs = q[35:]              # 35 payload words
    assert len(L_rev) == 33 and len(b_rev) == 17 and len(rhs) == 35

    initial = sim.v.copy()
    parts = collections.Counter()

    def charged(name, fn, *args):
        t0 = sim.t_count()
        fn(*args)
        parts[name] += sim.t_count() - t0

    def rank1_fwd():
        for br, dst in zip(b_rev, rhs[1::2], strict=True):
            xorprod(sim, br, rhs[0], dst)

    def rank1_adj():
        for br, src in zip(b_rev, rhs[1::2], strict=True):
            xorprod(sim, br, src, rhs[0])

    # Forward direction: (D, m) -> (D, K_raw)
    sqrt_words(sim, q)
    charged("mu_to_bez_tri", triangular, sim, L_rev, rhs[1:], 1, False)
    charged("mu_to_bez_r1", rank1_fwd)
    equal(sim, rhs, r_bez)

    # Non-circuit word boundary: B17 middle solve (only rhs[1:] changes; rhs[0] == mu_0 invariant)
    assert np.array_equal(y_bez[0], r_bez[0])
    setwords(sim, rhs[1:], y_bez[1:])

    charged("bez_to_scan_r1", rank1_adj)
    charged("bez_to_scan_tri", triangular, sim, L_rev, rhs[1:][::-1], 1, False)
    equal(sim, rhs, w)
    sqrt_words(sim, q, True)
    equal(sim, q[:35], D[:-1])
    equal(sim, rhs, sq(w))

    # Stand-in external linear phase on scan-ready data (same pattern as ../chair/chart.py)
    sample = 0
    for bit in range(420, 840, 11):
        sample ^= sim.v[bit]
        sim.z_ext(bit, sim.one)

    # Return direction: (D, K_raw) -> (D, m)
    sqrt_words(sim, q)
    charged("from_scan_tri", triangular, sim, L_rev, rhs[1:][::-1], 1, True)
    charged("from_scan_r1", rank1_adj)
    equal(sim, rhs, y_bez)

    # Non-circuit word boundary: B17 middle return
    setwords(sim, rhs[1:], r_bez[1:])

    charged("bez_to_mu_r1", rank1_fwd)
    charged("bez_to_mu_tri", triangular, sim, L_rev, rhs[1:], 1, True)
    sqrt_words(sim, q, True)

    assert sim.v == initial and sample == sim.phase
    sim.check_clean()
    assert sim.peak == 840 and sim.next_mid == 0 and sim.hmr_checked_lanes == 0
    return dict(
        subtotals=dict(parts),
        gates=dict(sim.ops),
        chart_T=sum(parts.values()),
        chart_Q=sim.peak,
        chart_HMR=sim.next_mid,
    )


def gf_matmul(A, B):
    """Exact small matrix multiplication over GF(4096)."""
    r, k = A.shape
    k2, c = B.shape
    assert k == k2
    out = np.zeros((r, c), dtype=np.int32)
    for j in range(k):
        out ^= mul(A[:, j:j + 1], B[j:j + 1, :])
    return out


def build_hankel_F(L_col):
    """Build exact 35x35 Hankel matrix H(F) for F(t) = L'(t)/L(t) on a single monic L (len 36)."""
    # L(t) * F(t) = L'(t) + O(t^-1); F(t) = sum_{k>=0} f_k t^{-1-k}, f_0 = 1.
    # For k >= 0: coeff of t^{34-k} in L(t)*F(t) equals L'_{34-k} (which is L[35-k] for even k, 0 for odd k).
    f = np.zeros(69, dtype=np.int32)
    for k in range(69):
        rhs = int(L_col[35 - k]) if (k <= 34 and k % 2 == 0) else 0
        acc = rhs
        lim = min(35, k)
        for j in range(1, lim + 1):
            acc ^= M.mul(int(L_col[35 - j]), int(f[k - j]))
        f[k] = acc
    H = np.zeros((35, 35), dtype=np.int32)
    for i in range(35):
        H[i, :] = f[i:i + 35]
    return H, f


def build_bezoutian_17(a_col, b0_col):
    """Build exact 17x17 reversed Bezoutian B17 = J_flip * Bez(A, B) * J_flip."""
    # Bez(A, B)(X, Y) = (A(X)B(Y) + A(Y)B(X)) / (X + Y), degree <= 16 in X, Y.
    bez = np.zeros((17, 17), dtype=np.int32)
    # (X^p Y^q + X^q Y^p)/(X+Y) for p > q is sum_{r=0}^{p-q-1} X^{p-1-r} Y^{q+r}
    for p in range(18):
        for q in range(p):
            coeff = M.mul(int(a_col[p]), int(b0_col[q])) ^ M.mul(int(a_col[q]), int(b0_col[p]))
            if coeff:
                for r in range(p - q):
                    bez[p - 1 - r, q + r] ^= coeff
    return bez[::-1, ::-1].copy()


def extended_euclid_1d(a_col, b_col):
    """Run exact scalar Euclidean algorithm on (A, B_tilde) for one instance.
    Returns list of states (a_k, b_k, P_k, R_k, q_k) where:
      P_k * B_tilde + R_k * A = b_k (with P_{-1}=0, P_0=1, R_{-1}=1, R_0=0)
      and P_k * A_prev + ... satisfying P_k * a_k + P_{k-1} * b_k = A (wait: verify exact invariant).
    """
    def trim(v):
        idx = np.flatnonzero(v)
        return v[:int(idx[-1]) + 1].copy() if len(idx) else np.zeros(0, dtype=np.int32)

    def pdiv(x, y):
        x = x.copy()
        my = len(y) - 1
        assert my >= 0 and y[my] != 0
        if len(x) <= my:
            return np.zeros(0, dtype=np.int32), trim(x)
        q = np.zeros(len(x) - my, dtype=np.int32)
        inv_lc = M.inv(int(y[my]))
        for i in range(len(x) - 1, my - 1, -1):
            if x[i]:
                c = M.mul(int(x[i]), inv_lc)
                q[i - my] = c
                for j in range(my + 1):
                    x[i - my + j] ^= M.mul(c, int(y[j]))
        return trim(q), trim(x)

    def pmul(x, y):
        if len(x) == 0 or len(y) == 0:
            return np.zeros(0, dtype=np.int32)
        out = np.zeros(len(x) + len(y) - 1, dtype=np.int32)
        for i, xi in enumerate(x):
            if xi:
                for j, yj in enumerate(y):
                    if yj:
                        out[i + j] ^= M.mul(int(xi), int(yj))
        return trim(out)

    def padd(x, y):
        n = max(len(x), len(y))
        out = np.zeros(n, dtype=np.int32)
        out[:len(x)] ^= x
        out[:len(y)] ^= y
        return trim(out)

    r_prev = trim(a_col)
    r_curr = trim(b_col)
    P_prev, P_curr = np.zeros(0, dtype=np.int32), np.array([1], dtype=np.int32)
    R_prev, R_curr = np.array([1], dtype=np.int32), np.zeros(0, dtype=np.int32)
    steps = [dict(k=0, deg_P=0, a=r_prev.copy(), b=r_curr.copy(), P_prev=P_prev.copy(),
                  P=P_curr.copy(), R_prev=R_prev.copy(), R=R_curr.copy(), q=None)]
    step = 0
    while len(r_curr) > 0:
        q, rem = pdiv(r_prev, r_curr)
        P_next = padd(P_prev, pmul(q, P_curr))
        R_next = padd(R_prev, pmul(q, R_curr))
        step += 1
        r_prev, r_curr = r_curr, rem
        P_prev, P_curr = P_curr, P_next
        R_prev, R_curr = R_curr, R_next
        steps.append(dict(k=step, deg_P=len(P_curr) - 1, a=r_prev.copy(), b=r_curr.copy(),
                          P_prev=P_prev.copy(), P=P_curr.copy(), R_prev=R_prev.copy(), R=R_curr.copy(), q=q))
    # Final state: r_prev is constant c != 0, and P_prev * B_tilde + R_prev * A = c (since r_curr == 0)
    assert len(r_prev) == 1 and r_prev[0] != 0
    return steps, pmul, padd


def verify_structural_identities(D_batch, m_batch, indices_meta):
    """Explicit 35x35 matrix verification of ALL FOUR payload chart identities on real instances
    (including all 14 historical witnesses and a trace-jump witness):
      1. Horner-Bezoutian chart: J_tilde = J * (1 (+) E (+) E), J_tilde^T H(F) J_tilde = 1 (+) [[0,B17],[B17,0]].
      2. Direct 35-dim continuant basis W = J * (1 (+) U (+) U): W^T H(F) W block-diagonal.
      3. Christoffel-Darboux / Bezoutian kernel: H(F)^-1 = B(L, M) with M = c^-1 u_17.
      4. Structured orthogonal wavelet C_M (M = 2k+1): C_M^T H(F) C_M = H(F)_M (+) [[0,H(G_k)],[H(G_k),0]],
         block-LU C_M = (I (+) R) * [[I, B], [0, I]], and Pade-banded J_E (k=8) bandwidth=17.
    """
    n = D_batch.shape[1]
    checked_jtilde = 0
    checked_W = 0
    checked_CD = 0
    checked_wavelet_cuts = 0
    checked_pade_banded = 0

    for col in range(n):
        L = S[D_batch[:, col]]
        a = L[1::2]
        b0 = L[::2]
        gamma = int(b0[17])
        b_tilde = (b0 ^ mul(a, gamma))[:17]

        H, _ = build_hankel_F(L)
        B17 = build_bezoutian_17(a, b0)

        # Build explicit J_tilde (35x35)
        J_tilde = np.eye(35, dtype=np.int32)
        for k in range(17):
            # col 2k+1: [L / t^{34-2k}]_+
            for m_idx in range(2 * k + 1):
                J_tilde[m_idx, 2 * k + 1] = int(L[35 - (2 * k + 1 - m_idx)])
            # col 2k+2: t * col 2k+1
            for m_idx in range(1, 2 * k + 2):
                J_tilde[m_idx, 2 * k + 2] = int(L[35 - (2 * k + 2 - m_idx)])

        # Build explicit J (chart.py) and E = T_up(A^rev)
        p_h = np.zeros(34, dtype=np.int32)
        p_h[:18] = b0[::-1]
        for i in range(1, 34):
            sz = min(17, i)
            acc = int(p_h[i])
            for s_idx in range(1, sz + 1):
                acc ^= M.mul(int(a[17 - s_idx]), int(p_h[i - s_idx]))
            p_h[i] = acc

        J = np.eye(35, dtype=np.int32)
        for j in range(34):
            for k_idx in range((j // 2) + 1):
                J[j - 2 * k_idx, j + 1] = int(p_h[k_idx])

        E_blk = np.eye(35, dtype=np.int32)
        for k in range(17):
            for r in range(k):
                val = int(a[17 - (k - r)])
                E_blk[2 * r + 1, 2 * k + 1] = val
                E_blk[2 * r + 2, 2 * k + 2] = val

        # 1. Verify J_tilde == J @ E_blk and congruence to 1 (+) [[0, B17], [B17, 0]]
        assert np.array_equal(gf_matmul(J, E_blk), J_tilde)
        G_tilde = gf_matmul(J_tilde.T, gf_matmul(H, J_tilde))
        G_exp = np.zeros((35, 35), dtype=np.int32)
        G_exp[0, 0] = 1
        G_exp[1::2, 2::2] = B17
        G_exp[2::2, 1::2] = B17
        assert np.array_equal(G_tilde, G_exp)
        checked_jtilde += 1

        # Extended Euclid on (A, B_tilde)
        steps, pmul, padd = extended_euclid_1d(a, b_tilde)

        # 2. Verify W = J * (1 (+) U (+) U) block-diagonalizes H(F)
        # Build continuant basis U of size 17x17 (handling jump steps of degree d >= 1)
        U17 = np.zeros((17, 17), dtype=np.int32)
        col_ptr = 0
        block_dims = []
        for st in steps[:-1]:
            if len(st['b']) == 0:
                break
            d_step = len(st['a']) - len(st['b'])
            P = st['P']
            for sh in range(d_step):
                U17[sh:sh + len(P), col_ptr] = P
                col_ptr += 1
            block_dims.append(d_step)
        assert col_ptr == 17
        U_blk = np.zeros((35, 35), dtype=np.int32)
        U_blk[0, 0] = 1
        U_blk[1::2, 1::2] = U17
        U_blk[2::2, 2::2] = U17
        W = gf_matmul(J, U_blk)
        GW = gf_matmul(W.T, gf_matmul(H, W))
        # Verify block-diagonal structure: only (0,0) and matched 2*d_step blocks are nonzero
        mask = np.zeros((35, 35), dtype=bool)
        mask[0, 0] = True
        pos = 1
        for d_step in block_dims:
            # Even/odd pairs within this block of size 2*d_step
            mask[pos:pos + 2 * d_step, pos:pos + 2 * d_step] = True
            pos += 2 * d_step
        assert pos == 35
        assert not np.any(GW[~mask])
        assert GW[0, 0] == 1
        checked_W += 1

        # 3. Verify Christoffel-Darboux / Bezoutian kernel H(F)^-1 == B(L, M)
        last = steps[-1]
        c_inv = M.inv(int(last['a'][0]))
        P_last = last['P_prev']  # P_last * b_tilde + R_last * a = c
        R_last = last['R_prev']
        # Since b_tilde = b0 + gamma * a: P_last * b0 + (R_last + gamma * P_last) * a = c
        V_star = np.array([M.mul(int(v), c_inv) for v in P_last], dtype=np.int32)
        U_star_raw = padd(R_last, np.array([M.mul(gamma, int(v)) for v in P_last], dtype=np.int32))
        U_star = np.array([M.mul(int(v), c_inv) for v in U_star_raw], dtype=np.int32)
        # Verify U_star * A + V_star * B == 1
        bez_chk = padd(pmul(U_star, a), pmul(V_star, b0))
        assert len(bez_chk) == 1 and bez_chk[0] == 1
        # Form M(t) = U_star(t^2) + t * V_star(t^2), deg <= 33
        M_poly = np.zeros(35, dtype=np.int32)
        M_poly[0:2 * len(U_star):2] = U_star
        M_poly[1:2 * len(V_star):2] = V_star
        # Build Bezoutian B(L, M) (35x35)
        K35 = np.zeros((35, 35), dtype=np.int32)
        for p in range(36):
            for q in range(p):
                mp = int(M_poly[p]) if p < 35 else 0
                mq = int(M_poly[q]) if q < 35 else 0
                coeff = M.mul(int(L[p]), mq) ^ M.mul(int(L[q]), mp)
                if coeff:
                    for r in range(p - q):
                        K35[p - 1 - r, q + r] ^= coeff
        prod_HK = gf_matmul(H, K35)
        assert np.array_equal(prod_HK, np.eye(35, dtype=np.int32))
        checked_CD += 1

        # 4. Verify structured orthogonal wavelet C_M for every normal cut k in {0..16}
        # and Pade-banded J_E at k=8 when normal.
        if col < 5:  # All cuts on first 5 instances (includes normal + jump)
            for st in steps[:-1]:
                k_cut = st['deg_P']
                if k_cut == 0 or k_cut >= 17:
                    continue
                # Normal cut at k_cut iff deg(P_prev) == k_cut - 1 and deg(a) == 17 - k_cut
                if len(st['P_prev']) - 1 != k_cut - 1 or len(st['a']) - 1 != 17 - k_cut:
                    continue
                M_dim = 2 * k_cut + 1
                n2 = 35 - M_dim  # = 2*(17 - k_cut)
                r_dim = 17 - k_cut
                # Build u_{k+1}(t) = t*P_k(t^2) + R_tilde_k(t^2) and u_k(t) = t*P_{k-1}(t^2) + R_tilde_{k-1}(t^2)
                Pk, Rk = st['P'], st['R']
                Pk_m1, Rk_m1 = st['P_prev'], st['R_prev']
                Rtk = padd(Rk, np.array([M.mul(gamma, int(v)) for v in Pk], dtype=np.int32))
                Rtk_m1 = padd(Rk_m1, np.array([M.mul(gamma, int(v)) for v in Pk_m1], dtype=np.int32))
                u_hi = np.zeros(M_dim + 1, dtype=np.int32)
                u_hi[1:2 * len(Pk):2] = Pk
                u_hi[0:2 * len(Rtk):2] = Rtk
                u_lo = np.zeros(M_dim - 1, dtype=np.int32)
                u_lo[1:2 * len(Pk_m1):2] = Pk_m1
                u_lo[0:2 * len(Rtk_m1):2] = Rtk_m1
                # Compute Laurent series G_k(X) = b_k(X)/a_k(X) = sum_{s>=1} g_s X^{-s}
                ak = st['a']
                bk = st['b']
                inv_ak_lc = M.inv(int(ak[-1]))
                gk = np.zeros(2 * r_dim, dtype=np.int32)  # g_1 .. g_{2*r_dim}
                for s_idx in range(1, 2 * r_dim + 1):
                    # coeff of X^{r_dim - s_idx} in b_k
                    b_term = int(bk[r_dim - s_idx]) if (r_dim - s_idx >= 0 and r_dim - s_idx < len(bk)) else 0
                    acc = b_term
                    for j_idx in range(1, min(r_dim, s_idx - 1) + 1):
                        acc ^= M.mul(int(ak[r_dim - j_idx]), int(gk[s_idx - 1 - j_idx]))
                    gk[s_idx - 1] = M.mul(acc, inv_ak_lc)

                # Build C_M (35 x 35): first M_dim cols = I, next n2 cols = psi_j(t)
                CM = np.zeros((35, 35), dtype=np.int32)
                CM[:M_dim, :M_dim] = np.eye(M_dim, dtype=np.int32)
                for j in range(n2):
                    # t^j * u_hi
                    CM[j:j + len(u_hi), M_dim + j] ^= u_hi
                    # [t^j * G_k(t^2)]_+ * u_lo
                    for s_idx in range(1, (j // 2) + 1):
                        deg_shift = j - 2 * s_idx
                        g_val = int(gk[s_idx - 1])
                        if g_val:
                            for idx_u, u_val in enumerate(u_lo):
                                if u_val:
                                    CM[deg_shift + idx_u, M_dim + j] ^= M.mul(g_val, int(u_val))
                # Verify C_M^T H(F) C_M == H(F)_M (+) [[0, H(G_k)], [H(G_k), 0]]
                GC = gf_matmul(CM.T, gf_matmul(H, CM))
                # Top-left equals H[:M_dim, :M_dim]
                assert np.array_equal(GC[:M_dim, :M_dim], H[:M_dim, :M_dim])
                # Off-diagonal blocks are IDENTICALLY ZERO
                assert not np.any(GC[:M_dim, M_dim:]) and not np.any(GC[M_dim:, :M_dim])
                # Bottom-right is [[0, H(G_k)], [H(G_k), 0]] (interleaved even/odd)
                HR = GC[M_dim:, M_dim:]
                assert not np.any(HR[0::2, 0::2]) and not np.any(HR[1::2, 1::2])
                H_Gk = np.array([[gk[i + j] for j in range(r_dim)] for i in range(r_dim)], dtype=np.int32)
                assert np.array_equal(HR[0::2, 1::2], H_Gk) and np.array_equal(HR[1::2, 0::2], H_Gk)

                # Verify R = CM[M_dim:, M_dim:] is Toeplitz (constant along every superdiagonal)
                R_blk = CM[M_dim:, M_dim:]
                for d_off in range(n2):
                    diag_vals = [int(R_blk[i, i + d_off]) for i in range(n2 - d_off)]
                    assert len(set(diag_vals)) == 1
                checked_wavelet_cuts += 1

                # Verify Pade-banded J_E at k_cut == 8: superdiagonals 18..33 vanish!
                if k_cut == 8:
                    # Normalize P8 monic
                    inv_p8 = M.inv(int(Pk[-1]))
                    p8_monic = np.array([M.mul(int(v), inv_p8) for v in Pk], dtype=np.int32)
                    E8 = np.eye(35, dtype=np.int32)
                    for kk in range(17):
                        for rr in range(max(0, kk - 8), kk):
                            val = int(p8_monic[8 - (kk - rr)])
                            E8[2 * rr + 1, 2 * kk + 1] = val
                            E8[2 * rr + 2, 2 * kk + 2] = val
                    JE8 = gf_matmul(J, E8)
                    # Check bandwidth 17 on rows 1..34, cols 1..34
                    sub = JE8[1:, 1:]
                    for r_i in range(34):
                        for c_j in range(r_i + 18, 34):
                            assert sub[r_i, c_j] == 0
                    # Check row 0 has <= 9 nonzeros (only odd cols 1,3,...,17)
                    assert not np.any(JE8[0, 18:])
                    checked_pade_banded += 1

    return dict(
        instances_checked=n,
        checked_jtilde_congruence=checked_jtilde,
        checked_W_block_diagonal=checked_W,
        checked_CD_exact_inverse=checked_CD,
        checked_wavelet_cuts=checked_wavelet_cuts,
        checked_pade_banded_k8=checked_pade_banded,
    )


def build_cauchy_tables():
    """Precompute exact public GF(4096) matrices for the disjoint-point Christoffel-Darboux
    Cauchy chart using 70 distinct public points xi[0..34], eta[0..34].
    """
    xi = np.arange(1, 36, dtype=np.int32)      # 35 distinct nonzero points
    eta = np.arange(36, 71, dtype=np.int32)    # 35 disjoint distinct nonzero points
    # V_xi[r, j] = xi[r]^j
    V_xi = np.ones((35, 35), dtype=np.int32)
    V_eta = np.ones((35, 35), dtype=np.int32)
    for j in range(1, 35):
        V_xi[:, j] = mul(V_xi[:, j - 1], xi)
        V_eta[:, j] = mul(V_eta[:, j - 1], eta)

    def invert_gf(mat):
        n = mat.shape[0]
        aug = np.hstack([mat.copy(), np.eye(n, dtype=np.int32)])
        for j in range(n):
            piv = next(i for i in range(j, n) if aug[i, j] != 0)
            if piv != j:
                aug[[j, piv]] = aug[[piv, j]]
            inv_p = M.inv(int(aug[j, j]))
            aug[j] = mul(aug[j], inv_p)
            for i in range(n):
                if i != j and aug[i, j]:
                    aug[i] ^= mul(aug[j], int(aug[i, j]))
        return aug[:, n:].copy()

    V_xi_T_inv = invert_gf(V_xi.T)
    V_eta_inv = invert_gf(V_eta)
    C_pub = np.zeros((35, 35), dtype=np.int32)
    for i in range(35):
        for r in range(35):
            C_pub[i, r] = M.inv(int(eta[i] ^ xi[r]))
    # Powers up to 35 for evaluating L (deg 35) and M (deg <= 33)
    P_xi_36 = np.ones((35, 36), dtype=np.int32)
    P_eta_36 = np.ones((35, 36), dtype=np.int32)
    for j in range(1, 36):
        P_xi_36[:, j] = mul(P_xi_36[:, j - 1], xi)
        P_eta_36[:, j] = mul(P_eta_36[:, j - 1], eta)
    return xi, eta, V_xi_T_inv, V_eta_inv, C_pub, P_xi_36, P_eta_36


def batch_euclid_cofactors_and_cuts(a, b0):
    """Vectorized extended Euclid on (A, B_tilde) across a batch (shape 18 x N).
    Returns:
      U_star (17 x N), V_star (17 x N) satisfying U_star*A + V_star*B0 = 1,
      cut_misses (17,) count of cases in batch missing each normal degree k = 0..16.
    """
    n = a.shape[1]
    gamma = b0[-1]
    b_tilde = (b0 ^ mul(a, gamma))[:-1]
    U_star = np.zeros((17, n), dtype=np.int32)
    V_star = np.zeros((17, n), dtype=np.int32)
    present = np.zeros((18, n), dtype=bool)
    present[0] = True

    def descend(r0, r1, P0, P1, R0_c, R1_c, ids):
        degs = degree(r1) if len(r1) else np.full(r1.shape[1], -1, dtype=np.int32)
        done = degs < 0
        if done.any():
            sel = ids[done]
            assert len(r0) == 1 and r0[0, done].all()
            c_inv = I[r0[0, done]]
            # P0 * b_tilde + R0_c * a = r0[0]
            Pv = P0[:, done]
            Rv = R0_c[:, done]
            # U_star = c_inv * (Rv + gamma * Pv), V_star = c_inv * Pv
            V_star[:len(Pv), sel] = mul(Pv, c_inv)
            U_tmp = plus(Rv, mul(Pv, gamma[sel]))
            U_star[:len(U_tmp), sel] = mul(U_tmp, c_inv)
        for deg in np.unique(degs[~done]):
            d_int = int(deg)
            ix = degs == d_int
            sl = slice(None) if ix.all() else ix
            sub = ids[sl]
            y = r1[:d_int + 1, sl]
            q, rem = divide_one(r0[:, sl], y)
            Pn = plus(P0[:, sl], prod(P1[:, sl], q))
            Rn = plus(R0_c[:, sl], prod(R1_c[:, sl], q))
            kp = len(Pn) - 1
            assert kp <= 17
            present[kp, sub] = True
            descend(y, rem, P1[:, sl], Pn, R1_c[:, sl], Rn, sub)

    descend(
        a,
        b_tilde,
        np.zeros((1, n), dtype=np.int32),
        np.ones((1, n), dtype=np.int32),
        np.ones((1, n), dtype=np.int32),
        np.zeros((1, n), dtype=np.int32),
        np.arange(n),
    )
    cut_misses = np.sum(~present[:17], axis=1).astype(np.int64)
    return U_star, V_star, cut_misses


def verify_cauchy_batch(D, m, w_ref, tables):
    """Verify exact 140-mult disjoint-point Christoffel-Darboux Cauchy map on a batch."""
    xi, eta, V_xi_T_inv, V_eta_inv, C_pub, P_xi_36, P_eta_36 = tables
    L = S[D]
    mu = S[m]
    a, b0 = L[1::2], L[::2]
    U_star, V_star, cut_misses = batch_euclid_cofactors_and_cuts(a, b0)
    M_poly = np.zeros((35, D.shape[1]), dtype=np.int32)
    M_poly[0::2] = np.vstack([U_star, np.zeros((1, D.shape[1]), dtype=np.int32)])
    M_poly[1::2] = V_star

    # Pure-linear evaluations (0 T in circuit)
    L_xi = gf_matmul(P_xi_36, L)            # (35, N)
    L_eta = gf_matmul(P_eta_36, L)          # (35, N)
    M_xi = gf_matmul(P_xi_36[:, :35], M_poly)
    M_eta = gf_matmul(P_eta_36[:, :35], M_poly)
    mu_tilde = gf_matmul(V_xi_T_inv, mu)    # (35, N)

    # 140 field multiplications: 35 + 35 + 35 + 35
    a_pts = mul(L_xi, mu_tilde)
    b_pts = mul(M_xi, mu_tilde)
    a_hat = gf_matmul(C_pub, a_pts)         # pure CX (0 T)
    b_hat = gf_matmul(C_pub, b_pts)         # pure CX (0 T)
    w_eta = mul(M_eta, a_hat) ^ mul(L_eta, b_hat)
    w_out = gf_matmul(V_eta_inv, w_eta)     # pure CX (0 T)
    assert np.array_equal(w_out, w_ref)

    # Count how many cases hit L(xi_r) == 0 or L(eta_i) == 0 (singularity of diagonal scaling)
    zero_L_xi = int(np.count_nonzero((L_xi == 0).any(axis=0)))
    zero_L_eta = int(np.count_nonzero((L_eta == 0).any(axis=0)))
    return cut_misses, zero_L_xi, zero_L_eta


def cost_model_analysis(cut_misses_weighted):
    """Exact multiplication and T-count breakdown comparing ALL 35-dim payload charts
    and their coupling to the middle solve and global budget.
    """
    tri = lambda n: plan(n, 1)[0]
    j_step2 = plan(35, 2)[0]
    assert tri(18) == 59 and j_step2 == 129 and tri(34) == 141 and tri(17) == 54 and tri(9) == 21 and tri(8) == 17

    chart_baseline_T = 4 * (tri(18) + j_step2) * 42
    chart_jtilde_T = 4 * (tri(34) + 17) * 42
    assert chart_baseline_T == 31584 and chart_jtilde_T == 26544

    # Read chair receipts (read-only)
    chart_rcpt = read(ROOT / "receipts" / "chart.json")["VERIFIED"]
    screen_rcpt = read(ROOT / "receipts" / "screen.json")["PROJECTED"]
    euclid_rcpt = read(ROOT / "receipts" / "euclid17.json")["PROJECTED"]
    assert chart_rcpt["chart"]["chart_T"] == chart_baseline_T
    h17_separate_T = screen_rcpt["direct_middle"]["whole_both_ways"] - chart_baseline_T
    assert h17_separate_T == 93576
    euclid17_separate_T = euclid_rcpt["subtotal_T"]
    assert euclid17_separate_T == 82824

    # Direct 35-dim continuant W = J*(1(+)U(+)U) naive basis cost (one way)
    # 4 * sum_{k=0}^{16}(k+1) = 612 per half; build P_k (150) + build R_tilde_k (150) = 300
    w_apply_half = 4 * sum(range(1, 18))
    w_build = 2 * sum(j + 2 for j in range(1, 16))
    w_basis_both_ways_T = 84 * (2 * w_apply_half + w_build)
    sep_basis_both_ways_T = chart_baseline_T + 84 * (2 * 304 + 150)

    # Wavelet C_17 (k=8, M=17, n2=18, r=9): out-of-place vs zero-ancilla in-place
    # Out-of-place input half: G8(21) + u9*mu(35) + u8*mu(31) + 2*T_strict(G8)(30) + h0..8(21) + J17(plan(17,2)) + U8(70) + U9(88)
    j17 = plan(17, 2)[0]
    u8_2rhs = 2 * sum(range(2, 9))
    u9_2rhs = 2 * sum(range(2, 10))
    u17_2rhs = 2 * sum(range(2, 18))
    assert u8_2rhs == 70 and u9_2rhs == 88 and u17_2rhs == 304
    base_half = tri(18) + j_step2 + u17_2rhs  # 59 + 129 + 304 = 492
    # Path I: separate J35 + wavelet inside H17 (out-of-place)
    path1_half_oop = tri(18) + j_step2 + tri(9) + 2 * (17 + 15 + 15) + u8_2rhs + u9_2rhs
    # Path II: fused 35-dim wavelet C17 (out-of-place)
    c17_oop = 35 + 31 + 30
    path2_half_oop = tri(9) + c17_oop + tri(9) + j17 + u8_2rhs + u9_2rhs
    # Path II: zero-ancilla in-place C17 (59 + 50 + 55 + 50 + 59 = 273)
    c17_inplace = tri(18) + (16 + 2 * tri(8)) + (tri(17) + 1) + (16 + 2 * tri(8)) + tri(18)
    path2_half_inplace = tri(9) + c17_inplace + tri(9) + j17 + u8_2rhs + u9_2rhs

    # Global Q^2*T projections (honest)
    front_889 = screen_rcpt["DN_best"]["front_T"]  # 189280
    score_j_h17_889 = round(score(889, front_889 + chart_baseline_T + h17_separate_T + COST), 6)
    score_jtilde_e17_889 = round(score(889, front_889 + chart_jtilde_T + euclid17_separate_T + COST), 6)
    cd_Q_min = 840 + 12 * (34 + 35)  # 1668 qubits (L, M, mu, w co-live)
    cd_score_even_zero_middle = round(score(cd_Q_min, front_889 + COST), 6)

    return dict(
        baseline_chart_T=chart_baseline_T,
        jtilde_chart_T=chart_jtilde_T,
        verified_chart_saving_T=chart_baseline_T - chart_jtilde_T,
        separate_middle_tariffs=dict(
            chair_H17_scalar_trace_T=h17_separate_T,
            chair_euclid17_B17_T=euclid17_separate_T,
            total_J_plus_H17_T=chart_baseline_T + h17_separate_T,
            total_Jtilde_plus_euclid17_T=chart_jtilde_T + euclid17_separate_T,
            projected_total_saving_T=(chart_baseline_T + h17_separate_T) - (chart_jtilde_T + euclid17_separate_T),
            score_889_J_plus_H17_B=score_j_h17_889,
            score_889_Jtilde_plus_euclid17_B=score_jtilde_e17_889,
            remaining_middle_budget_at_889_with_Jtilde_T=round(limits(889)["DK"] - front_889 - chart_jtilde_T, 3),
        ),
        direct_continuant_W=dict(
            apply_mults_per_half=w_apply_half,
            build_P_and_Rtilde_mults_per_dir=w_build,
            combined_basis_both_ways_T=w_basis_both_ways_T,
            separate_J_plus_U_both_ways_T=sep_basis_both_ways_T,
            penalty_vs_separate_T=w_basis_both_ways_T - sep_basis_both_ways_T,
        ),
        christoffel_darboux_cauchy=dict(
            out_of_place_mults_one_way=140,
            out_of_place_T_one_way=140 * 42,
            min_co_live_words=139,
            min_co_live_Q=cd_Q_min,
            extra_Q_over_840=cd_Q_min - 840,
            Q_sq_ratio_vs_889=round((cd_Q_min / 889) ** 2, 4),
            score_B_even_if_middle_zero_T=cd_score_even_zero_middle,
        ),
        wavelet_C17_k8=dict(
            j17_mults=j17,
            baseline_half_mults=base_half,
            path1_separate_J35_plus_wavelet_H17_oop_half_mults=path1_half_oop,
            path2_fused_C17_oop_half_mults=path2_half_oop,
            oop_fused_saving_over_baseline_T=4 * (base_half - path2_half_oop) * 42,
            oop_fused_saving_over_path1_T=4 * (path1_half_oop - path2_half_oop) * 42,
            c17_oop_mults=c17_oop,
            c17_zero_ancilla_inplace_mults=c17_inplace,
            path2_fused_C17_inplace_half_mults=path2_half_inplace,
            inplace_penalty_vs_baseline_T=4 * (path2_half_inplace - base_half) * 42,
            extra_words_for_Rtilde_coexistence=17,
            extra_Q_for_Rtilde_coexistence=17 * 12,
            cut_misses_by_k={str(k): int(cut_misses_weighted[k]) for k in range(17)},
        ),
        pade_banded_k8=dict(
            apply_mults_per_half=tri(17) + tri(17) + 33 + 9,
            jtilde_mults_per_half=tri(34) + 17,
            raw_chart_saving_before_setup_T=4 * ((tri(34) + 17) - (2 * tri(17) + 33 + 9)) * 42,
            extra_words_for_P8_Rtilde8=17,
            cut_misses_at_k8=int(cut_misses_weighted[8]),
        ),
    )


def main():
    fast = "--fast" in sys.argv
    s_arr = np.load(ROOT / "tmp" / "S.npy", allow_pickle=False, mmap_mode="r")
    direct_rcpt = read(ROOT / "receipts" / "direct.json")["VERIFIED"]
    assert sha(s_arr) == direct_rcpt["raw_70_moments_sha256"]
    x_arr = data()
    if fast:
        s_arr = np.vstack((s_arr[::101][:1000], s_arr[-14:]))
    assert len(s_arr) == len(x_arr)

    n_total = len(s_arr)
    n_weighted = n_total - 14

    # 1. Explicit 35x35 matrix verification on all 14 historical witnesses + trace-jump #360 + locator-jump #45 + both #39023 + k=35 #99582 + #0
    probe_ids = [0, 45, 360, 39023, 99582] if not fast else [0, 1, 2]
    probe_ids = probe_ids + list(range(n_total - 14, n_total))
    D_probe = x_arr[probe_ids, :36].T.astype(np.int32)
    D_probe = mul(D_probe, I[D_probe[-1]])
    m_probe = s_arr[probe_ids, :35].T.astype(np.int32)
    matrix_checks = verify_structural_identities(D_probe, m_probe, probe_ids)
    print("VERIFIED matrix_checks", matrix_checks, flush=True)

    # 2. Full dataset gate-level verification of J_tilde + full Cauchy CD verification + cut-miss census
    tables = build_cauchy_tables()
    out_dk_hash = hashlib.sha256()
    r_bez_hash = hashlib.sha256()
    y_bez_hash = hashlib.sha256()
    gate_ledger = None
    cut_misses_w = np.zeros(17, dtype=np.int64)
    cut_misses_h = np.zeros(17, dtype=np.int64)
    zero_L_xi_total = 0
    zero_L_eta_total = 0
    total_euclid_jumps = 0

    for pos in range(0, n_total, 8192):
        end = min(pos + 8192, n_total)
        D = x_arr[pos:end, :36].T.astype(np.int32)
        D = mul(D, I[D[-1]])
        m = s_arr[pos:end, :35].T.astype(np.int32)

        r_bez, y_bez, w, _, jumps = bez_word_reference(D, m)
        total_euclid_jumps += int(np.count_nonzero(jumps))
        r_bez_hash.update(r_bez.T.astype(np.uint16).tobytes())
        y_bez_hash.update(y_bez.T.astype(np.uint16).tobytes())
        out_dk_hash.update(np.vstack((D[:-1], sq(w))).T.astype(np.uint16).tobytes())

        # Exact gate simulation of J_tilde in both directions (Q=840, 0 HMR)
        val = test_jtilde_gates(D, m, r_bez, y_bez, w)
        if gate_ledger is not None:
            assert gate_ledger == val
        gate_ledger = val

        # Exact 140-mult Christoffel-Darboux Cauchy check + cut-miss census
        if end <= n_weighted:
            cm, zx, ze = verify_cauchy_batch(D, m, w, tables)
            cut_misses_w += cm
            zero_L_xi_total += zx
            zero_L_eta_total += ze
        elif pos >= n_weighted:
            cm, zx, ze = verify_cauchy_batch(D, m, w, tables)
            cut_misses_h += cm
            zero_L_xi_total += zx
            zero_L_eta_total += ze
        else:
            split = n_weighted - pos
            cm1, zx1, ze1 = verify_cauchy_batch(D[:, :split], m[:, :split], w[:, :split], tables)
            cm2, zx2, ze2 = verify_cauchy_batch(D[:, split:], m[:, split:], w[:, split:], tables)
            cut_misses_w += cm1
            cut_misses_h += cm2
            zero_L_xi_total += zx1 + zx2
            zero_L_eta_total += ze1 + ze2

        if pos == 0 or end == n_total:
            print("VERIFIED J_tilde+CD batch", end, gate_ledger["chart_T"], "Q", gate_ledger["chart_Q"], flush=True)

    assert gate_ledger["chart_T"] == 26544
    assert gate_ledger["chart_Q"] == 840
    assert gate_ledger["chart_HMR"] == 0
    assert int(cut_misses_w[0]) == 0 and int(cut_misses_h.sum()) == 0
    if not fast:
        assert out_dk_hash.hexdigest() == direct_rcpt["monic_D_K_sha256"]
        assert total_euclid_jumps == 409

    analysis = cost_model_analysis(cut_misses_w)
    print("VERIFIED chart saving T", analysis["verified_chart_saving_T"], "projected total saving T",
          analysis["separate_middle_tariffs"]["projected_total_saving_T"], flush=True)

    if fast:
        return

    receipt = dict(
        VERIFIED=dict(
            scope=(
                "Exact reversible gate-level verification (Q=840, 0 HMR, read-only on D) of the "
                "35-dimensional Horner-Bezoutian payload chart J_tilde = J*(1 (+) E (+) E) in both "
                "directions across all 102,400 weighted cases and 14 historical witnesses, plus exact "
                "algebraic verification of direct continuant W, Christoffel-Darboux Cauchy kernel "
                "B(L, M), structured orthogonal wavelet C_M, Pade-banded J_E, and exact cut-miss "
                "census across all 102,414 cases. The middle 17x17 Bezoutian/Hankel solve is strictly "
                "a word reference here and is never credited as gates."
            ),
            weighted=n_weighted,
            historical=14,
            sha_input=sha(x_arr),
            monic_D_K_sha256=out_dk_hash.hexdigest(),
            r_bez_sha256=r_bez_hash.hexdigest(),
            y_bez_sha256=y_bez_hash.hexdigest(),
            jtilde_chart=gate_ledger,
            verified_chart_saving_vs_chair_chart_T=analysis["verified_chart_saving_T"],
            euclid17_jump_cases_observed=total_euclid_jumps,
            cauchy_cd_verified_all_cases=n_total,
            cauchy_cd_errors=0,
            cauchy_L_zero_hits_on_public_points=dict(xi_hits=zero_L_xi_total, eta_hits=zero_L_eta_total),
            normal_cut_misses_weighted_by_k={str(k): int(cut_misses_w[k]) for k in range(17)},
            normal_cut_misses_historical_by_k={str(k): int(cut_misses_h[k]) for k in range(17)},
            explicit_35x35_matrix_checks=matrix_checks,
            errors=0,
        ),
        PROJECTED=dict(
            cost_and_obstruction_analysis=analysis,
            complete_T=None,
            complete_Q=None,
            new_score=None,
            net_saving=None,
            build=False,
        ),
    )
    txt = json.dumps(receipt, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    out_path = HERE / "receipt.json"
    if "--replay" in sys.argv:
        before = json.loads(out_path.read_text(encoding="utf-8"))
        after = json.loads(txt)
        assert before == after, "receipt.json non-deterministic!"
        print("VERIFIED deterministic replay receipt.json", flush=True)
    else:
        out_path.write_text(txt, encoding="utf-8")
        print("WROTE receipt.json", len(txt), "bytes", flush=True)


if __name__ == "__main__":
    main()
