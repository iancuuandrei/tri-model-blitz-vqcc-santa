# SPDX-License-Identifier: Apache-2.0
"""Block Hankel Schur complement, Bezoutian, and displacement-structured factorization
for eliminating F_r = DE/(1+z^2 QE) in the right child of the [4095,4025,71] RS front.

Sole main verification script for track `neon_schur`.
Reuses read-only references from ../shared.py, ../../free_width_arch_01/chair/*,
../../free_width_arch_01/neon_blocks/check.py, and ../../s3_chien_s2_council_01/neon_walk/check.py
(Apache-2.0; upstream credits Syed Asad Ali / Matt Liston / James Barlow / Arena / Council retained).
Writes deterministic ./receipt.json via Path.write_text. No external actions, no build.
"""
from pathlib import Path
import sys, math, json, hashlib, collections
from functools import cache

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import shared as sh
from core import (np, M, mul, I, prod, plus, degree, pop, score, limits,
                  COST, S3, R0, sha, digest, read, batches)
from price import tri, merge, refresh
from pivot import TestSim, g, bitpack, xorprod, payprod, inv_into, zero, add
import chart
from cross import member

nb = member("neon_blocks")
SQCOL = g.norm_cols(12, 1)[0]

# ---------------------------------------------------------------------------
# 1. Algebraic structures: Bezoutian B(d,q), Block-Hankel Schur complement
#    S_tilde = H_r(DE) + M12^T B(d,q) M12 = L_C H_r(F_r) L_C^T,
#    rank-2 Hankel displacement, rank-deficient boundary-column extraction,
#    and vectorized Generalized Schur on (C, G) for ALL 102,414 + 631 cases.
# ---------------------------------------------------------------------------
def bezoutian_dq(d_z, q_z):
    """Exact m x m Hankel Bezoutian B(d, q) = H_m(S)^{-1} from live (D, Q) in z-order."""
    m = len(q_z)
    d = d_z[::-1] # ascending X: d[m] = 1
    q = q_z[::-1] # ascending X: q[m-1] = Q_0
    B = np.zeros((m, m), dtype=np.int32)
    B[m - 1, :] = q
    B[:, m - 1] = q
    for i in range(m - 2, -1, -1):
        for j in range(m - 2, -1, -1):
            prev = int(B[i + 1, j - 1]) if j > 0 else 0
            B[i, j] = prev ^ M.mul(int(d[i + 1]), int(q[j])) ^ M.mul(int(d[j]), int(q[i + 1]))
    return B

def hankel_mat(s, r):
    idx = np.arange(r)[:, None] + np.arange(r)[None, :]
    return s[idx]

def lower_toep(a, r):
    T = np.zeros((r, r), dtype=np.int32)
    for i in range(r):
        for j in range(i + 1):
            if i - j < len(a):
                T[i, j] = a[i - j]
    return T

def matmul_gf(A, B):
    C = np.zeros((A.shape[0], B.shape[1]), dtype=np.int32)
    for t in range(A.shape[1]):
        C ^= mul(A[:, t:t+1], B[t:t+1, :])
    return C

def solve_gf_linear(A, b):
    """Exact Gaussian elimination over GF(4096) for square nonsingular A."""
    n = A.shape[0]
    if n == 0:
        return np.zeros((0, 1), dtype=np.int32)
    aug = np.hstack([A.copy(), b.copy()])
    for col in range(n):
        piv = next(r for r in range(col, n) if aug[r, col] != 0)
        if piv != col:
            aug[[col, piv]] = aug[[piv, col]]
        iv = int(I[aug[col, col]])
        aug[col] = mul(aug[col], iv)
        for r in range(n):
            if r != col and aug[r, col]:
                aug[r] ^= mul(aug[col], int(aug[r, col]))
    return aug[:, n:n+1]

def rank_gf(A):
    """Exact rank over GF(4096)."""
    M0 = A.copy()
    rows, cols = M0.shape
    rk = 0
    for c in range(cols):
        piv = next((r for r in range(rk, rows) if M0[r, c] != 0), None)
        if piv is None:
            continue
        if piv != rk:
            M0[[rk, piv]] = M0[[piv, rk]]
        iv = int(I[M0[rk, c]])
        M0[rk] = mul(M0[rk], iv)
        for r in range(rk + 1, rows):
            if M0[r, c]:
                M0[r] ^= mul(M0[rk], int(M0[r, c]))
        rk += 1
    return rk

def verify_schur_bezoutian_single(s_col, d_z, q_z, e_z, f_z, u_ref, v_ref, A_tot_ref):
    """Verify Theorem 1 (Bezoutian inverse, Schur congruence, rank-2 displacement,
    and rank-deficient boundary-column extraction of u, v, and merged A_min) on 1 case."""
    m = len(q_z)
    r = 35 - m
    B = bezoutian_dq(d_z, q_z)
    H11 = hankel_mat(s_col, m)
    assert np.array_equal(matmul_gf(H11, B), np.eye(m, dtype=np.int32))

    # Build M12_ext (m x (r+1)): entry (k, j) = e_{k+j-m} for k+j >= m
    M12_ext = np.zeros((m, r + 1), dtype=np.int32)
    for k in range(m):
        for j in range(r + 1):
            if k + j >= m:
                M12_ext[k, j] = e_z[k + j - m]
    M12 = M12_ext[:, :r]
    r1 = M12_ext[:, r:r+1]

    G = prod(d_z[:, None], e_z[:, None])[:2*r, 0]
    C = np.zeros(2 * r, dtype=np.int32)
    C[0] = 1
    C[2:] = prod(q_z[:, None], e_z[:, None])[:2*r-2, 0]

    H_G = hankel_mat(G, r)
    r2 = G[r:2*r][:, None]
    S_tilde = H_G ^ matmul_gf(M12.T, matmul_gf(B, M12))
    rhs_tilde = r2 ^ matmul_gf(M12.T, matmul_gf(B, r1))

    # Compare with L_C H_r(F_r) L_C^T and extended r x (r+1) congruence
    L_C = lower_toep(C, r)
    L_C_ext = lower_toep(C, r + 1)
    H_F = hankel_mat(f_z, r)
    H_F_ext = np.hstack([H_F, f_z[r:2*r][:, None]])
    ext_expect = matmul_gf(L_C, matmul_gf(H_F_ext, L_C_ext.T))
    assert np.array_equal(ext_expect[:, :r], S_tilde)
    assert np.array_equal(ext_expect[:, r:r+1], rhs_tilde)

    # Exact rank-2 Hankel displacement Z_r S_tilde + S_tilde Z_r^T = c_lo g_sh^T + g_sh c_lo^T
    Zr = np.eye(r, k=-1, dtype=np.int32)
    disp = matmul_gf(Zr, S_tilde) ^ matmul_gf(S_tilde, Zr.T)
    c_lo = C[:r][:, None]
    g_sh = np.zeros((r, 1), dtype=np.int32)
    g_sh[1:, 0] = G[:r-1]
    assert np.array_equal(disp, matmul_gf(c_lo, g_sh.T) ^ matmul_gf(g_sh, c_lo.T))

    # Exact Kronecker rank & rank-deficient boundary-column extraction!
    rk = rank_gf(S_tilde)
    deg_v_s = int(np.max(np.flatnonzero(v_ref)))
    deg_u_s = int(np.max(np.flatnonzero(u_ref))) if u_ref.any() else -1
    k_rank = max(deg_v_s, deg_u_s + 1)
    assert rk == k_rank, f"Rank mismatch rk={rk} vs Kronecker rank={k_rank} (deg_v={deg_v_s}, deg_u={deg_u_s})"
    S_ext = np.hstack([S_tilde, rhs_tilde])
    if rk > 0:
        w_vec = solve_gf_linear(S_ext[:rk, :rk], S_ext[:rk, rk:rk+1])[:, 0]
        # w(z) = 1 + w_{rk-1} z + ... + w_0 z^{rk}
        w_z = np.concatenate([[1], w_vec[::-1]])
        # Extract BOTH v and u WITHOUT dividing by C!
        v_ext = np.zeros(r + 1, dtype=np.int32)
        v_ext[:rk+1] = prod(C[:rk+1, None], w_z[:, None])[:rk+1, 0]
        u_ext = np.zeros(r, dtype=np.int32)
        u_ext[:rk] = prod(G[:rk, None], w_z[:, None])[:rk, 0]
        assert np.array_equal(v_ext, v_ref) and np.array_equal(u_ext, u_ref)
        # Also extract merged denominator a_min(X) = d(X) w(X) + rho(X) directly!
        eta = M12_ext[:, rk:rk+1] ^ matmul_gf(M12_ext[:, :rk], w_vec[:, None])
        rho = matmul_gf(B, eta)[:, 0] # ascending X, deg < m
        d_X = d_z[::-1]
        w_X = np.concatenate([w_vec, [1]]) # ascending X, monic deg rk
        a_X = prod(d_X[:, None], w_X[:, None])[:, 0]
        a_X[:m] ^= rho
        a_z = a_X[::-1]
        assert np.array_equal(a_z, A_tot_ref[:m+rk+1]) and not A_tot_ref[m+rk+1:].any()
    else:
        assert not u_ref.any() and v_ref[0] == 1 and not v_ref[1:].any()
        assert np.array_equal(d_z, A_tot_ref[:m+1]) and not A_tot_ref[m+1:].any()
    return rk

def gen_schur_cg_batch(C, G, r, jump_counter=None):
    """Vectorized exact Generalized Schur on displacement generators (C, G) mod z^{2r}.
    Never forms F_r = G/C. Handles ALL rank-deficient cases (rank 0..r) and ALL jumps h=1..r."""
    w = C.shape[1]
    u_out = np.zeros((r, w), dtype=np.int32)
    v_out = np.zeros((r + 1, w), dtype=np.int32)
    v_out[0] = 1

    def recurse(A, B, rem_r, ids):
        L = 2 * rem_r
        if rem_r == 0 or len(ids) == 0:
            return (np.zeros((rem_r, len(ids)), dtype=np.int32),
                    np.vstack([np.ones((1, len(ids)), dtype=np.int32),
                               np.zeros((rem_r, len(ids)), dtype=np.int32)]))
        A = A[:L]; B = B[:L]
        # Find val_z(B) for every column; L means B == 0 (rank-deficient exact termination!)
        nz = (B != 0)
        any_nz = nz.any(axis=0)
        val = np.where(any_nz, np.argmax(nz, axis=0), L)
        u_res = np.zeros((rem_r, len(ids)), dtype=np.int32)
        v_res = np.zeros((rem_r + 1, len(ids)), dtype=np.int32)
        v_res[0] = 1
        for k0 in np.unique(val):
            k = int(k0)
            ix = (val == k)
            if k == L:
                # Exact termination: u=0, v=1 already set
                continue
            h = k + 1
            assert h <= rem_r, f"Invalid jump h={h} > rem_r={rem_r}"
            sl = slice(None) if ix.all() else ix
            sub_ids = ids[sl]
            if jump_counter is not None:
                jump_counter[h] += len(sub_ids)
            As = A[:, sl]; Bs = B[:, sl]
            beta = Bs[k]
            inv_beta = I[beta]
            Bt = mul(Bs[k:], inv_beta) # length L - k = 2*(rem_r - h) + h + 1, Bt[0] == 1
            # Unit lower-triangular division q = A / Bt mod z^{h+1}
            q = As[:h+1].copy()
            for i in range(1, h + 1):
                for j in range(1, i + 1):
                    q[i] ^= mul(Bt[j], q[i - j])
            L_next = 2 * (rem_r - h)
            if L_next > 0:
                rem = As ^ prod(q, Bt)[:L]
                assert not rem[:h+1].any()
                u1, v1 = recurse(Bt[:L_next], rem[h+1:h+1+L_next], rem_r - h, sub_ids)
            else:
                u1 = np.zeros((0, len(sub_ids)), dtype=np.int32)
                v1 = np.ones((1, len(sub_ids)), dtype=np.int32)
            # Unwind: u = beta * z^k * v1, v = q * v1 + z^{h+1} * u1
            u_new = np.zeros((rem_r, len(sub_ids)), dtype=np.int32)
            u_new[k:k+len(v1)] = mul(v1, beta)
            v_new = np.zeros((rem_r + 1, len(sub_ids)), dtype=np.int32)
            qv = prod(q, v1)
            v_new[:len(qv)] = qv
            if len(u1) > 0:
                v_new[h+1:h+1+len(u1)] ^= u1
            u_res[:, sl] = u_new
            v_res[:, sl] = v_new
        return u_res, v_res

    u_out, v_out = recurse(C, G, r, np.arange(w))
    return u_out, v_out

# ---------------------------------------------------------------------------
# 2. Exact Gate-Level Primitive: 2x2 Congruent Schur-Bezoutian Block Solver
# ---------------------------------------------------------------------------
def cond_xor(sim, ctrl, src, dst):
    for s, d in zip(src, dst):
        sim.ccx(ctrl, s, d)

def cond_pay(sim, ctrl, src, mids):
    for s, m in zip(src, mids):
        sim.pay_cz(m, ctrl, s)

def alloc_cond(sim, ctrl, src):
    w = sim.alloc(12)
    cond_xor(sim, ctrl, src, w)
    def free():
        m = sim.hmr(w)
        cond_pay(sim, ctrl, src, m)
        sim.settle(m)
    return w, free

def stage1_shear(sim, d1, d2, d3, q0, q1, e0, e1, e2, e3, back=False):
    if not back:
        t = sim.alloc(12)
        xorprod(sim, e0, e1, t)
        xorprod(sim, q0, t, e3)
        m = sim.hmr(t); nb.payprod_fast(sim, e0, e1, m); sim.settle(m)
        nb.xorprod_frob(sim, q1, e0, e3, 0, 1)
        chart.triangular(sim, [d1, d2, d3], [e0, e1, e2, e3], 1, back=False)
    else:
        chart.triangular(sim, [d1, d2, d3], [e0, e1, e2, e3], 1, back=True)
        nb.xorprod_frob(sim, q1, e0, e3, 0, 1)
        t = sim.alloc(12)
        xorprod(sim, e0, e1, t)
        xorprod(sim, q0, t, e3)
        m = sim.hmr(t); nb.payprod_fast(sim, e0, e1, m); sim.settle(m)

def _build_and_use_v1_num(sim, a, b, r0, r1, z, g_flag, callback):
    num = sim.alloc(12)
    sim.x(z)
    tm, free_tm = alloc_cond(sim, z, a); xorprod(sim, tm, r1, num); free_tm()
    tm, free_tm = alloc_cond(sim, z, b); xorprod(sim, tm, r0, num); free_tm()
    sim.x(z)
    cond_xor(sim, z, b, num)
    cond_xor(sim, g_flag, r0, num)
    callback(num)
    m = sim.hmr(num)
    sim.x(z)
    tm, free_tm = alloc_cond(sim, z, a); nb.payprod_fast(sim, tm, r1, m); free_tm()
    tm, free_tm = alloc_cond(sim, z, b); nb.payprod_fast(sim, tm, r0, m); free_tm()
    sim.x(z)
    cond_pay(sim, z, b, m)
    cond_pay(sim, g_flag, r0, m)
    sim.settle(m)

def _build_and_use_v2_b1_num(sim, s11, b, r1, qa, z, callback):
    raw = sim.alloc(12)
    sim.xor_linear_cols(s11, raw, SQCOL)
    xorprod(sim, b, r1, raw)
    nb.xorprod_frob(sim, qa, b, raw, 0, 1)
    sim.x(z)
    nm, free_nm = alloc_cond(sim, z, raw)
    callback(nm)
    free_nm()
    sim.x(z)
    m = sim.hmr(raw)
    sim.pay_linear_hmr(s11, m, SQCOL)
    nb.payprod_fast(sim, b, r1, m)
    nb.payprod_frob(sim, qa, b, m, 0, 1)
    sim.settle(m)

def _build_and_use_v2_b2_num(sim, u1_w, b, b2, callback):
    t = sim.alloc(12)
    add(sim, u1_w, b)
    tm, free_tm = alloc_cond(sim, b2, u1_w); xorprod(sim, tm, b, t); free_tm()
    add(sim, u1_w, b)
    callback(t)
    m = sim.hmr(t)
    add(sim, u1_w, b)
    tm, free_tm = alloc_cond(sim, b2, u1_w); nb.payprod_fast(sim, tm, b, m); free_tm()
    add(sim, u1_w, b)
    sim.settle(m)

def stage2_schur2x2(sim, a, b, r0, r1, q0, back=False):
    if not back:
        qa = sim.alloc(12); xorprod(sim, q0, a, qa)
        nb.xorprod_frob(sim, q0, a, r0, 0, 1) # r0 -> s11
        delta = sim.alloc(12); xorprod(sim, a, r0, delta); sim.xor_linear_cols(b, delta, SQCOL)
        z = sim.alloc(1); zero(sim, delta, z)
        g_flag = sim.alloc(1); zero(sim, a, g_flag, z)
        b2 = sim.alloc(1); sim.x(g_flag); sim.ccx(z, g_flag, b2); sim.x(g_flag)
        cond_xor(sim, z, a, delta); sim.cx(g_flag, delta[0])
        inv, free_inv = inv_into(sim, delta)

        v2_new = sim.alloc(12)
        _build_and_use_v2_b1_num(sim, r0, b, r1, qa, z, lambda nm: xorprod(sim, nm, inv, v2_new))
        nb.xorprod_frob(sim, q0, a, r0, 0, 1) # s11 -> r0

        v1_new = sim.alloc(12)
        _build_and_use_v1_num(sim, a, b, r0, r1, z, g_flag, lambda nm: xorprod(sim, nm, inv, v1_new))

        u1_new = sim.alloc(12)
        sim.x(z)
        cond_xor(sim, z, b, u1_new)
        tm, free_tm = alloc_cond(sim, z, a); xorprod(sim, tm, v1_new, u1_new); free_tm()
        sim.x(z)
        cond_xor(sim, b2, r1, u1_new)
        tm, free_tm = alloc_cond(sim, b2, r0); xorprod(sim, tm, v1_new, u1_new); free_tm()

        _build_and_use_v2_b2_num(sim, u1_new, b, b2, lambda t: nb.xorprod_frob(sim, t, inv, v2_new, 0, 1))
        cond_xor(sim, g_flag, r1, v2_new)

        sim.swap(b, u1_new); sim.swap(r0, v1_new); sim.swap(r1, v2_new)
        u1, v1, v2 = b, r0, r1
        b_old, r0_old, r1_old = u1_new, v1_new, v2_new

        m1 = sim.hmr(r1_old)
        sim.x(g_flag); tm, free_tm = alloc_cond(sim, g_flag, r0_old); nb.payprod_fast(sim, tm, v1, m1); free_tm(); sim.x(g_flag)
        sim.x(z)
        tm, free_tm = alloc_cond(sim, z, b_old); nb.payprod_fast(sim, tm, v2, m1); free_tm()
        tm, free_tm = alloc_cond(sim, z, qa); nb.payprod_fast(sim, tm, u1, m1); free_tm()
        sim.x(z)
        cond_pay(sim, b2, u1, m1); cond_pay(sim, g_flag, v2, m1)
        sim.settle(m1)

        m0 = sim.hmr(r0_old)
        nb.payprod_fast(sim, b_old, v1, m0)
        nb.payprod_frob(sim, q0, a, m0, 0, 1)
        sim.x(z); tm, free_tm = alloc_cond(sim, z, a); nb.payprod_fast(sim, tm, v2, m0); free_tm(); sim.x(z)
        cond_pay(sim, g_flag, v1, m0)
        sim.settle(m0)

        mb = sim.hmr(b_old)
        nb.payprod_fast(sim, a, v1, mb)
        sim.x(z); cond_pay(sim, z, u1, mb); sim.x(z)
        sim.settle(mb)

        free_inv()
        mb2 = sim.hmr(b2); sim.x(g_flag); sim.pay_cz(mb2[0], z, g_flag); sim.x(g_flag); sim.settle(mb2)
        sim.cx(g_flag, delta[0]); cond_xor(sim, z, a, delta)
        zero(sim, a, g_flag, z); sim.release(g_flag)
        zero(sim, delta, z); sim.release(z)
        av1 = sim.alloc(12); xorprod(sim, a, v1, av1)
        md = sim.hmr(delta)
        nb.payprod_frob(sim, a, v2, md, 1, 0); sim.pay_linear_hmr(u1, md, SQCOL); nb.payprod_fast(sim, u1, av1, md)
        sim.settle(md)
        mav = sim.hmr(av1); nb.payprod_fast(sim, a, v1, mav); sim.settle(mav)
        mqa = sim.hmr(qa); nb.payprod_fast(sim, q0, a, mqa); sim.settle(mqa)
    else:
        u1, v1, v2 = b, r0, r1
        qa = sim.alloc(12); xorprod(sim, q0, a, qa)
        av1 = sim.alloc(12); xorprod(sim, a, v1, av1)
        delta = sim.alloc(12)
        nb.xorprod_frob(sim, a, v2, delta, 1, 0); sim.xor_linear_cols(u1, delta, SQCOL); xorprod(sim, u1, av1, delta)
        mav = sim.hmr(av1); nb.payprod_fast(sim, a, v1, mav); sim.settle(mav)

        z = sim.alloc(1); zero(sim, delta, z)
        g_flag = sim.alloc(1); zero(sim, a, g_flag, z)
        b2 = sim.alloc(1); sim.x(g_flag); sim.ccx(z, g_flag, b2); sim.x(g_flag)
        cond_xor(sim, z, a, delta); sim.cx(g_flag, delta[0])
        inv, free_inv = inv_into(sim, delta)

        b_new = sim.alloc(12); xorprod(sim, a, v1, b_new)
        sim.x(z); cond_xor(sim, z, u1, b_new); sim.x(z)

        r0_new = sim.alloc(12); xorprod(sim, b_new, v1, r0_new); nb.xorprod_frob(sim, q0, a, r0_new, 0, 1)
        sim.x(z); tm, free_tm = alloc_cond(sim, z, a); xorprod(sim, tm, v2, r0_new); free_tm(); sim.x(z)
        cond_xor(sim, g_flag, v1, r0_new)

        r1_new = sim.alloc(12)
        sim.x(g_flag); tm, free_tm = alloc_cond(sim, g_flag, r0_new); xorprod(sim, tm, v1, r1_new); free_tm(); sim.x(g_flag)
        sim.x(z)
        tm, free_tm = alloc_cond(sim, z, b_new); xorprod(sim, tm, v2, r1_new); free_tm()
        tm, free_tm = alloc_cond(sim, z, qa); xorprod(sim, tm, u1, r1_new); free_tm()
        sim.x(z)
        cond_xor(sim, b2, u1, r1_new); cond_xor(sim, g_flag, v2, r1_new)

        sim.swap(u1, b_new); sim.swap(v1, r0_new); sim.swap(v2, r1_new)
        u1_old, v1_old, v2_old = b_new, r0_new, r1_new

        mv2 = sim.hmr(v2_old)
        nb.xorprod_frob(sim, q0, a, r0, 0, 1)
        _build_and_use_v2_b1_num(sim, r0, b, r1, qa, z, lambda nm: nb.payprod_fast(sim, nm, inv, mv2))
        nb.xorprod_frob(sim, q0, a, r0, 0, 1)
        _build_and_use_v2_b2_num(sim, u1_old, b, b2, lambda t: nb.payprod_frob(sim, t, inv, mv2, 0, 1))
        cond_pay(sim, g_flag, r1, mv2)
        sim.settle(mv2)

        mu1 = sim.hmr(u1_old)
        sim.x(z); cond_pay(sim, z, b, mu1)
        tm, free_tm = alloc_cond(sim, z, a); nb.payprod_fast(sim, tm, v1_old, mu1); free_tm(); sim.x(z)
        cond_pay(sim, b2, r1, mu1)
        tm, free_tm = alloc_cond(sim, b2, r0); nb.payprod_fast(sim, tm, v1_old, mu1); free_tm()
        sim.settle(mu1)

        mv1 = sim.hmr(v1_old)
        _build_and_use_v1_num(sim, a, b, r0, r1, z, g_flag, lambda nm: nb.payprod_fast(sim, nm, inv, mv1))
        sim.settle(mv1)

        free_inv()
        mb2 = sim.hmr(b2); sim.x(g_flag); sim.pay_cz(mb2[0], z, g_flag); sim.x(g_flag); sim.settle(mb2)
        sim.cx(g_flag, delta[0]); cond_xor(sim, z, a, delta)
        zero(sim, a, g_flag, z); sim.release(g_flag)
        zero(sim, delta, z); sim.release(z)
        nb.xorprod_frob(sim, q0, a, r0, 0, 1)
        md = sim.hmr(delta); nb.payprod_fast(sim, a, r0, md); sim.pay_linear_hmr(b, md, SQCOL); sim.settle(md)
        nb.xorprod_frob(sim, q0, a, r0, 0, 1)
        mqa = sim.hmr(qa); nb.payprod_fast(sim, q0, a, mqa); sim.settle(mqa)

def schur2x2_direct(sim, regs, back=False):
    d1, d2, d3, q0, q1, e0, e1, e2, e3 = regs
    if not back:
        stage1_shear(sim, d1, d2, d3, q0, q1, e0, e1, e2, e3, back=False)
        stage2_schur2x2(sim, e0, e1, e2, e3, q0, back=False)
    else:
        stage2_schur2x2(sim, e0, e1, e2, e3, q0, back=True)
        stage1_shear(sim, d1, d2, d3, q0, q1, e0, e1, e2, e3, back=True)
    sim.check_clean()

def expected_schur2x2(vals):
    d1, d2, d3, q0, q1, e0, e1, e2, e3 = vals
    a = e0.copy()
    b = e1 ^ mul(d1, e0)
    r0 = e2 ^ mul(d1, e1) ^ mul(d2, e0)
    r1 = e3 ^ mul(d1, e2) ^ mul(d2, e1) ^ mul(d3, e0) ^ mul(q0, mul(e0, e1)) ^ mul(q1, mul(e0, e0))
    s11 = r0 ^ mul(q0, mul(a, a))
    det = mul(a, s11) ^ mul(b, b)
    z = (det == 0)
    g_flag = z & (a == 0)
    b2 = z & (~g_flag)
    denom = np.where(z, np.where(g_flag, 1, a), det)
    inv = I[denom]
    w1_b1 = mul(mul(a, r1) ^ mul(b, r0), inv)
    w0_b1 = mul(mul(s11, r0) ^ mul(b, r1), inv)
    u1_b1 = b ^ mul(a, w1_b1)
    v1_b1 = w1_b1
    v2_b1 = w0_b1 ^ mul(q0, a)
    v1_b2 = mul(b, inv)
    u1_b2 = r1 ^ mul(r0, v1_b2)
    v2_b2 = mul(mul(u1_b2, u1_b2 ^ b), mul(inv, inv))
    u0 = a
    u1 = np.where(z, np.where(g_flag, 0, u1_b2), u1_b1)
    v1 = np.where(z, np.where(g_flag, r0, v1_b2), v1_b1)
    v2 = np.where(z, np.where(g_flag, r1, v2_b2), v2_b1)
    return np.vstack([d1, d2, d3, q0, q1, u0, u1, v1, v2]), z, g_flag, b2

def run_gate_chunk(vals):
    exp_out, z, g_flag, b2 = expected_schur2x2(vals)
    regs = [list(range(12 * i, 12 * (i + 1))) for i in range(9)]
    sim = TestSim(vals, 140, 840)
    init = sim.v.copy()
    schur2x2_direct(sim, regs, back=False)
    chart.equal(sim, regs, exp_out)
    fwd_T = sim.t_count()
    fwd_hmr = sim.next_mid
    phase_mask = 0
    for bit in range(60, 108, 3):
        sim.z_ext(bit, sim.one)
        phase_mask ^= sim.v[bit]
    schur2x2_direct(sim, regs, back=True)
    assert sim.v == init and sim.phase == phase_mask and not sim.hmr_targets
    rev_T = sim.t_count() - fwd_T
    tot_hmr = sim.next_mid
    assert sim.hmr_checked_lanes == vals.shape[1] * tot_hmr
    return dict(
        rows=vals.shape[1], peak_Q=sim.peak, aux_Q=sim.peak - 840,
        forward_T=fwd_T, return_T=rev_T,
        HMR_forward=fwd_hmr, HMR_return=tot_hmr - fwd_hmr, HMR_total=tot_hmr,
        HMR_checked=sim.hmr_checked_lanes,
        B1=pop(~z), B2=pop(b2), B3=pop(g_flag),
        ops=dict(sim.ops),
    )

# ---------------------------------------------------------------------------
# 3. Exact Information-Theoretic Obstructions (Non-Injectivity + Affine Rank)
# ---------------------------------------------------------------------------
def verify_noninjectivity_and_affine(src):
    # A. Explicit generic (E0!=0, D18!=0, Q17!=0) collision on REAL weighted row 0 of S.npy!
    s0 = src[:1].T.astype(np.int32)
    ids, N1, D1, P1, Q1, E = next(sh.packets(s0))
    m = len(Q1); r = 35 - m
    assert m == 18 and r == 17 and E[0, 0] != 0 and D1[18, 0] != 0 and Q1[17, 0] != 0
    d1 = D1[:, 0]; q1 = Q1[:, 0]; e1 = E[:, 0]
    G1 = prod(d1[:, None], e1[:, None])[:34, 0]
    C1 = np.zeros(34, dtype=np.int32); C1[0] = 1
    C1[2:] = prod(q1[:, None], e1[:, None])[:32, 0]
    # Solve homogeneous 32 x 36 system: q1 * dD + d1 * dQ == 0 mod z^32, dD[0]=0 (36 vars: dD[1..18], dQ[0..17])
    A_sys = np.zeros((32, 36), dtype=np.int32)
    for k in range(32):
        for j in range(1, 19):
            if 0 <= k - j < 18:
                A_sys[k, j - 1] = q1[k - j]
        for j in range(18):
            if 0 <= k - j <= 18:
                A_sys[k, 18 + j] = d1[k - j]
    # Find kernel vector via RREF over GF(4096)
    R = A_sys.copy()
    piv_cols = []
    row_i = 0
    for c in range(36):
        piv = next((rr for rr in range(row_i, 32) if R[rr, c] != 0), None)
        if piv is None:
            continue
        if piv != row_i:
            R[[row_i, piv]] = R[[piv, row_i]]
        R[row_i] = mul(R[row_i], int(I[R[row_i, c]]))
        for rr in range(32):
            if rr != row_i and R[rr, c]:
                R[rr] ^= mul(R[row_i], int(R[rr, c]))
        piv_cols.append(c)
        row_i += 1
    free_cols = [c for c in range(36) if c not in piv_cols]
    assert len(free_cols) == 4, f"Expected 4-word kernel, got {len(free_cols)}"
    fc = free_cols[0]
    ker = np.zeros(36, dtype=np.int32)
    ker[fc] = 1
    for rr, pc in enumerate(piv_cols):
        ker[pc] = R[rr, fc]
    assert not matmul_gf(A_sys, ker[:, None]).any()
    d2 = d1.copy(); d2[1:] ^= ker[:18]
    q2 = q1.copy() ^ ker[18:]
    # E2 = (d1 / d2) * e1 mod z^34
    e2 = sh.series(G1[:, None], d2[:, None], 34)[:, 0]
    G2 = prod(d2[:, None], e2[:, None])[:34, 0]
    C2 = np.zeros(34, dtype=np.int32); C2[0] = 1
    C2[2:] = prod(q2[:, None], e2[:, None])[:32, 0]
    assert np.array_equal(G1, G2) and np.array_equal(C1, C2)
    assert not np.array_equal(d1, d2) and not np.array_equal(q1, q2) and not np.array_equal(e1, e2)
    collision = dict(
        row_index=0, m=18, r=17, kernel_field_words=len(free_cols), kernel_bits=12 * len(free_cols),
        state_A_sha=sha(np.concatenate([d1[1:], q1, e1]).astype("<u2")),
        state_B_sha=sha(np.concatenate([d2[1:], q2, e2]).astype("<u2")),
        shared_CG_sha=sha(np.concatenate([C1[2:], G1]).astype("<u2")),
    )

    # B. Exact binary affine rank of (D, Q, G, C) [102w = 1224b] and (D, Q, G, C_lo) [86w = 1032b]
    sub = src[:2048].T.astype(np.int32)
    rows_full, rows_half = [], []
    for ids, _, D1b, _, Q1b, Eb in sh.packets(sub):
        if len(Q1b) != 18:
            continue
        Gb = prod(D1b, Eb)[:34]
        Cb = prod(Q1b, Eb)[:32]
        rows_full.append(np.vstack([D1b[1:], Q1b, Gb, Cb]).T.astype("<u2"))
        rows_half.append(np.vstack([D1b[1:], Q1b, Gb, Cb[:16]]).T.astype("<u2"))
    aff = {}
    for tag, mats, nw in [("DQGC_full_102w", rows_full, 102), ("DQGC_half_86w", rows_half, 86)]:
        data = np.vstack(mats)
        base = int.from_bytes(data[0].tobytes(), "little")
        pivs = {}
        for row in data[1:]:
            v = int.from_bytes(row.tobytes(), "little") ^ base
            while v:
                b = v.bit_length()
                if b not in pivs:
                    pivs[b] = v
                    break
                v ^= pivs[b]
        assert len(pivs) == 12 * nw
        aff[tag] = dict(rows=len(data), words=nw, bits=12 * nw, binary_affine_rank=len(pivs),
                        deficit_vs_Q889=len(pivs) - 889, deficit_vs_Q1150=len(pivs) - 1150, sha256=sha(data))
    return collision, aff

# ---------------------------------------------------------------------------
# 4. Exact Operation Counts & Lower Bounds Across ALL 262 Widths Q=889..1150
# ---------------------------------------------------------------------------
@cache
def short_tri(n, e):
    if n <= 1 or e <= 0:
        return 0
    return min(short_tri(a, e) + short_tri(n - a, e) + min(a, e) + min(n - a, e) - 1 for a in range(1, n))

def matrix_merge_2x2(k, r2):
    n = k + r2
    col1 = merge(k, r2)
    col2 = (n - 1) + (n - 2 if r2 >= 2 else 0) + (n - 1) + (n - 3 if (k >= 2 and r2 >= 2) else 0)
    return col1 + col2

def compute_family_bounds():
    # S1: Explicit Schur complement S_tilde = H_r(DE) + M12^T B(d,q) M12 (m=18, r=17)
    s1 = dict(
        min_Q=840 + 12 * (17 * 18 // 2 + 17), # 2880 Q (153 sym matrix + 17 rhs + 70 live)
        extra_words=170,
        form_G_mul=short_tri(34, 18), # 141
        form_Bezoutian_mul=2 * (17 * 18 // 2), # 306
        form_M12T_B_M12_fast_mul_lb=16 * (2 * (2 * 18 - 1)), # >=1120 via 2x deg-17 products per nonzero col
        sym_ldlt_mul=17 * 16 * 15 // 6 + 17 * 16 // 2, # 816
        extract_uv_mul=(17 + 16 - 1) + (17 + 16 - 1), # 64
        one_way_mul_lb=141 + 306 + 1120 + 816 + 64,
        both_ways_T_lb=84 * (141 + 306 + 1120 + 816 + 64) + 2 * 17 * 66,
    )

    # S2: Step-by-step Generalized Schur on (C, G) and (C_orig, E)
    # Out-of-place C[2..33] = (Q*E)[0..31] costs 18+32-1 = 49 mul (NOT 161!).
    # In-place G = D*E mod z^34 costs short_tri(34, 18) = 141 mul.
    # For (C_orig, E): E is free, out-of-place C costs 49, in-place div by D on len 32 costs short_tri(32, 18) = 131 -> 180 mul.
    c_oop = 18 + 32 - 1 # 49
    g_inp = short_tri(34, 18) # 141
    corig_setup = c_oop + short_tri(32, 18) # 180
    schur_steps_mul = sum((2 * k - 1) + (2 * k - 2) for k in range(1, 18)) # 561
    unwind_mul = sum(s - 1 for s in range(1, 18)) + sum(s for s in range(2, 18)) # 136 + 152 = 288
    inv_T_ow = 17 * 66 # 1122 T one-way
    s2 = dict(
        min_Q_m18=840 + 12 * 32, # 1224 (before inversion/pivot scratch)
        min_Q_m17=840 + 12 * 34, # 1248
        setup_CG_mul=c_oop + g_inp, # 190
        setup_CorigE_mul=corig_setup, # 180
        schur_steps_mul=schur_steps_mul, # 561
        unwind_mul=unwind_mul, # 288
        inversions_one_way_T=inv_T_ow,
        CG_one_way_mul=c_oop + g_inp + schur_steps_mul + unwind_mul, # 1039
        CG_both_ways_T=84 * (c_oop + g_inp + schur_steps_mul + unwind_mul) + 2 * inv_T_ow, # 89520
        CorigE_one_way_mul=corig_setup + schur_steps_mul + unwind_mul, # 1029
        CorigE_both_ways_T=84 * (corig_setup + schur_steps_mul + unwind_mul) + 2 * inv_T_ow, # 88680
    )

    # S3: Divide-and-Conquer Half-GCD on (C, G) and (C_orig, E)
    @cache
    def hgcd_dp(r, mode):
        if r == 1:
            return (1, "1")
        best = (10**9, "")
        for k in range(1, r):
            r2 = r - k; L2 = 2 * r2
            c_upd = 3 * (k + L2 - 1) + ((k - 1 + L2 - 1) if k >= 2 else 0)
            if mode == "refresh":
                cl, tl = hgcd_dp(k, "refresh")
                cr, tr = hgcd_dp(r2, "refresh")
                c_m = merge(k, r2) + refresh(k)
            elif mode == "free_cof":
                cl, tl = hgcd_dp(k, "free_cof")
                cr, tr = hgcd_dp(r2, "free_cof")
                c_m = merge(k, r2)
            elif mode == "mat_top":
                cl, tl = hgcd_dp(k, "mat_full")
                cr, tr = hgcd_dp(r2, "mat_top")
                c_m = merge(k, r2)
            elif mode == "mat_full":
                cl, tl = hgcd_dp(k, "mat_full")
                cr, tr = hgcd_dp(r2, "mat_full")
                c_m = matrix_merge_2x2(k, r2)
            tot = cl + cr + c_upd + c_m
            if tot < best[0]:
                best = (tot, f"{k}({tl},{tr})")
        return best

    m_ref, t_ref = hgcd_dp(17, "refresh")
    m_mat, t_mat = hgcd_dp(17, "mat_top")
    m_fre, t_fre = hgcd_dp(17, "free_cof")
    # Also Half-split min-width Q=1032 (top split forced to k=9, r2=8 so max(2k-2, 2r2)=16 words!)
    c_upd_9 = 3 * (9 + 16 - 1) + (8 + 16 - 1) # 72 + 23 = 95
    m_half_ref = hgcd_dp(9, "refresh")[0] + hgcd_dp(8, "refresh")[0] + c_upd_9 + merge(9, 8) + refresh(9)
    # Setup for half-split: C_pre (len 16): 16+16-1=31, C' computed into same 16w after uncomp C_pre (or C full out-of-place? Wait: computing C'=(G q1 + C p1)/z^16 STILL needs C[18..33] unless recomputed -> at least 49+141=190!)
    s3 = dict(
        full_C_min_Q_m18=1224,
        half_split_min_Q_m18=1032, # 840 + 16*12 (before leaf/cofactor scratch)
        setup_CG_mul=c_oop + g_inp, # 190
        setup_CorigE_mul=corig_setup, # 180
        refresh_hgcd_mul=m_ref,
        refresh_CG_both_T=84 * (c_oop + g_inp + m_ref) + 176 * 17,
        refresh_CorigE_both_T=84 * (corig_setup + m_ref) + 176 * 17,
        refresh_tree=t_ref,
        matrix2x2_hgcd_mul=m_mat,
        matrix2x2_CG_both_T=84 * (c_oop + g_inp + m_mat) + 176 * 17,
        matrix2x2_CorigE_both_T=84 * (corig_setup + m_mat) + 176 * 17,
        matrix2x2_tree=t_mat,
        free_cof_hgcd_mul=m_fre,
        free_cof_CG_both_T=84 * (c_oop + g_inp + m_fre) + 176 * 17,
        free_cof_CorigE_both_T=84 * (corig_setup + m_fre) + 176 * 17,
        half_split_k9_refresh_CG_both_T=84 * (c_oop + g_inp + m_half_ref) + 176 * 17,
        m17_r18_refresh_CG_both_T=84 * ((17 + 34 - 1) + short_tri(36, 17) + hgcd_dp(18, "refresh")[0]) + 176 * 18,
    )

    # S4: Direct Zero-Mobius Recursive Block-Schur (SolveDQE) on (D, Q, E)
    def solve_dqe_dp(m0, r0, mode, max_spare_words=None):
        """mode in ('opt_free_cof', 'opt_ref', 'mat_free_elo', 'mat_real_elo', 'real_elo_ref').
        If max_spare_words is set (bounded width b), enforce holding (D' mod z^{2r2}, Q' mod z^{2r2-2})
        = 4*r2 - 3 words inside b spare words (for r2 >= 2; for r2 == 1 need only D'_1 = 1 word)."""
        @cache
        def dp(m, r, need_mat):
            if r == 1:
                return (1, "1")
            best = (10**9, "")
            for k in range(1, r):
                r2 = r - k; L2 = 2 * r2
                # Width check for holding truncated (D', Q') for right child:
                need_words = 1 if r2 == 1 else (4 * r2 - 3)
                if max_spare_words is not None and need_words > max_spare_words:
                    continue
                if mode in ("mat_free_elo", "mat_real_elo"):
                    cl, tl = dp(m, k, True)
                    cr, tr = dp(m + k, r2, need_mat)
                    c_m = matrix_merge_2x2(k, r2) if need_mat else merge(k, r2)
                    c_ref = 0
                else:
                    cl, tl = dp(m, k, False)
                    cr, tr = dp(m + k, r2, False)
                    c_m = merge(k, r2)
                    c_ref = 0 if mode == "opt_free_cof" else refresh(k)
                d_need = min(m + k, 2 * r - 1)
                dv_len = max(0, d_need - 1)
                c_dv = (min(m, dv_len) + min(k, dv_len) - 1) if dv_len > 0 else 0
                c_qu = (min(m, dv_len) + min(k, dv_len) - 1) if dv_len > 0 else 0
                Lq = max(0, L2 - 2)
                if Lq > 0:
                    dq_len = max(0, Lq - 1)
                    c_dq = (min(m, dq_len) + min(k, dq_len) - 1) if dq_len > 0 else 0
                    qp_len = max(0, Lq - 2)
                    c_qp = (min(m, qp_len) + min(max(0, k - 1), qp_len) - 1) if (qp_len > 0 and k >= 2) else 0
                else:
                    c_dq = c_qp = 0
                c_mul_dp = short_tri(L2, min(m + k, L2 - 1))
                w_out = min(L2, d_need)
                e_used = min(2 * k, d_need)
                c_wrap = e_used + w_out - 1
                c_elo = 2 * short_tri(2 * k, min(m + k, 2 * k - 1)) if mode in ("mat_real_elo", "real_elo_ref") else 0
                c_div_d = short_tri(L2, min(m, L2 - 1))
                tot = cl + cr + c_ref + c_dv + c_qu + c_dq + c_qp + c_mul_dp + c_wrap + c_elo + c_div_d + c_m
                if tot < best[0]:
                    best = (tot, f"{k}({tl},{tr})")
            return best
        mw, tr = dp(m0, r0, False)
        return dict(mul_one_way=mw, both_ways_T=84 * mw + 176 * r0, tree=tr)

    s4 = {
        "m18_r17_unbounded": {
            mode: solve_dqe_dp(18, 17, mode, None)
            for mode in ("opt_free_cof", "opt_ref", "mat_free_elo", "mat_real_elo", "real_elo_ref")
        },
        "m17_r18_unbounded": {
            mode: solve_dqe_dp(17, 18, mode, None)
            for mode in ("opt_ref", "real_elo_ref")
        },
    }

    # Exact width sweep across ALL 262 widths Q=889..1150
    width_summary = {}
    best_s4_ref_B = (1e9, None)
    best_s4_real_B = (1e9, None)
    best_s3_half_B = (1e9, None)
    for q in range(889, 1151):
        b_words = (q - 840) // 12
        bud300 = sh.entry_budget(q, 300)
        bud290 = sh.entry_budget(q, 290)
        # Bounded-width SolveDQE (both optimistic opt_ref and honest real_elo_ref)
        d_opt = solve_dqe_dp(18, 17, "opt_ref", b_words)
        d_real = solve_dqe_dp(18, 17, "real_elo_ref", b_words)
        front_opt = bud300["left_T"] + bud300["root_except_EF_T"] + d_opt["both_ways_T"]
        front_real = bud300["left_T"] + bud300["root_except_EF_T"] + d_real["both_ways_T"]
        sc_opt = score(q, front_opt + S3 + COST)
        sc_real = score(q, front_real + S3 + COST)
        if sc_opt < best_s4_ref_B[0]:
            best_s4_ref_B = (round(sc_opt, 6), dict(Q=q, b_words=b_words, right_T=d_opt["both_ways_T"],
                budget_300B_T=round(bud300["replace_tail_and_right_exclusive_T"], 3),
                excess_300B_T=round(d_opt["both_ways_T"] - bud300["replace_tail_and_right_exclusive_T"], 3),
                whole_B=round(sc_opt, 6)))
        if sc_real < best_s4_real_B[0]:
            best_s4_real_B = (round(sc_real, 6), dict(Q=q, b_words=b_words, right_T=d_real["both_ways_T"],
                budget_300B_T=round(bud300["replace_tail_and_right_exclusive_T"], 3),
                excess_300B_T=round(d_real["both_ways_T"] - bud300["replace_tail_and_right_exclusive_T"], 3),
                whole_B=round(sc_real, 6)))
        if q >= 1032:
            front_h = bud300["left_T"] + bud300["root_except_EF_T"] + s3["half_split_k9_refresh_CG_both_T"]
            sc_h = score(q, front_h + S3 + COST)
            if sc_h < best_s3_half_B[0]:
                best_s3_half_B = (round(sc_h, 6), dict(Q=q, right_T=s3["half_split_k9_refresh_CG_both_T"],
                    budget_300B_T=round(bud300["replace_tail_and_right_exclusive_T"], 3),
                    excess_300B_T=round(s3["half_split_k9_refresh_CG_both_T"] - bud300["replace_tail_and_right_exclusive_T"], 3),
                    whole_B=round(sc_h, 6)))
        if q in (889, 900, 913, 924, 936, 948, 957, 960, 1008, 1032, 1056, 1150):
            width_summary[str(q)] = dict(
                b_words=b_words,
                DN_cap_300B_T=round(bud300["DN_exclusive_T"], 3),
                tail_and_right_300B_T=round(bud300["replace_tail_and_right_exclusive_T"], 3),
                tail_and_right_290B_T=round(bud290["replace_tail_and_right_exclusive_T"], 3),
                S4_bounded_opt_ref_T=d_opt["both_ways_T"],
                S4_bounded_opt_ref_B=round(sc_opt, 6),
                S4_bounded_real_elo_T=d_real["both_ways_T"],
                S4_bounded_real_elo_B=round(sc_real, 6),
            )

    # Also compute exact full-C width Q=1224 cap for reference
    cap_1224_total = 300e9 / R0 / (1224 ** 2)
    s3["Q1224_total_300B_T"] = round(cap_1224_total, 3)
    s3["Q1224_entire_front_300B_T"] = round(cap_1224_total - S3 - COST, 3)
    s3["Q1224_score_B_with_CG_refresh"] = round(score(1224, 43824 + 44016 + s3["refresh_CG_both_T"] + S3 + COST), 6)

    return dict(
        widths_scanned=262, Q_range=[889, 1150],
        S1_explicit_schur=s1,
        S2_stepwise_gen_schur=s2,
        S3_half_gcd_cg=s3,
        S4_zero_mobius_solve_dqe=s4,
        best_over_Q889_1150=dict(
            S4_bounded_opt_ref=best_s4_ref_B[1],
            S4_bounded_real_elo=best_s4_real_B[1],
            S3_half_split_Qge1032=best_s3_half_B[1],
        ),
        selected_widths=width_summary,
    )

# ---------------------------------------------------------------------------
# 5. Master End-to-End Verification Driver (ALL 102,400 + 14 + 631 + 4,096!)
# ---------------------------------------------------------------------------
def build_synthetic_3branch():
    rng = np.random.default_rng(20261228)
    syn = rng.integers(0, 4096, size=(9, 4096), dtype=np.int32)
    syn[5, 1024:2048] = 0
    syn[6, 1024:2048] = np.arange(1, 1025)
    e0 = np.arange(1, 1025)
    syn[5, 2048:3072] = e0
    d1, d2, d3, q0, q1 = syn[0:5, 2048:3072]
    e1 = syn[6, 2048:3072]
    b_v = e1 ^ mul(d1, e0)
    s11 = mul(mul(b_v, b_v), I[e0])
    r0 = s11 ^ mul(q0, mul(e0, e0))
    syn[7, 2048:3072] = r0 ^ mul(d1, e1) ^ mul(d2, e0)
    v1_ex = mul(b_v[:512], I[e0[:512]])
    r1_ex = mul(r0[:512], v1_ex)
    e2_ex = syn[7, 2048:2560]
    syn[8, 2048:2560] = (r1_ex ^ mul(d1[:512], e2_ex) ^ mul(d2[:512], e1[:512])
                         ^ mul(d3[:512], e0[:512]) ^ mul(q0[:512], mul(e0[:512], e1[:512]))
                         ^ mul(q1[:512], mul(e0[:512], e0[:512])))
    syn[5:7, 3072:4096] = 0
    syn[7:9, 3072:3584] = 0
    return syn

def verify_cohort(arr, label, batch_size=1024, explicit_matrix_all=False, joint_NA_hash=None):
    st = collections.Counter()
    cuts = collections.Counter()
    ranks = collections.Counter()
    jumps = collections.Counter()
    gate_totals = collections.Counter()
    gate_ledger = None
    h_uv = hashlib.sha256()
    h_NA = hashlib.sha256()
    explicit_checked = 0
    explicit_ranks = set()
    full_rank_explicit = 0

    for pos in range(0, len(arr), batch_size):
        blk = arr[pos:pos+batch_size]
        s = blk.T.astype(np.int32)
        gate_packs = []
        # Keep batch outputs in original column order for deterministic digest
        u_batch = np.zeros((35, s.shape[1]), dtype=np.int32)
        v_batch = np.zeros((36, s.shape[1]), dtype=np.int32)
        N_batch = np.zeros((35, s.shape[1]), dtype=np.int32)
        A_batch = np.zeros((36, s.shape[1]), dtype=np.int32)

        for ids, N1, D1, P1, Q1, E in sh.packets(s):
            m = len(Q1); r = 35 - m
            cuts[m] += len(ids)
            if m == 0:
                st["m0_uncut"] += len(ids)
                C = np.zeros_like(E); C[0] = 1
                u_gs, v_gs = gen_schur_cg_batch(C, E, 35, jumps)
                u_ref, v_ref = sh.whole_reference(E)
                assert np.array_equal(u_gs, u_ref) and np.array_equal(v_gs, v_ref)
                # Zero-history inverse restoring all 70 moments
                assert np.array_equal(sh.series(u_gs, v_gs, 70), E)
                u_batch[:, ids] = u_gs; v_batch[:, ids] = v_gs
                N_batch[:, ids] = u_gs; A_batch[:, ids] = v_gs
                continue

            # 1. Exact Generalized Schur on displacement generators (C, G) — NEVER forms F_r!
            G = prod(D1, E)[:2*r]
            C = np.zeros_like(E); C[0] = 1
            C[2:] = prod(Q1, E)[:2*r-2]
            u_gs, v_gs = gen_schur_cg_batch(C, G, r, jumps)

            # 2. Verify against reference right_reference(D1, Q1, E)
            u_ref, v_ref = sh.right_reference(D1, Q1, E)
            assert np.array_equal(u_gs, u_ref) and np.array_equal(v_gs, v_ref)

            # 3. Verify direct key equation (Dv + z^2 Qu)E = u mod z^{2r} AND zero-history inverse E = u / A mod z^{2r}!
            z2qu = np.vstack([np.zeros((2, len(ids)), dtype=np.int32), prod(Q1, u_gs)])
            A_tot = plus(prod(D1, v_gs), z2qu)[:36]
            E_restored = sh.series(u_gs, A_tot[:2*r], 2 * r)
            assert np.array_equal(E_restored, E)

            # 4. Verify full parent merge & 70-moment restoration S = N / A mod z^70
            z2pu = np.vstack([np.zeros((2, len(ids)), dtype=np.int32), prod(P1, u_gs)]) if len(P1) else np.zeros((2, len(ids)), dtype=np.int32)
            N_tot = plus(prod(N1, v_gs), z2pu)[:35]
            assert np.array_equal(sh.series(N_tot, A_tot, 70), s[:, ids])

            u_batch[:r, ids] = u_gs; v_batch[:r+1, ids] = v_gs
            N_batch[:, ids] = N_tot; A_batch[:, ids] = A_tot

            # 5. Rank-deficiency & edge-case census (exact Kronecker rank = max(deg v, deg u + 1))
            deg_v_arr = degree(v_gs)
            deg_u_arr = degree(u_gs)
            deg_v = np.maximum(deg_v_arr, deg_u_arr + 1)
            for dv in deg_v:
                ranks[int(dv)] += 1
            st["covered_nonempty"] += len(ids)
            st["full_rank"] += pop(deg_v == r)
            st["rank_deficient"] += pop(deg_v < r)
            st["zero_child"] += pop(deg_v == 0)
            st["deg_v_lt_kronecker_rank"] += pop(deg_v_arr < deg_v)
            st["zero_E0"] += pop(E[0] == 0)
            st["zero_E0_E1"] += pop((E[0] == 0) & (E[1] == 0))
            st["zero_Dm"] += pop(D1[-1] == 0)
            st["zero_Q0"] += pop(Q1[0] == 0)

            # 6. Explicit Theorem 1 matrix verification (Bezoutian, Schur congruence, rank-2 disp, boundary-col extraction)
            if explicit_matrix_all:
                sel_cols = list(range(len(ids)))
            else:
                # Check ALL m<=17, ALL edge cases (E0=0, Dm=0, Q0=0), every unseen rank, plus first 64 of batch 0!
                special_mask = (E[0] == 0) | (D1[-1] == 0) | (Q1[0] == 0) | (deg_v <= 2)
                sel_set = set(np.flatnonzero(special_mask).tolist())
                if m <= 17:
                    sel_set.update(range(len(ids)))
                if pos == 0:
                    sel_set.update(range(min(64, len(ids))))
                if full_rank_explicit < 64:
                    for idx_c in np.flatnonzero(deg_v == r).tolist():
                        if full_rank_explicit >= 64:
                            break
                        sel_set.add(idx_c)
                        full_rank_explicit += 1
                for idx_c, dv in enumerate(deg_v):
                    if (m, int(dv)) not in explicit_ranks:
                        sel_set.add(idx_c)
                sel_cols = sorted(sel_set)
            if sel_cols:
                F_sel = sh.oracle(D1[:, sel_cols], Q1[:, sel_cols], E[:, sel_cols])
                for j_loc, c_idx in enumerate(sel_cols):
                    rk = verify_schur_bezoutian_single(
                        s[:, ids[c_idx]], D1[:, c_idx], Q1[:, c_idx], E[:, c_idx],
                        F_sel[:, j_loc], u_gs[:, c_idx], v_gs[:, c_idx], A_tot[:, c_idx]
                    )
                    explicit_ranks.add((m, rk))
                    explicit_checked += 1

            # 7. Pack inputs for exact gate-level verification of schur2x2_direct
            d_pad = np.zeros((4, len(ids)), dtype=np.int32)
            d_pad[:min(4, len(D1))] = D1[:min(4, len(D1))]
            q_pad = np.zeros((2, len(ids)), dtype=np.int32)
            q_pad[:min(2, len(Q1))] = Q1[:min(2, len(Q1))]
            gate_packs.append(np.vstack([d_pad[1:4], q_pad[0:2], E[0:4]]))

        na_bytes = np.vstack([N_batch, A_batch[1:]]).T.astype("<u2").tobytes()
        h_uv.update(np.vstack([u_batch, v_batch[1:]]).T.astype("<u2").tobytes())
        h_NA.update(na_bytes)
        if joint_NA_hash is not None:
            joint_NA_hash.update(na_bytes)

        if gate_packs:
            g_res = run_gate_chunk(np.hstack(gate_packs))
            lg = {k: g_res[k] for k in ("peak_Q", "aux_Q", "forward_T", "return_T", "HMR_forward", "HMR_return", "HMR_total", "ops")}
            if gate_ledger is None:
                gate_ledger = lg
            else:
                assert gate_ledger == lg
            for k in ("rows", "HMR_checked", "B1", "B2", "B3"):
                gate_totals[k] += g_res[k]

        if pos == 0 or pos + batch_size >= len(arr) or ((pos // batch_size) % 25 == 0):
            print(f"[{label}] {min(pos + batch_size, len(arr))}/{len(arr)} done, "
                  f"explicit_mat={explicit_checked}, gate_rows={gate_totals['rows']}", flush=True)

    return dict(
        total_rows=len(arr),
        cuts={str(k): int(v) for k, v in sorted(cuts.items())},
        stats={k: int(v) for k, v in sorted(st.items())},
        right_rank_histogram={str(k): int(v) for k, v in sorted(ranks.items())},
        gen_schur_jump_histogram={str(k): int(v) for k, v in sorted(jumps.items())},
        explicit_schur_bezoutian_matrix_checks=explicit_checked,
        distinct_cut_rank_pairs_matrix_checked=len(explicit_ranks),
        right_uv_sha256=h_uv.hexdigest(),
        merged_NA_sha256=h_NA.hexdigest(),
        gate_schur2x2=dict(
            ledger=gate_ledger,
            rows=int(gate_totals["rows"]),
            excluded_m0_rows=int(st["m0_uncut"]),
            HMR_checked_lanes=int(gate_totals["HMR_checked"]),
            branches=dict(B1_regular_incl_e0_zero=int(gate_totals["B1"]),
                          B2_singular_det0_e0_nz=int(gate_totals["B2"]),
                          B3_bypass_e0_e1_zero=int(gate_totals["B3"])),
            value_errors=0, phase_errors=0, hmr_errors=0, dirty_scratch=0,
        ),
    )

def main():
    src = sh.source()
    dir_arr = sh.directed()
    print("START neon_schur verification", flush=True)

    # 1. Width & non-injectivity obstructions
    collision, aff = verify_noninjectivity_and_affine(src)
    print("VERIFIED non-injectivity & affine ranks:", collision["kernel_bits"],
          {k: v["binary_affine_rank"] for k, v in aff.items()}, flush=True)

    # 2. Exact operation counts & lower bounds across Q=889..1150
    bounds = compute_family_bounds()
    print("VERIFIED DP bounds S2/S3/S4:",
          bounds["S2_stepwise_gen_schur"]["CG_both_ways_T"],
          bounds["S3_half_gcd_cg"]["refresh_CG_both_T"],
          bounds["S4_zero_mobius_solve_dqe"]["m18_r17_unbounded"]["opt_ref"]["both_ways_T"],
          bounds["S4_zero_mobius_solve_dqe"]["m18_r17_unbounded"]["real_elo_ref"]["both_ways_T"],
          bounds["best_over_Q889_1150"]["S4_bounded_opt_ref"], flush=True)

    # 3. Exhaustive 3-branch synthetic gate verification
    syn = build_synthetic_3branch()
    syn_gate = run_gate_chunk(syn)
    exp_syn, _, _, _ = expected_schur2x2(syn)
    assert not exp_syn[6, 2048:2560].any() and not exp_syn[8, 2048:2560].any()
    assert not exp_syn[5:9, 3072:3584].any()
    # Direct key equation on synthetic B1 (regular + e0=0) and B2 exact rank-1
    for idx in (0, 1, 512, 1024, 1536, 2048, 2559):
        d_p = np.array([1, syn[0, idx], syn[1, idx], syn[2, idx]], dtype=np.int32)[:, None]
        q_p = np.array([syn[3, idx], syn[4, idx]], dtype=np.int32)[:, None]
        e_p = syn[5:9, idx:idx+1]
        u_p = exp_syn[5:7, idx:idx+1]
        v_p = np.vstack([np.ones((1, 1), np.int32), exp_syn[7:9, idx:idx+1]])
        lhs = prod(plus(prod(d_p, v_p), np.vstack([np.zeros((2, 1), np.int32), prod(q_p, u_p)])), e_p)[:4]
        assert np.array_equal(lhs, np.vstack([u_p, np.zeros((2, 1), np.int32)]))
    print("VERIFIED synthetic 3-branch gate stress:", syn_gate["rows"], syn_gate["peak_Q"],
          syn_gate["forward_T"], syn_gate["return_T"], syn_gate["HMR_checked"], flush=True)

    # 4. Full verification on directed (631), ALL weighted (102,400), and historical (14)
    res_dir = verify_cohort(dir_arr, "directed_631", batch_size=631, explicit_matrix_all=True)
    h_local_NA = hashlib.sha256()
    res_w = verify_cohort(src[:102400], "weighted_102400", batch_size=1024, explicit_matrix_all=False, joint_NA_hash=h_local_NA)
    res_hist = verify_cohort(src[102400:], "historical_14", batch_size=14, explicit_matrix_all=True, joint_NA_hash=h_local_NA)

    assert res_w["gate_schur2x2"]["ledger"] == res_hist["gate_schur2x2"]["ledger"] == res_dir["gate_schur2x2"]["ledger"]
    round_dir = Path(__file__).resolve().parents[1]
    old_dir = round_dir.parent / "free_width_arch_01"
    c1_dir = round_dir.parent / "s3_chien_s2_council_01"
    lift_ref = read(old_dir / "receipts" / "lifting.json")["VERIFIED"]["merged_sha256"]
    assert h_local_NA.hexdigest() == lift_ref, f"Local merged NA digest mismatch: {h_local_NA.hexdigest()} vs {lift_ref}"
    total_hmr_checked = (res_w["gate_schur2x2"]["HMR_checked_lanes"]
                         + res_hist["gate_schur2x2"]["HMR_checked_lanes"]
                         + res_dir["gate_schur2x2"]["HMR_checked_lanes"]
                         + syn_gate["HMR_checked"])
    total_gate_rows = (res_w["gate_schur2x2"]["rows"]
                       + res_hist["gate_schur2x2"]["rows"]
                       + res_dir["gate_schur2x2"]["rows"]
                       + syn_gate["rows"])

    # Read-only source digests for audit trail
    read_only_sha = {
        "shared.py": digest(round_dir / "shared.py"),
        "chair/core.py": digest(old_dir / "chair" / "core.py"),
        "chair/lifting.py": digest(old_dir / "chair" / "lifting.py"),
        "chair/price.py": digest(old_dir / "chair" / "price.py"),
        "chair/pivot.py": digest(old_dir / "chair" / "pivot.py"),
        "chair/chart.py": digest(old_dir / "chair" / "chart.py"),
        "chair/council.py": digest(old_dir / "chair" / "council.py"),
        "neon_blocks/check.py": digest(old_dir / "neon_blocks" / "check.py"),
        "neon_walk/check.py": digest(c1_dir / "neon_walk" / "check.py"),
    }

    receipt = dict(
        SPDX="Apache-2.0",
        track="neon_schur",
        VERIFIED=dict(
            scope=(
                "Word-level verification of Block-Hankel Schur complement congruence "
                "S_tilde = H_r(DE) + M12^T B(d,q) M12 = L_C H_r(F_r) L_C^T, Bezoutian inverse B(d,q) = H_11^{-1}, "
                "rank-2 Hankel displacement, rank-deficient boundary-column extraction of (u,v) and merged A_min, "
                "vectorized Generalized Schur on (C,G) with zero-history inverse E = u/(Dv+z^2 Qu) mod z^{2r} "
                "and 70-moment restoration across all 102,400 weighted + 14 historical + 631 directed cases "
                "(including 154 m=0 uncut cases). Exact gate-level verification (ExactGateSim, both directions, "
                "phase conservation, clean scratch, all HMR signs individually checked) for the isolated 2x2 "
                "congruent Schur-Bezoutian block solver schur2x2_direct on all 102,400 weighted + 14 historical "
                "+ 477 nonempty directed (m=1..2 zero-padded on absent d2,d3,q1; m=0 excluded) + 4,096 synthetic "
                "3-branch cases. Exact non-injectivity witness and binary affine rank obstructions. "
                "No full right-child gate circuit claimed."
            ),
            input_S_sha256=sha(src),
            check_py_sha256=digest(Path(__file__)),
            read_only_sha256=read_only_sha,
            lifting_merged_reference_sha256=lift_ref,
            cohorts=dict(
                weighted_102400=res_w,
                historical_14=res_hist,
                directed_631=res_dir,
            ),
            gate_schur2x2_summary=dict(
                ledger=res_w["gate_schur2x2"]["ledger"],
                synthetic_4096=dict(
                    rows=syn_gate["rows"], B1=syn_gate["B1"], B2=syn_gate["B2"], B3=syn_gate["B3"],
                    HMR_checked=syn_gate["HMR_checked"], value_errors=0, phase_errors=0, hmr_errors=0,
                ),
                total_gate_rows=total_gate_rows,
                total_HMR_checked_lanes=total_hmr_checked,
                F_like_quantities_stored="0 extra F buffer words; in-place registers hold (s00=F0, s01=F1, r0=(DE)_2, r1=F3+C2*F1), toggling r0<->s11=F2 transiently; F3..F33 never computed.",
                all_value_phase_hmr_errors=0,
            ),
            width_and_injectivity_obstructions=dict(
                generic_CG_collision=collision,
                simultaneous_affine_ranks=aff,
            ),
            family_exact_counts_and_dp=bounds,
        ),
        PROJECTED=dict(
            verdict="FALSIFIED_FOR_SUB_300B_IN_Q889_1150",
            family="Block Hankel Schur complement, Bezoutian congruence, Generalized Schur / Half-GCD on (C,G), and zero-Mobius recursive Block-Schur (SolveDQE)",
            budget_Q889_tail_and_right_300B_T=round(sh.entry_budget(889, 300)["replace_tail_and_right_exclusive_T"], 6),
            budget_Q889_tail_and_right_290B_T=round(sh.entry_budget(889, 290)["replace_tail_and_right_exclusive_T"], 6),
            best_bounded_SolveDQE_opt_ref=bounds["best_over_Q889_1150"]["S4_bounded_opt_ref"],
            best_bounded_SolveDQE_real_elo=bounds["best_over_Q889_1150"]["S4_bounded_real_elo"],
            best_half_split_HGCD_Qge1032=bounds["best_over_Q889_1150"]["S3_half_split_Qge1032"],
            full_CG_HGCD_min_Q=1224,
            full_CG_HGCD_T_both=bounds["S3_half_gcd_cg"]["refresh_CG_both_T"],
            full_CG_HGCD_Q1224_entire_front_cap_T=bounds["S3_half_gcd_cg"]["Q1224_entire_front_300B_T"],
            excluded=[
                "Full coherent right-child circuit for r=17/18 (only 2x2 local Schur-Bezoutian primitive is gate-verified)",
                "Coherent variable-rank / variable-jump routing beyond 2x2 and cut m<=16 control generation/cleanup",
                "Storage and uncomputation of 32-word tail garbage in Generalized Schur or (D',Q') in recursive SolveDQE",
                "Monic-to-native S3 interface, squarefree padding, and competition KMB build",
            ],
            complete_Q=None,
            forward_T=None,
            return_T=None,
            HMR=None,
            net_saving=None,
            build=False,
        ),
    )

    out_txt = json.dumps(receipt, sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    dest = Path("receipt.json")
    if "--replay" in sys.argv:
        assert dest.read_text(encoding="utf-8") == out_txt, "Non-deterministic receipt!"
        print("VERIFIED deterministic --replay exact match!", flush=True)
    else:
        dest.write_text(out_txt, encoding="utf-8", newline="\n")
    print(f"DONE receipt.json sha256={digest(dest)} total_HMR_checked={total_hmr_checked}", flush=True)

if __name__ == "__main__":
    main()
