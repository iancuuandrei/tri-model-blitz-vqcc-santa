# SPDX-License-Identifier: Apache-2.0
r"""Two-shear factorization study and exact 889-qubit circuit for the jump2 update.

Replay from free_width_arch_09/neon_delta:
    python -I -B ..\guard.py check.py

Imports Apache-2.0 field, gate simulator and E-step primitives from prior rounds.
Proves the algebraic no-go for branchless two-shear factorizations over Delta != 0,
derives the unique scale-free tau-pre-shear two-shear factorization (matching the
canonical ag gauge on both regular (1,1) and jump h=2 lanes), and verifies the
complete 889-qubit reversible circuit on all 103,078 tape rows across all 13 cuts
m = 9..33 (odd) plus exhaustive e0=0, Delta=0 and genuine zero-branch stress cases.
"""
from pathlib import Path
import collections
import gc
import json
import sys

lab = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(lab / 'free_width_arch_08' / 'chair'))
sys.path.insert(0, str(lab / 'free_width_arch_08'))
import jump2 as j
from max_hmr import check as core
from pivot import zero

np, mul, sq, I, ag = j.np, j.mul, j.sq, j.I, j.ag
HERE = Path(__file__).resolve().parent
SITES = tuple(range(9, 35, 2))
C = core.C  # qubit 852


# ---------------------------------------------------------------------------
# Part 1: Algebraic no-go witnesses and word-level tau-two-shear verification
# ---------------------------------------------------------------------------

def jump2_matrix(a, b, e):
    """Return M(z) = [[H, z^2 L], [g, z^2 e0^2]] components and Gamma, Delta."""
    gamma, den = j.delta(a, b, e)
    r, s, t, u = gamma
    scale = sq(mul(a[0], I[den]))
    H = mul(np.stack((den, mul(s, t) ^ mul(r, u), sq(t) ^ mul(s, u))), scale)
    g = mul(np.stack((r, s)), sq(I[a[0]]))
    L = j.series(H, np.stack((r, s)), 2)
    return gamma, den, H, L, g


def verify_algebraic_nogo_and_witnesses():
    """Verify Theorem 1 (no static two-shear factorization over Delta != 0) and
    explicit reproducible witnesses for every shear order, static rotation and gauge.
    """
    q = 4096
    all_f = np.arange(q, dtype=np.int32)

    # Witness 1 (LU fails at e0=0, Delta!=0): A = 1, B = 1, E = (0, 1, 0, 0).
    a1 = np.array([[1], [0]], np.int32)
    b1 = np.array([[1]], np.int32)
    e1 = np.array([[0], [1], [0], [0]], np.int32)
    g1, d1, H1, L1, gg1 = jump2_matrix(a1, b1, e1)
    assert int(d1[0]) == 1 and int(e1[0, 0]) == 0
    # M22 = z^2 e0^2 == 0, while L = z and g = z.
    assert int(sq(e1[0, 0])) == 0 and list(L1[:, 0]) == [0, 1] and list(gg1[:, 0]) == [0, 1]

    # Witness 2 (LU-swapped, UL, UL-swapped fail at generic e0!=0, Delta!=0):
    # A = 1, B = 0, E = (1, 1, 0, 0) => Gamma = (1,1,0,0), Delta = 1,
    # H = (1,0,0), g = (1,1), L = (1,1): deg(L)=1 > deg(e^2)=0 => L does not divide e^2;
    # and E = (1, 1, 1, 1) gives Gamma = (1,1,1,1), Delta = 0; try (1, 1, 0, 1):
    # Gamma = (1,1,0,1), Delta = 1, H = (1, 1, 1) (deg 2), L = (1, 0)? Let's check!
    e2 = np.array([[1], [1], [0], [2]], np.int32)
    g2, d2, H2, L2, gg2 = jump2_matrix(a1, np.zeros((1, 1), np.int32), e2)
    assert int(d2[0]) == 1
    assert int(H2[0, 0]) != 0 and int(H2[2, 0]) != 0  # deg(H) == 2
    assert int(L2[0, 0]) != 0 and int(L2[1, 0]) != 0  # L has both l0, l1 != 0
    assert int(gg2[0, 0]) != 0 and int(gg2[1, 0]) != 0  # g has both g0, g1 != 0

    # Witness 3 (Static row combination r1*L + r2*e^2 has a singular locus on Delta != 0):
    # Slice A=1, B=0, E=(1, 0, 1, gamma3) for ALL 4096 values of gamma3 in GF(4096).
    a3 = np.ones((2, q), np.int32); a3[1] = 0
    b3 = np.zeros((1, q), np.int32)
    e3 = np.zeros((4, q), np.int32); e3[0] = 1; e3[2] = 1; e3[3] = all_f
    _, d3, H3, L3, gg3 = jump2_matrix(a3, b3, e3)
    assert (d3 == 1).all()
    # l0 == 1 for all 4096, while l1 == gamma3 hits EVERY element of GF(4096)!
    assert (L3[0] == 1).all() and np.array_equal(L3[1], all_f)
    # In particular, for any fixed (alpha, beta) with alpha != 0, gamma3 = beta/alpha
    # makes beta*l0 + alpha*l1 == 0 while Delta == 1 != 0; at gamma3 = 0, l1 == 0!
    assert int(L3[1, 0]) == 0 and int(L3[0, 0]) == 1
    assert int(L3[1, 1]) == 1 and int(L3[0, 1]) == 1

    # Witness 4 (Theorem 1 first slice: e0=0, A=1, B=0, E=(0, 1, 0, gamma3)):
    # H = 1 + gamma3 * z^2, L = z, g = z, e^2 = 0, Delta = 1 for ALL 4096 gamma3.
    e4 = np.zeros((4, q), np.int32); e4[1] = 1; e4[3] = all_f
    _, d4, H4, L4, gg4 = jump2_matrix(a3, b3, e4)
    assert (d4 == 1).all()
    assert (H4[0] == 1).all() and not H4[1].any() and np.array_equal(H4[2], all_f)
    assert not L4[0].any() and (L4[1] == 1).all()
    assert not gg4[0].any() and (gg4[1] == 1).all()

    # Witness 5 (Singular Delta=0 with e0!=0): A=1, B=0, E=(1, 1, 1, 0) => Delta=0.
    e5 = np.array([[1], [1], [1], [0]], np.int32)
    _, d5 = j.delta(a1, np.zeros((1, 1), np.int32), e5)
    assert int(d5[0]) == 0 and int(e5[0, 0]) == 1

    return dict(
        lu_fails_at_e0_zero=dict(A=[1, 0], B=[1], E=[0, 1, 0, 0], Delta=int(d1[0]),
                                 L=[int(x) for x in L1[:, 0]], g=[int(x) for x in gg1[:, 0]], e0_sq=0),
        nonmonomial_generic=dict(A=[1, 0], B=[0], E=[1, 1, 0, 2], Delta=int(d2[0]),
                                 H=[int(x) for x in H2[:, 0]], L=[int(x) for x in L2[:, 0]],
                                 g=[int(x) for x in gg2[:, 0]]),
        static_rotation_slice_size=q,
        l1_zero_witness=dict(A=[1, 0], B=[0], E=[1, 0, 1, 0], Delta=1, L=[1, 0]),
        l0_eq_l1_witness=dict(A=[1, 0], B=[0], E=[1, 0, 1, 1], Delta=1, L=[1, 1]),
        e0_zero_gamma3_sweep_size=q,
        singular_e0_nonzero=dict(A=[1, 0], B=[0], E=[1, 1, 1, 0], Delta=0),
    )


def word_tau_two_shear_forward(a, b, e):
    """Word reference for the unique high-scale-free tau-pre-shear two-shear update.
    Outputs (D_ag, Q_ag) in exact canonical ag gauge on both e0!=0 and e0=0, Delta!=0.
    """
    gamma, den, H, L, g = jump2_matrix(a, b, e)
    assert den.all() and a[0].all()
    tau = e[0] == 0
    # Unique scale-free gauge factor omega = e0^2 (if e0!=0) else e1/a0 (if e0=0).
    omega = np.where(tau, mul(e[1], I[a[0]]), sq(e[0]))
    inv_omega = I[omega]
    # Pre-shear: A_tilde = A + tau * z * B
    at = a.copy()
    if len(b):
        at[1:] ^= np.where(tau[None, :], b, 0)
    # Shear 1 (unit z^2 on B): Q_tilde = F1 * A_tilde + z^2 * B
    F1 = mul(g, inv_omega)  # equals e0^-2 * g on tau=0, and [0, 1] (= z) on tau=1!
    assert not F1[0, tau].any() and (F1[1, tau] == 1).all()
    Q = j.prod(at, F1)
    if len(b):
        Q[2:] ^= b
    # Shear 2 (unit z^2 on A_tilde): D_tilde = z^2 * A_tilde + (km1 z^-1 + k0 + k1 z) * Q_tilde
    km1 = np.where(tau, mul(omega, H[0]), 0)
    k0 = np.where(tau, mul(omega, H[1]), mul(omega, L[0]))
    k1 = np.where(tau, mul(omega, H[2]) ^ 1, mul(omega, L[1]))
    # Note km1 * Q[0] == 0 identically!
    assert not mul(km1, Q[0]).any()
    D = j.blank(len(a) + 2, a.shape[1])
    D[2:] = at
    # Add (k1*z + k0 + km1*z^-1) * Q
    D[1:] ^= mul(k1, Q)
    D[:-1] ^= mul(k0, Q)
    D[:-2] ^= mul(km1, Q[1:])
    # Verify exact gauge match with jump2: D = omega * D_j2, Q = omega^-1 * Q_j2
    D_j2 = j.prod(a, H)
    if len(b):
        D_j2[2:] ^= j.prod(b, L)
    Q_j2 = j.prod(a, g)
    if len(b):
        Q_j2[2:] ^= mul(b, sq(e[0]))
    j.eq(D, mul(D_j2, omega))
    j.eq(Q, mul(Q_j2, inv_omega))
    return D, Q


def word_tau_two_shear_backward(D, Q):
    """Exact inverse from (D_ag, Q_ag) alone, using tau = [Q0 == 0]."""
    tau = Q[0] == 0
    qstar = np.where(tau, Q[1], Q[0])
    assert qstar.all()
    rstar = I[qstar]
    q1star = np.where(tau, Q[2], Q[1])
    C0 = mul(rstar, D[0])
    C1 = mul(rstar, D[1] ^ mul(C0, q1star))
    C2 = np.where(tau, mul(rstar, D[2] ^ mul(C0, Q[3]) ^ mul(C1, Q[2])), 0)
    km1 = np.where(tau, C0, 0)
    k0 = np.where(tau, C1, C0)
    k1 = np.where(tau, C2 ^ 1, C1)
    # Invert Shear 2:
    at = D[2:].copy()
    at ^= mul(k1, Q[1:])
    at[:-1] ^= mul(k0, Q[2:])
    at[:-2] ^= mul(km1, Q[3:])
    # Invert Shear 1:
    a0 = at[0]
    assert a0.all()
    inv_a0 = I[a0]
    F1_0 = mul(inv_a0, Q[0])
    F1_1 = mul(inv_a0, Q[1] ^ mul(F1_0, at[1]))
    b = Q[2:] ^ j.prod(at, np.stack((F1_0, F1_1)))[2:]
    # Invert Pre-shear:
    a = at.copy()
    a[1:] ^= np.where(tau[None, :], b, 0)
    return a, b


def verify_word_chain(fast=False):
    """Verify word-level tau-two-shear on all 103,078 tape rows across all 13 cuts,
    matching jump2's exact terminal pk and D_K hashes and statistics.
    """
    cohorts = {}
    for name in ('historical', 'directed', 'weighted'):
        src = j.data6()[j.COHORTS[name]]
        if fast and name == 'weighted':
            src = src[-1024:]
        stats = collections.Counter()
        h = j.Hs('pk', 'normalized_D', 'raw_S')
        for pos, u in j.pieces(src, 4096):
            s = u[:70]
            z = np.vstack((j.homogeneous(s.shape[1]), s))
            lev = np.zeros(s.shape[1], np.int32)
            j.move(z, lev, 0, 9, False, stats)
            for k in SITES:
                sel_cut = lev == k
                ids = np.flatnonzero(sel_cut)
                take = np.zeros(s.shape[1], bool)
                stats['full_cut'] += j.pop(sel_cut)
                stats['incomplete_cut'] += j.pop(~sel_cut)
                if len(ids):
                    a, b, e = ag.decode(z[:, ids], k)
                    _, den = j.delta(a, b, e)
                    keep = den != 0
                    take[ids[keep]] = True
                    stats['denominator_zero'] += j.pop(~keep)
                    stats['nonzero_e0_singular_block'] += j.pop((e[0] != 0) & ~keep)
                    if keep.any():
                        ix = ids[keep]
                        a0, b0, e0 = a[:, keep], b[:, keep], e[:, keep]
                        jump = e0[0] == 0
                        stats['block_jump_2'] += j.pop(jump)
                        stats['block_regular'] += j.pop(~jump)
                        stats['jump_2'] += j.pop(jump)
                        stats['jump_1'] += 2 * j.pop(~jump)
                        D, Q = word_tau_two_shear_forward(a0, b0, e0)
                        a_rec, b_rec = word_tau_two_shear_backward(D, Q)
                        j.eq(a_rec, a0); j.eq(b_rec, b0)
                        # Check exact ag match (not just up to scale!) on BOTH regular and h=2
                        for flag, mask_sub in j.groups(jump):
                            d_ref, q_ref, w_ref = ag.forward(a0[:, mask_sub], b0[:, mask_sub], e0[:, mask_sub], 2 if flag else 1)
                            if not flag:
                                d_ref, q_ref, w_ref = ag.forward(d_ref, q_ref, w_ref, 1)
                            j.eq(D[:, mask_sub], d_ref)
                            j.eq(Q[:, mask_sub], q_ref)
                            # Verify A0(D, Q) != 0 reversal selector in ag gauge
                            assert j.A0(d_ref, q_ref).all()
                            z[:, ix[mask_sub]] = ag.encode(d_ref, q_ref, w_ref)
                        lev[ix] = k + 2
                if not take.all():
                    rest = z[:, ~take]; le = lev[~take]
                    j.move(rest, le, k, k + 2, False, stats)
                    z[:, ~take] = rest; lev[~take] = le
            terminal = j.emit(z)
            d = mul(terminal[:36], I[terminal[35]])
            pk = j.stress.divide(j.prod(j.end.P2, terminal[36:]), d)[1]
            y = j.recover(terminal)
            level = j.degree_code(y[1:])
            j.eq(level, lev); j.eq(y, z)
            # Reverse using ONLY A0(D, Q) != 0 on complete cuts
            for k in SITES[::-1]:
                ids = np.flatnonzero(level == k + 2)
                take = np.zeros(s.shape[1], bool)
                if len(ids):
                    D, Q, v = ag.decode(y[:, ids], k + 2)
                    keep = j.A0(D, Q) != 0
                    take[ids[keep]] = True
                    if keep.any():
                        ix = ids[keep]
                        Dk, Qk, vk = D[:, keep], Q[:, keep], v[:, keep]
                        a_rec, b_rec = word_tau_two_shear_backward(Dk, Qk)
                        # Compare against ag.backward
                        jump = Qk[0] == 0
                        for flag, mask_sub in j.groups(jump):
                            if flag:
                                a_ref, b_ref, e_ref = ag.backward(Dk[:, mask_sub], Qk[:, mask_sub], vk[:, mask_sub], 2)
                            else:
                                a1, b1, e1 = ag.backward(Dk[:, mask_sub], Qk[:, mask_sub], vk[:, mask_sub], 1)
                                a_ref, b_ref, e_ref = ag.backward(a1, b1, e1, 1)
                            j.eq(a_rec[:, mask_sub], a_ref)
                            j.eq(b_rec[:, mask_sub], b_ref)
                            y[:, ix[mask_sub]] = ag.encode(a_ref, b_ref, e_ref)
                        level[ix] = k
                if not take.all():
                    rest = y[:, ~take]; le = level[~take]
                    j.move(rest, le, k, k + 2, True, stats)
                    y[:, ~take] = rest; level[~take] = le
            j.move(y, level, 0, 9, True, stats)
            j.eq(y[1:], s); assert not level.any() and (y[0] == 1).all()
            for f, x in zip(h.values(), (pk, d, y[1:])):
                f.update(j.canonical_bytes(x))
        hashes = j.hexes(h)
        if not fast:
            ref = j.rec7('chain')['VERIFIED']['cohorts'][name]
            assert hashes['pk'] == ref['hashes']['pk']
            for key, val in ref['statistics'].items():
                if key.startswith('jump_'):
                    assert val == stats[key], (key, val, stats[key])
            assert stats['block_jump_2'] + stats['block_regular'] + stats['denominator_zero'] + stats['incomplete_cut'] == 13 * len(src)
        cohorts[name] = dict(rows=len(src), stats=dict(stats), hashes=hashes, failed=0)
        print('VERIFIED word_tau_chain', name, len(src), dict(stats), flush=True)
    return cohorts


# ---------------------------------------------------------------------------
# Part 2: Exact 889-qubit quantum gate circuit for tau_pair
# ---------------------------------------------------------------------------

def cswap(s, ctrl, x, y):
    """Controlled 12-bit word swap: 12 CCX = 12 T."""
    for a, b in zip(x, y, strict=True):
        s.cx(b, a)
        s.ccx(ctrl, a, b)
        s.cx(b, a)


def cadd(s, ctrl, src, dst):
    """Controlled 12-bit XOR dst ^= ctrl * src: 12 CCX = 12 T."""
    for a, b in zip(src, dst, strict=True):
        s.ccx(ctrl, a, b)


def cadd_off(s, ctrl, src, dst):
    """Controlled 12-bit XOR dst ^= (1 - ctrl) * src: 12 CCX = 12 T."""
    s.x(ctrl)
    cadd(s, ctrl, src, dst)
    s.x(ctrl)


def masked_move_ctrl(s, ctrl, x, factor, square=False):
    """x <- factor*x (or factor^2*x) on ctrl=1. Measure ctrl*x; caller pays later."""
    v, _ = core.mask(s, ctrl, x)
    core.add(s, v, x)
    (ag.times_square if square else core.xorprod)(s, factor, v, x)
    return s.hmr(v)


def zero_dirty(s, x, dst, dirty):
    """XOR [x == 0] into dst using 10 borrowed dirty qubits (40 CCX, 0 clean ancillas)."""
    n = len(x)
    assert n == 12 and len(dirty) >= n - 2
    g = dirty[:n - 2]
    for q in x:
        s.x(q)
    def vchain():
        for i in range(n - 3, 0, -1):
            s.ccx(x[i + 1], g[i - 1], g[i])
        s.ccx(x[0], x[1], g[0])
        for i in range(1, n - 2):
            s.ccx(x[i + 1], g[i - 1], g[i])
    s.ccx(x[n - 1], g[n - 3], dst)
    vchain()
    s.ccx(x[n - 1], g[n - 3], dst)
    vchain()
    for q in x:
        s.x(q)


def toggle_nz_dirty(s, x, dst, dirty):
    """XOR [x != 0] into dst using 10 borrowed dirty qubits (40 CCX, 0 clean ancillas)."""
    s.x(dst)
    zero_dirty(s, x, dst, dirty)


def not_c_nz(s, x, tau):
    """XOR (not C) & [x != 0] into tau (12 CCX; uses 11 temp ancillas inside zero)."""
    s.x(C)
    s.cx(C, tau)
    zero(s, x, tau, C)
    s.x(C)


def degree2_interpolate(s, K, X, Y):
    """Add truncated degree-2 convolution into Y (length n = m+1) from X (length n):
       Y[j] ^= K[0]*X[j] ^ K[1]*X[j+1] ^ K[2]*X[j+2]   (X[>=n] = 0).
    Uses Vandermonde evaluation on N = n+2 = m+3 points: exact cost 42*(m+3) T, 0 ancillas.
    """
    n = len(X)
    assert len(Y) == n and len(K) == 3 and n >= 2
    N = n + 2
    Xbar = X[::-1]
    Ybar = Y[::-1]
    mat = core.vdm(N)
    # Point p = 0: K(0) = K[0], Xbar(0) = Xbar[0], mat[0][:n] has mat[0][0] == 1.
    ag.spread(s, K[0], Xbar[0], Ybar, mat[0][:n])
    # Points p = 1..N-1: mat[p][0] == 0 and mat[p][1] != 0 always!
    last_x = [0] * (n - 1)
    last_y = [0] * (n - 2)
    last_k1 = 0
    last_k2 = 0
    for p in range(1, N):
        c = mat[p][1]
        assert mat[p][0] == 0 and c
        pows = core.powrow(p, n)
        now_x = pows[1:]
        now_y = [j.M.div(a, c) for a in mat[p][2:n]]
        p2 = j.M.mul(p, p)
        core.fan(s, Xbar[0], Xbar[1:], core.delta(last_x, now_x), True)
        if n > 2:
            core.fan(s, Ybar[1], Ybar[2:], core.delta(last_y, now_y))
        core.axpy(s, K[1], K[0], last_k1 ^ p)
        core.axpy(s, K[2], K[0], last_k2 ^ p2)
        s.apply_linear(Ybar[1], core.ops(c)[::-1])
        core.xorprod(s, K[0], Xbar[0], Ybar[1])
        s.apply_linear(Ybar[1], core.ops(c))
        last_x, last_y, last_k1, last_k2 = now_x, now_y, p, p2
    core.axpy(s, K[1], K[0], last_k1)
    core.axpy(s, K[2], K[0], last_k2)
    core.fan(s, Xbar[0], Xbar[1:], last_x, True)
    if n > 2:
        core.fan(s, Ybar[1], Ybar[2:], last_y)


def shear2_involution(s, d, q, e, t):
    """Self-inverse unified degree-2 Shear 2 at peak <= 889 qubits.

    Entry/exit state:
      - C = full active flag (1 on Regular and Jump2, 0 on Inactive).
      - t = C / q* (0 on Inactive, e0 on Regular, 1/a0 on Jump2).
      - e[0] = Q0 (Regular), 0 (Jump2), e0 (Inactive).
      - e[1] = Q1 (Regular), a0 (Jump2), e1 (Inactive).
      - q[0..m-1] = Q[2..m+1] (Active), B (Inactive).
      - w=e[2], z=e[3] = D0, D1 (Active), e2, e3 (Inactive).
      - d[0] = a0 (Regular fwd) / D2 (Regular bwd) / D2 (Jump2 BOTH!) / a0 (Inactive).
      - d[1..m] = A_tilde[1:] <-> D[3:] on Active, A[1:] on Inactive.
      - Live at entry & exit = 865 (853 + t), 24 spare qubits free!
    """
    a, b, w, z = e
    dirty = q[0][:10]  # disjoint from ancillas and C; m >= 1 guarantees len(q) >= 1
    assert len(q) >= 2

    # 1. L0 = t * w (= C0 on Active, 0 on Inactive). Live: 865 -> 877.
    L0 = s.alloc(12)
    core.xorprod(s, t, w, L0)

    # 2. z ^= L0 * q1* (q1* = e[1] on Reg, q[0] on Jump2). Live: 877 -> 878 (peak 889).
    tau = s.alloc(1)
    zero(s, a, tau, C)
    cswap(s, tau, b, q[0])
    core.xorprod(s, L0, b, z)
    cswap(s, tau, b, q[0])
    zero(s, a, tau, C)
    s.release(tau)

    # 3. L1 = t * z (= C1 on Active, 0 on Inactive). Live: 877 -> 889.
    L1 = s.alloc(12)
    core.xorprod(s, t, z, L1)

    # 4. Adjust d[0] ^= L0*q[1] ^ L1*q[0] (on Jump2, d[0] becomes a0 * C2).
    core.xorprod(s, L0, q[1], d[0])
    core.xorprod(s, L1, q[0], d[0])

    # 5. Temporarily erase L1 with HMR (0 T; t=0 on C=0). Live: 889 -> 877.
    debt_L1 = s.hmr(L1, release=True)
    core.pay12(s, t, z, debt_L1)
    s.settle(debt_L1)

    # 6. Park w (e2 on C=0) into t, HMR-zero w in place (release=False), pay debt_w.
    #    w (12 data wires) becomes clean-zero workspace for L2 without calling release on data wires.
    cadd_off(s, C, w, t)
    debt_w = s.hmr(w, release=False)
    tau = s.alloc(1)
    zero(s, a, tau, C)
    cswap(s, tau, a, b)
    core.pay12(s, a, L0, debt_w)
    s.x(C)
    for mid, ti in zip(debt_w, t):
        s.pay_cz(mid, C, ti)
    s.x(C)
    s.settle(debt_w)
    cswap(s, tau, a, b)

    # 7. Swap C <-> tau using C_act = [L0 != 0] so mt fits at anc <= 36, compute L2 = w = tau*t*d[0].
    s.swap([C], [tau])  # C = tau, tau = C_act
    zero(s, L0, tau)
    s.x(tau)
    s.release(tau)  # anc: 25 -> 24 (free = 12)
    mt, done_mt = core.mask(s, C, t)  # anc: 24 -> 36
    L2 = w
    core.xorprod(s, mt, d[0], L2)
    done_mt()  # anc: 36 -> 24

    # 8. Prepare (R_A, R_B) = (L0, L2): on Jump2 add 1 to L2, restore C = C_act, swap -> (C2^1, C0).
    s.cx(C, L2[0])
    c_tmp = s.alloc(1)
    zero(s, L0, c_tmp)
    s.x(c_tmp)
    s.swap([C], [c_tmp])  # C = C_act, c_tmp = tau
    cswap(s, c_tmp, L0, L2)
    R_A, R_B = L0, L2
    zero(s, a, c_tmp, C)
    s.release(c_tmp)  # anc: 25 -> 24

    # 9. Move e2 from t -> R_B on C=0, recompute R_C = t * z (= C1), move e2 R_B -> t.
    cadd_off(s, C, t, R_B)
    cadd_off(s, C, R_B, t)
    R_C = s.alloc(12)  # anc: 24 -> 36
    core.xorprod(s, t, z, R_C)
    cadd_off(s, C, R_B, t)
    cadd_off(s, C, t, R_B)

    # 10. Toggle C -> c_reg via dirty-ancilla [R_B != 0] (0 clean ancillas, peak 889!).
    toggle_nz_dirty(s, R_B, C, dirty)

    # Unadjust d[0]: temporarily put C0 into R_B on both Reg and Jump2.
    cswap(s, C, R_A, R_B)
    core.xorprod(s, R_B, q[1], d[0])
    core.xorprod(s, R_C, q[0], d[0])
    cswap(s, C, R_A, R_B)

    # 11. Swap R_A <-> R_C on c_reg so (R_A, R_C, R_B) = (k1, k0, km1) on ALL branches!
    cswap(s, C, R_A, R_C)
    degree2_interpolate(s, [R_A, R_C, R_B], [b] + q, d)
    cswap(s, C, R_A, R_C)

    # 12. Fix d[0] on Jump2 from a0 -> C2*a0 using R_A (= C2^1 on Jump2, 0 on Reg & Inact!).
    cswap(s, C, R_A, R_B)
    core.xorprod(s, R_A, b, d[0])
    cswap(s, C, R_A, R_B)

    # Restore C -> full active flag.
    toggle_nz_dirty(s, R_B, C, dirty)

    # Erase R_C (= C1) cleanly by temporarily moving e2 t -> R_B on C=0.
    cadd_off(s, C, t, R_B)
    cadd_off(s, C, R_B, t)
    debt_RC = s.hmr(R_C, release=True)  # anc: 36 -> 24
    core.pay12(s, t, z, debt_RC)
    s.settle(debt_RC)
    cadd_off(s, C, R_B, t)
    cadd_off(s, C, t, R_B)

    # Restore (L0, L2), swap C <-> tau using C_act = [L0 != 0], erase L2 = w in place.
    tau = s.alloc(1)
    zero(s, a, tau, C)
    cswap(s, tau, R_A, R_B)
    L0, L2 = R_A, R_B  # L2 is w again!
    s.cx(tau, L2[0])
    s.swap([C], [tau])  # C = tau, tau = C_act
    zero(s, L0, tau)
    s.x(tau)
    s.release(tau)  # anc: 25 -> 24

    debt_L2 = s.hmr(L2, release=False)  # w is clean zero again!
    mt, done_mt = core.mask(s, C, t)  # anc: 24 -> 36
    core.pay12(s, mt, d[0], debt_L2)
    s.settle(debt_L2)

    # Restore d[0] on Jump2 from C2*a0 -> D2 using clean-zero w as mL1 = mt*z workspace!
    core.xorprod(s, mt, z, w)
    core.xorprod(s, w, q[0], d[0])
    debt_mL1 = s.hmr(w, release=False)
    core.pay12(s, mt, z, debt_mL1)
    s.settle(debt_mL1)
    done_mt()  # anc: 36 -> 24

    mL0, done_mL0 = core.mask(s, C, L0)  # anc: 24 -> 36
    core.xorprod(s, mL0, q[1], d[0])
    done_mL0()  # anc: 36 -> 24

    # Restore C = C_act (keeping c_tmp = tau), restore w in place, unpark t, restore z, erase L0.
    c_tmp = s.alloc(1)
    zero(s, L0, c_tmp)
    s.x(c_tmp)
    s.swap([C], [c_tmp])  # C = C_act, c_tmp = tau
    cswap(s, c_tmp, a, b)
    core.xorprod(s, a, L0, w)
    cswap(s, c_tmp, a, b)
    cadd_off(s, C, t, w)
    cadd_off(s, C, w, t)

    cswap(s, c_tmp, b, q[0])
    core.xorprod(s, L0, b, z)
    cswap(s, c_tmp, b, q[0])
    zero(s, a, c_tmp, C)
    s.release(c_tmp)  # anc: 25 -> 24
    debt_L0 = s.hmr(L0, release=True)  # anc: 24 -> 12
    core.pay12(s, t, w, debt_L0)
    s.settle(debt_L0)
    return t


def tau_pair(s, d, q, e, p, back):
    """Unified reversible 2-degree circuit covering BOTH regular (1,1) and h=2 jumps.

    Port matches max_hmr/check.py:
      - d: m+1 words, q: m words, e: 4 words (a, b, w, z)
      - C = qubit 852: 1 iff (degree == m and Delta != 0), 0 on bypass (Delta=0,
        incomplete cut, or genuine zero branch).
      - p: 12-bit carried packet C/A0 (fwd) or C/D0 (bwd).
      - Returns updated packet C/D0 (fwd) or C/A0 (bwd), plus per-stage T ledger.
    """
    a, b, w, z = e
    ledger = {}

    def bill(name, fn, *args, **kwargs):
        old = s.t_count()
        val = fn(*args, **kwargs)
        ledger[name] = ledger.get(name, 0) + (s.t_count() - old)
        return val

    if not back:
        u = p
        # Stage 1: tau = C * [e0 == 0], C -> c_reg, pre-shear A_tilde = A + tau*z*B, release tau.
        def pre_and_tau():
            tau = s.alloc(1)
            zero(s, a, tau, C)
            s.cx(tau, C)  # C = c_reg
            for src, dst in zip(q, d[1:], strict=True):
                cadd(s, tau, src, dst)
            not_c_nz(s, u, tau)
            s.release(tau)
        bill('pre_shear_and_tau', pre_and_tau)

        def first_head():
            t = core.reciprocal(s, a)  # controlled by C = c_reg (anc: 12 -> 24, peak 31)
            debt1 = core.masked_move(s, b, t, True)  # controlled by C = c_reg (peak 36)
            s.swap(a, t)
            tau = s.alloc(1)
            not_c_nz(s, u, tau)  # peak 25 + 11 = 36
            cswap(s, tau, b, t)
            cadd(s, tau, d[0], b)
            s.cx(tau, C)  # C = full active flag
            zero(s, a, tau, C)  # peak 36
            s.release(tau)
            return t, debt1
        t, debt1 = bill('first_head', first_head)

        # Stage 2: Shear 1 (unmodified max_hmr high() handles BOTH regular and h=2!).
        bill('shear1_high', core.high, s, d, q, a, b, u, t, False)

        # Stage 3: Middle update (diagonal, carry, denominator, first_clear on c_reg).
        def middle_diag_carry():
            tau_m = s.alloc(1)
            zero(s, a, tau_m, C)
            s.cx(tau_m, C)  # C = c_reg
            not_c_nz(s, u, tau_m)
            s.release(tau_m)
            core.diagonal(s, a, t, w, z, False)
            core.pay(s, debt1, t, b, True)
            core.carry(s, b, q, t, w, z, False)
        bill('middle_diag_carry', middle_diag_carry)

        def middle_denom_clear():
            tau_m = s.alloc(1)
            not_c_nz(s, u, tau_m)
            cswap(s, tau_m, u, t)  # Jump2: u -> 0, t -> 1/a0 = r*
            not_c_nz(s, t, tau_m)
            s.release(tau_m)
            dz = core.denominator(s, d, u, w, z, False)
            core.reciprocal(s, d[0], u)
            cz, done = core.mask(s, C, z)
            core.pay(s, dz, d[0], cz)
            done()
        bill('middle_denom_clear', middle_denom_clear)

        # Stage 4: Unified second head (Regular + Jump2) + clear v before Shear 2.
        def second_head():
            tau_s = s.alloc(1)
            not_c_nz(s, t, tau_s)
            # Jump2: d[0] ^= a0 -> 0; rotate (a=e1, w=e2, z=e3, d[0]=0) -> (0, e1, e2, e3).
            cadd(s, tau_s, b, d[0])
            cswap(s, tau_s, d[0], z)
            cswap(s, tau_s, z, w)
            cswap(s, tau_s, w, a)
            s.cx(tau_s, C)  # C = full active flag
            zero(s, a, tau_s, C)
            s.release(tau_s)
            # Unified reciprocal & pivot on w, z (anc: 12 -> 24, peak 36).
            v = core.reciprocal(s, w)
            debt2 = core.masked_move(s, z, v, True)
            s.swap(w, v)
            core.pa.on_bypass(s, w, v)
            core.pay(s, debt2, v, z, True)
            # Swap C <-> tau (using C_act = [v != 0]) so Jump2 d[0] -> D2 runs at peak 36!
            tau_s = s.alloc(1)
            zero(s, a, tau_s, C)
            s.swap([C], [tau_s])  # C = tau, tau_s = C_act
            zero(s, v, tau_s)
            s.x(tau_s)
            s.release(tau_s)
            # Jump2: d[0] = e3 -> D2 = w^2 * e3 + v * z^2 (controlled by C = tau).
            debt_d0 = core.masked_move(s, d[0], w, True)
            md0, done_d0 = core.mask(s, C, d[0])
            core.pay(s, debt_d0, v, md0, True)
            done_d0()
            tv, done_tv = core.mask(s, C, v)
            ag.times_square(s, z, tv, d[0])
            done_tv()
            # Restore C = C_act and clear v so 24 spare qubits free for Shear 2!
            c_tmp = s.alloc(1)
            zero(s, v, c_tmp)
            s.x(c_tmp)
            s.swap([C], [c_tmp])  # C = C_act, c_tmp = tau
            zero(s, a, c_tmp, C)
            s.release(c_tmp)
            core.reciprocal(s, w, v)
        bill('second_head', second_head)

        # Stage 5: Unified degree-2 Shear 2 involution (peak = 889).
        t = bill('shear2_involution', shear2_involution, s, d, q, e, t)

        # Stage 6: Clear t = C/q* and remake output packet v = C/D0.
        def close_packets():
            tau_c = s.alloc(1)
            zero(s, a, tau_c, C)
            cswap(s, tau_c, a, b)
            core.reciprocal(s, a, t)
            cswap(s, tau_c, a, b)
            zero(s, a, tau_c, C)
            s.release(tau_c)
            return core.reciprocal(s, w)
        v = bill('close_packets', close_packets)
        return v, ledger

    # ---------------- BACKWARD PASS (exact inverse from D, Q, p', C only) ----------------
    v = p

    def open_packets_back():
        tau_c = s.alloc(1)
        zero(s, a, tau_c, C)
        cswap(s, tau_c, a, b)
        t = core.reciprocal(s, a)  # t = C / q*
        cswap(s, tau_c, a, b)
        zero(s, a, tau_c, C)
        s.release(tau_c)
        core.reciprocal(s, w, v)  # clear v so 24 spare qubits free for Shear 2
        return t
    t = bill('open_packets', open_packets_back)

    # Stage 5 (inverse = exact same involution!).
    t = bill('shear2_involution', shear2_involution, s, d, q, e, t)

    # Stage 4 inverse: undo second head (remake v, invert d[0] D2 -> e3, close head, unrotate).
    def second_head_back():
        v_loc = core.reciprocal(s, w)  # anc: 12 -> 24
        # Swap C <-> tau (using C_act = [v_loc != 0]) so Jump2 d[0] -> e3 runs at peak 36!
        tau_s = s.alloc(1)
        zero(s, a, tau_s, C)
        s.swap([C], [tau_s])  # C = tau, tau_s = C_act
        zero(s, v_loc, tau_s)
        s.x(tau_s)
        s.release(tau_s)
        # Invert Jump2 d[0] = D2 -> e3 (controlled by C = tau).
        tv, done_tv = core.mask(s, C, v_loc)
        ag.times_square(s, z, tv, d[0])
        done_tv()
        debt_d0 = core.masked_move(s, d[0], v_loc, True)
        md0, done_d0 = core.mask(s, C, d[0])
        core.pay(s, debt_d0, w, md0, True)
        done_d0()
        # Restore C = C_act.
        c_tmp = s.alloc(1)
        zero(s, v_loc, c_tmp)
        s.x(c_tmp)
        s.swap([C], [c_tmp])  # C = C_act, c_tmp = tau
        zero(s, a, c_tmp, C)
        s.release(c_tmp)
        # Park w=e2 into v_loc on C=0 before close_head (so w=0 on C=0!).
        core.pa.on_bypass(s, w, v_loc)
        core.pay(s, core.masked_move(s, z, v_loc, True), w, z, True)
        s.swap(w, v_loc)
        core.reciprocal(s, w, v_loc)  # anc: 24 -> 12
        # Switch C -> c_reg and unrotate Jump2 (0, e1, e2, e3) -> (e1, e2, e3, 0), d[0] ^= a0.
        tau_s = s.alloc(1)
        zero(s, a, tau_s, C)
        s.cx(tau_s, C)
        cswap(s, tau_s, w, a)
        cswap(s, tau_s, z, w)
        cswap(s, tau_s, d[0], z)
        cadd(s, tau_s, b, d[0])
        not_c_nz(s, t, tau_s)
        s.release(tau_s)
    bill('second_head', second_head_back)

    # Stage 3 inverse: first_make, denominator, cswap(u, t), carry, diagonal.
    def middle_denom_make_back():
        u = core.reciprocal(s, d[0])  # controlled by C = c_reg
        core.denominator(s, d, u, w, z, True)
        tau_m = s.alloc(1)
        not_c_nz(s, t, tau_m)
        cswap(s, tau_m, u, t)  # Jump2: u -> 1/a0, t -> 0
        not_c_nz(s, u, tau_m)
        s.release(tau_m)
        return u
    u = bill('middle_denom_make', middle_denom_make_back)

    def middle_carry_diag_back():
        core.carry(s, b, q, t, w, z, True)
        core.diagonal(s, a, t, w, z, True)
        tau_m = s.alloc(1)
        not_c_nz(s, u, tau_m)
        s.cx(tau_m, C)  # C = full active flag
        zero(s, a, tau_m, C)
        s.release(tau_m)
    bill('middle_carry_diag', middle_carry_diag_back)

    # Stage 2 inverse: Shear 1 (unmodified max_hmr high()!).
    bill('shear1_high', core.high, s, d, q, a, b, u, t, False)

    # Stage 1 inverse: close first head and undo pre-shear.
    def first_head_and_pre_back():
        tau = s.alloc(1)
        zero(s, a, tau, C)
        s.cx(tau, C)  # C = c_reg
        cadd(s, tau, d[0], b)
        cswap(s, tau, b, t)
        not_c_nz(s, u, tau)
        s.release(tau)  # anc: 25 -> 24 so masked_move fits at peak 36!
        core.pay(s, core.masked_move(s, b, t, True), a, b, True)
        s.swap(a, t)
        core.reciprocal(s, a, t)  # anc: 24 -> 12
        tau = s.alloc(1)
        not_c_nz(s, u, tau)
        for src, dst in zip(q, d[1:], strict=True):
            cadd(s, tau, src, dst)
        s.cx(tau, C)  # C = full active flag
        zero(s, a, tau, C)
        s.release(tau)
    bill('first_head_and_pre', first_head_and_pre_back)

    return u, ledger


# ---------------------------------------------------------------------------
# Verification harnesses: unit primitives, stress suite, and 103,078-row sites
# ---------------------------------------------------------------------------

def verify_zero_dirty():
    """Exhaustively test zero_dirty over all 4096 values of x with nontrivial dirty bits."""
    x = np.arange(4096, dtype=np.uint16)
    dirty = ((x * 2653 + 137) % 4096).astype(np.uint16)
    dst_init = ((x >> 5) & 1).astype(np.uint16)
    n = len(x)
    init = core.bitpack(x) + core.bitpack(dirty) + [core.bitpack(dst_init)[0]]
    s = core.pa.g.ExactGateSim(init, n, 0, 25)
    orig = s.v.copy()
    zero_dirty(s, list(range(12)), 24, list(range(12, 22)))
    assert s.t_count() == 40 and s.peak == 25 and s.next_mid == 0
    assert s.v[:24] == orig[:24]
    expected_dst = dst_init ^ (x == 0).astype(np.uint16)
    assert s.v[24] == core.bitpack(expected_dst)[0]
    zero_dirty(s, list(range(12)), 24, list(range(12, 22)))
    assert s.v == orig and s.phase == 0
    print('VERIFIED zero_dirty', n, 40, s.peak, flush=True)
    return dict(rows=n, T=40, clean_ancillas=0, peak_Q=25, failed=0)


def run_gate_batch(before, after, flag, p_in, p_out, m):
    """Run tau_pair forward + phase_probe + backward on one batch at site m."""
    n = len(flag)
    words, steps = core.wire_layout()
    d, q, e = steps[m]
    f = core.bitpack(flag.astype(np.uint16))[0]
    s = core.pa.g.ExactGateSim(core.pack(before.T) + [f], n, 36, 853)
    orig = s.v.copy()
    pins = list(range(853, 865))
    p = core.aligned(s, core.make(s, d[0]), pins)
    core.equal(s, [p], p_in[None, :])
    setup = s.t_count()
    assert setup == 69
    r, lf = tau_pair(s, d, q, e[:4], p, False)
    r = core.aligned(s, r, pins)
    core.equal(s, words, after.T)
    core.equal(s, [r], p_out[None, :])
    assert s.v[C] == f and s.phase == 0 and s.hmr_checked_lanes == s.next_mid * n
    fw, mid, ops = s.t_count(), s.next_mid, s.ops.copy()
    phase = ag.phase_probe(s, 865)
    aft = s.ops.copy()
    p_back, lb = tau_pair(s, d, q, e[:4], r, True)
    p_back = core.aligned(s, p_back, pins)
    core.equal(s, [p_back], p_in[None, :])
    assert s.v[:853] == orig[:853] and s.phase == phase
    cost_b = s.t_count() - fw
    core.clear(s, d[0], p_back)
    rev = s.t_count() - fw
    meas = ag.measurement(s, orig, phase, ops, mid, n, fw, rev, aft)
    assert s.peak <= 889 and rev - cost_b == 39, (s.peak, rev - cost_b)
    inside_f, inside_b = fw - setup, cost_b
    assert inside_f == sum(lf.values()) and inside_b == sum(lb.values())
    return meas, inside_f, inside_b, lf, lb


def verify_stress_circuit(m=9):
    """Test tau_pair on forced h=2 (all 4095 e1 != 0), forced Delta=0 (all 4095 e0 != 0),
    genuine zero branches (A0=0, E=0, all-zero), and regular (1,1) lanes.
    """
    q = 4095
    rng = np.random.default_rng(99843)
    # Build 4 blocks:
    # 0: 4095 forced jump2 (e0=0, e1=1..4095, Delta!=0, C=1)
    # 1: 4095 forced singular (e0=1..4095, Delta=0, C=0)
    # 2: 2048 regular (1,1) (e0!=0, Delta!=0, C=1)
    # 3: 512 genuine zero/inactive branches (A0=0, E=0, all-zero, random C=0)
    n0, n1, n2, n3 = q, q, 2048, 512
    N = n0 + n1 + n2 + n3
    _, steps = core.wire_layout()
    d_reg, q_reg, e_reg = steps[m]
    D_reg, Q_reg, _ = steps[m + 2]
    ix = lambda regs: [r[0] // 12 for r in regs]

    before = rng.integers(0, 4096, size=(N, 71), dtype=np.uint16)
    flag = np.zeros(N, dtype=np.uint16)

    # Block 0: forced h=2 jump
    sl0 = slice(0, n0)
    a0 = rng.integers(0, 4096, size=(m + 1, n0), dtype=np.int32)
    a0[0] = np.arange(1, q + 1)
    b0 = rng.integers(0, 4096, size=(m, n0), dtype=np.int32)
    e0 = rng.integers(0, 4096, size=(4, n0), dtype=np.int32)
    e0[0] = 0; e0[1] = np.arange(q, 0, -1)
    assert j.delta(a0, b0, e0)[1].all()
    before[np.ix_(np.arange(0, n0), ix(d_reg + q_reg + e_reg[:4]))] = np.vstack((a0, b0, e0)).T
    flag[sl0] = 1

    # Block 1: forced Delta=0 with e0 != 0
    sl1 = slice(n0, n0 + n1)
    a1 = rng.integers(0, 4096, size=(m + 1, n1), dtype=np.int32)
    a1[0] = np.arange(1, q + 1)
    b1 = rng.integers(0, 4096, size=(m, n1), dtype=np.int32)
    e1 = rng.integers(0, 4096, size=(4, n1), dtype=np.int32)
    e1[0] = np.arange(1, q + 1)
    de1 = j.delta(a1, b1, e1)[1]
    e1[2] ^= mul(de1, I[mul(sq(a1[0]), e1[0])])
    assert not j.delta(a1, b1, e1)[1].any()
    before[np.ix_(np.arange(n0, n0 + n1), ix(d_reg + q_reg + e_reg[:4]))] = np.vstack((a1, b1, e1)).T
    flag[sl1] = 0

    # Block 2: regular (1,1)
    sl2 = slice(n0 + n1, n0 + n1 + n2)
    a2 = rng.integers(0, 4096, size=(m + 1, n2), dtype=np.int32)
    a2[0] = rng.integers(1, 4096, size=n2)
    b2 = rng.integers(0, 4096, size=(m, n2), dtype=np.int32)
    e2 = rng.integers(0, 4096, size=(4, n2), dtype=np.int32)
    e2[0] = rng.integers(1, 4096, size=n2)
    de2 = j.delta(a2, b2, e2)[1]
    zero_d = de2 == 0
    e2[2, zero_d] ^= 1
    assert j.delta(a2, b2, e2)[1].all()
    before[np.ix_(np.arange(n0 + n1, n0 + n1 + n2), ix(d_reg + q_reg + e_reg[:4]))] = np.vstack((a2, b2, e2)).T
    flag[sl2] = 1

    # Block 3: genuine zero branches (all-zero, A0=0, E=0, random C=0)
    idx3 = np.arange(n0 + n1 + n2, N)
    before[idx3[:128]] = 0  # literally all-zero rows
    before[idx3[128:256], ix(d_reg)[0]] = 0  # A0 == 0 with nonzero rest
    before[np.ix_(idx3[256:384], ix(e_reg[:4]))] = 0  # E[:4] == 0 with nonzero A, B
    flag[idx3] = 0

    after = before.copy()
    p_in = np.zeros(N, dtype=np.uint16)
    p_out = np.zeros(N, dtype=np.uint16)
    act = np.flatnonzero(flag)
    A_act = before[np.ix_(act, ix(d_reg))].T.astype(np.int32)
    B_act = before[np.ix_(act, ix(q_reg))].T.astype(np.int32)
    E_act = before[np.ix_(act, ix(e_reg[:4]))].T.astype(np.int32)
    D_act, Q_act = word_tau_two_shear_forward(A_act, B_act, E_act)
    after[np.ix_(act, ix(D_reg + Q_reg))] = np.vstack((D_act, Q_act)).T
    p_in[act] = I[A_act[0]]
    p_out[act] = I[D_act[0]]

    meas, inf, inb, lf, lb = run_gate_batch(before, after, flag, p_in, p_out, m)
    print(f'VERIFIED stress m={m} N={N} h2={n0} sing={n1} reg={n2} zero={n3} inside=({inf},{inb}) peak={meas["peak_Q"]}', flush=True)
    return dict(
        m=m, rows=N, forced_jump2=n0, forced_delta_zero=n1, regular=n2, zero_branches=n3,
        inside_fwd=inf, inside_back=inb, peak_Q=meas['peak_Q'],
        HMR_forward=meas['HMR_forward'], HMR_return=meas['HMR_return'],
        sign_lane_pairs=meas['sign_lane_pairs'], forward_parts=lf, return_parts=lb,
        failed_values=0, failed_phases=0, unclean_scratch=0,
    )


def verify_tape_sites(fast=False):
    """Run tau_pair across all 13 odd cuts m = 9..33 on all 103,078 tape rows
    (batched to stay well under 295 MB commit and 400 MB RSS).
    """
    src = j.data6()
    if fast:
        src = np.vstack((src[:512], src[102400:]))  # 512 weighted + 14 historical + 664 directed = 1190
    N = len(src)
    _, steps = core.wire_layout()
    ix = lambda regs: [r[0] // 12 for r in regs]

    # Maintain exact full-residual state z (71 words) and degree lev across cuts
    # so every real regular (1,1), every real h=2 jump, every Delta=0, and every
    # incomplete cut at each site m = 9..33 is exercised on genuinely reachable states!
    z_all = np.ones((N, 71), dtype=np.uint16)
    z_all[:, 1:] = src[:, :70]
    lev_all = np.zeros(N, dtype=np.int32)
    stats = collections.Counter()
    for pos, u in j.pieces(z_all, 4096):
        w = u.copy()
        le = lev_all[pos:pos + w.shape[1]].copy()
        j.move(w, le, 0, 9, False, stats)
        z_all[pos:pos + w.shape[1]] = w.T
        lev_all[pos:pos + w.shape[1]] = le

    batch_size = 32768
    sites = {}
    for m in SITES:
        d_reg, q_reg, e_reg = steps[m]
        D_reg, Q_reg, _ = steps[m + 2]
        in_pos = ix(d_reg + q_reg + e_reg[:4])
        out_pos = ix(D_reg + Q_reg)
        rest_pos = ix(e_reg[4:])

        h_in, h_out, h_ctrl = j.Hs('in', 'out', 'ctrl').values()
        tot_active = tot_reg = tot_h2 = tot_sing = tot_incomp = 0
        tot_signs = tot_hmr_f = tot_hmr_b = 0
        peak_Q = 0
        inside_f = inside_b = None
        lf_ref = lb_ref = None

        for pos in range(0, N, batch_size):
            end = min(N, pos + batch_size)
            bn = end - pos
            z_b = z_all[pos:end].T.astype(np.int32)
            lev_b = lev_all[pos:end].copy()

            sel_cut = lev_b == m
            ids = np.flatnonzero(sel_cut)
            flag = np.zeros(bn, dtype=np.uint16)
            p_in = np.zeros(bn, dtype=np.uint16)
            p_out = np.zeros(bn, dtype=np.uint16)

            # Put ALL rows in canonical wire_layout(m) positions:
            # - On lev == m: exact (A, B, E[:4], E[4:]) in (d_reg, q_reg, e_reg[:4], e_reg[4:])
            # - On lev < m: genuine occupied words with d_reg[0] == 0 (genuine zero A0!)
            before = np.zeros((bn, 71), dtype=np.uint16)
            if len(ids):
                a, b, e = ag.decode(z_b[:, ids], m)
                before[np.ix_(ids, in_pos)] = np.vstack((a, b, e[:4])).T
                if len(rest_pos):
                    before[np.ix_(ids, rest_pos)] = e[4:].T
                _, den = j.delta(a, b, e)
                keep = den != 0
                tot_sing += j.pop(~keep)
                if keep.any():
                    ix_k = ids[keep]
                    ak, bk, ek = a[:, keep], b[:, keep], e[:, keep]
                    jump = ek[0] == 0
                    tot_h2 += j.pop(jump)
                    tot_reg += j.pop(~jump)
                    flag[ix_k] = 1
                    p_in[ix_k] = I[ak[0]]

            incomp = np.flatnonzero(~sel_cut)
            tot_incomp += len(incomp)
            if len(incomp):
                # Genuine zero-A0 inactive lanes: keep real state bytes in non-A0 slots!
                before[incomp, 1:] = z_b[1:, incomp].T
                before[incomp, d_reg[0][0] // 12] = 0

            after = before.copy()
            act = np.flatnonzero(flag)
            tot_active += len(act)
            if len(act):
                A_act = before[np.ix_(act, ix(d_reg))].T.astype(np.int32)
                B_act = before[np.ix_(act, ix(q_reg))].T.astype(np.int32)
                E_act = before[np.ix_(act, ix(e_reg[:4]))].T.astype(np.int32)
                D_act, Q_act = word_tau_two_shear_forward(A_act, B_act, E_act)
                after[np.ix_(act, out_pos)] = np.vstack((D_act, Q_act)).T
                p_out[act] = I[D_act[0]]

            meas, inf, inb, lf, lb = run_gate_batch(before, after, flag, p_in, p_out, m)
            if inside_f is None:
                inside_f, inside_b, lf_ref, lb_ref = inf, inb, lf, lb
            else:
                assert (inf, inb) == (inside_f, inside_b) and lf == lf_ref and lb == lb_ref
            peak_Q = max(peak_Q, meas['peak_Q'])
            tot_signs += meas['sign_lane_pairs']
            tot_hmr_f = meas['HMR_forward']
            tot_hmr_b = meas['HMR_return']

            h_in.update(j.canonical_bytes(before))
            h_out.update(j.canonical_bytes(after))
            h_ctrl.update(j.canonical_bytes(flag))

            # Advance z_all, lev_all for next cut using exact ag / jump2 state
            take = flag.astype(bool)
            if take.any():
                ix_t = np.flatnonzero(take)
                a_t, b_t, e_t = ag.decode(z_b[:, ix_t], m)
                jump = e_t[0] == 0
                for fl, sub in j.groups(jump):
                    d_n, q_n, w_n = ag.forward(a_t[:, sub], b_t[:, sub], e_t[:, sub], 2 if fl else 1)
                    if not fl:
                        d_n, q_n, w_n = ag.forward(d_n, q_n, w_n, 1)
                    # Cross-check gate output words match ag state!
                    j.eq(after[np.ix_(ix_t[sub], out_pos)].T, np.vstack((d_n, q_n)))
                    z_b[:, ix_t[sub]] = ag.encode(d_n, q_n, w_n)
                lev_b[ix_t] = m + 2
            if not take.all():
                rest_z = z_b[:, ~take]; rest_l = lev_b[~take]
                j.move(rest_z, rest_l, m, m + 2, False, stats)
                z_b[:, ~take] = rest_z; lev_b[~take] = rest_l
            z_all[pos:end] = z_b.T
            lev_all[pos:end] = lev_b
            del before, after, z_b, lev_b

        assert tot_signs == (tot_hmr_f + tot_hmr_b) * N
        ref_pair = 84 * m + 1192
        sites[str(m)] = dict(
            m=m, rows=N, active=tot_active, regular=tot_reg, jump2=tot_h2,
            delta_zero=tot_sing, incomplete_cut=tot_incomp,
            inside_fwd=inside_f, inside_back=inside_b,
            prior_max_hmr_inside_each=ref_pair,
            delta_vs_max_hmr_fwd=inside_f - ref_pair,
            delta_vs_max_hmr_back=inside_b - ref_pair,
            peak_Q=peak_Q, HMR_forward=tot_hmr_f, HMR_return=tot_hmr_b,
            sign_lane_pairs=tot_signs,
            forward_parts=lf_ref, return_parts=lb_ref,
            input_hash=h_in.hexdigest(), output_hash=h_out.hexdigest(), control_sha=h_ctrl.hexdigest(),
            failed_values=0, failed_phases=0, unclean_scratch=0,
        )
        print(f'VERIFIED site m={m:2d} N={N} act={tot_active} (reg={tot_reg}, h2={tot_h2}, sing={tot_sing}, inc={tot_incomp}) '
              f'inside=({inside_f},{inside_b}) vs max_hmr={ref_pair} peak={peak_Q}', flush=True)
        gc.collect()

    # Check terminal hash matches certified chain on full run!
    if not fast:
        for name in ('historical', 'directed', 'weighted'):
            sl = j.COHORTS[name]
            h_pk = j.Hs('pk')['pk']
            for pos, u in j.pieces(z_all[sl], 4096):
                term = j.emit(u)
                d = mul(term[:36], I[term[35]])
                pk = j.stress.divide(j.prod(j.end.P2, term[36:]), d)[1]
                h_pk.update(j.canonical_bytes(pk))
            ref_pk = j.rec7('chain')['VERIFIED']['cohorts'][name]['hashes']['pk']
            assert h_pk.hexdigest() == ref_pk, (name, h_pk.hexdigest(), ref_pk)
        print('VERIFIED terminal pk hashes across all 3 cohorts!', flush=True)
    return sites


def save(name, obj):
    (HERE / name).write_text(
        json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2) + '\n',
        encoding='utf-8',
    )


def main():
    j.check7()
    fast = '--fast' in sys.argv
    nogo = verify_algebraic_nogo_and_witnesses()
    print('VERIFIED algebraic_nogo', nogo['l0_eq_l1_witness'], flush=True)
    zd = verify_zero_dirty()
    word_cohorts = verify_word_chain(fast=fast)
    stress_m3 = verify_stress_circuit(m=3)
    stress_m9 = verify_stress_circuit(m=9)
    sites = verify_tape_sites(fast=fast)

    # Check exact linear law in m!
    ms = list(SITES)
    fwds = [sites[str(m)]['inside_fwd'] for m in ms]
    bwds = [sites[str(m)]['inside_back'] for m in ms]
    slope_f = (fwds[-1] - fwds[0]) // (ms[-1] - ms[0])
    const_f = fwds[0] - slope_f * ms[0]
    slope_b = (bwds[-1] - bwds[0]) // (ms[-1] - ms[0])
    const_b = bwds[0] - slope_b * ms[0]
    assert all(f == slope_f * m + const_f for m, f in zip(ms, fwds)), (slope_f, const_f, fwds)
    assert all(b == slope_b * m + const_b for m, b in zip(ms, bwds)), (slope_b, const_b, bwds)

    tot_fwd = sum(fwds)
    tot_bwd = sum(bwds)
    tot_both = tot_fwd + tot_bwd
    max_hmr_both = sum(2 * (84 * m + 1192) for m in ms)
    assert max_hmr_both == 76856
    remask_both = 76856 + 13 * 12 + 26 * 273  # 84110
    units_both = 76856 + 13 * 12 + 52 * (104 + 68)  # 85956

    agg = dict(
        sites=len(ms),
        rows_per_site=sites['9']['rows'],
        inside_fwd_law=f'{slope_f}*m+{const_f}',
        inside_back_law=f'{slope_b}*m+{const_b}',
        forward_inside_T=tot_fwd,
        return_inside_T=tot_bwd,
        both_inside_T=tot_both,
        prior_max_hmr_both_inside_T=max_hmr_both,
        delta_vs_max_hmr_both_inside_T=tot_both - max_hmr_both,
        linear_extra_vs_max_hmr_both_T=2 * (slope_f - 84) * sum(ms),
        const_extra_vs_max_hmr_both_T=(tot_both - max_hmr_both) - 2 * (slope_f - 84) * sum(ms),
        total_active=sum(sites[str(m)]['active'] for m in ms),
        total_regular=sum(sites[str(m)]['regular'] for m in ms),
        total_jump2_absorbed_in_gates=sum(sites[str(m)]['jump2'] for m in ms),
        total_delta_zero=sum(sites[str(m)]['delta_zero'] for m in ms),
        total_incomplete_cut=sum(sites[str(m)]['incomplete_cut'] for m in ms),
        peak_Q=max(sites[str(m)]['peak_Q'] for m in ms),
        sign_lane_pairs=sum(sites[str(m)]['sign_lane_pairs'] for m in ms),
        HMR_both=sum(sites[str(m)]['HMR_forward'] + sites[str(m)]['HMR_return'] for m in ms),
        failed_values=0,
        failed_phases=0,
        unclean_scratch=0,
    )
    print('SUMMARY', json.dumps(agg, indent=2), flush=True)

    if fast:
        print('FAST RUN COMPLETE (not writing receipt/handoff).', flush=True)
        return

    src_hash = j.sha(j.data6())
    assert src_hash == j.rec6('tape')['VERIFIED']['hash']
    assert j.psutil.Process().memory_info().peak_wset < 400_000_000

    scope = (
        'Studiu algebric complet + circuit reversibil exact de 889 qubiți (tau_pair) pentru '
        'actualizarea de grad doi din jump2.py la toate cele 13 tăieturi impare m=9..33. '
        'Demonstrează obstrucția algebrică pentru două forfecări fără ramificare pe Delta!=0, '
        'stabilește unicitatea gauge-ului fără scară înaltă (identic cu gauge-ul canonic ag) și '
        'verifică circuitul unificat (1,1) U (h=2) cu port p=C/A0 -> C/D0 pe toate 103.078 rândurile '
        'din bandă, 4.095 cazuri forțate e0=0 (Delta!=0), 4.095 cazuri forțate Delta=0 și ramuri '
        'genuin zero, cu verificare completă a valorilor, inversei, tuturor semnelor HMR, fazei și Q<=889.'
    )
    missing = [
        'Selectorii coerenți pe intrare [A0!=0][Delta!=0] și ieșire [A0(D,Q)!=0] (neincluzi în inside_T)',
        'Ramura de rezervă pentru Delta=0 (cu e0!=0 sau e0=e1=0) și tăieturi incomplete (h>=3 / opriri)',
        'Proiecțiile, conversia fizică reversibilă B<->R și alinierea gradului',
        'Prefixul 0->9, terminalul, Chien și scorul global integrat al decodorului',
    ]
    verified = dict(
        scope=scope,
        script_sha256=j.digest(HERE / 'check.py'),
        tape_sha256=src_hash,
        baseline_reference=dict(
            certified_76_score=306231705417.759,
            certified_76_Q=889,
            max_hmr_inside_each='84*m+1192',
            max_hmr_both_inside_T=max_hmr_both,
            remask_both_closed_T=remask_both,
            units_both_closed_T=units_both,
            harness_T=dict(forward=69, reverse=39),
        ),
        algebraic_theorem_witnesses=nogo,
        zero_dirty_unit_test=zd,
        word_chain_cohorts=word_cohorts,
        stress_circuits=dict(m3=stress_m3, m9=stress_m9),
        measurements=agg,
        sites=sites,
    )
    projected = dict(
        build=False,
        net_saving=None,
        full_T=None,
        full_Q=None,
        new_score=None,
        isolated_local_delta_T_vs_max_hmr=agg['delta_vs_max_hmr_both_inside_T'],
        isolated_local_saving_T_vs_max_hmr=max_hmr_both - tot_both,
        verdict='NEGATIVE_FOR_T_REDUCTION_POSITIVE_FOR_H2_UNIFICATION_AT_Q889',
        required_saving_to_break_300B_at_Q889_T=6619.0653,
        unresolved_costs=missing,
        condition=(
            'Circuitul tau_pair absoarbe toate salturile h=2 la Q=889 în gauge-ul canonic ag, '
            'dar costă mai mult decât două trepte E ordinare (max_hmr) cu +12m/sens pe termenul liniar '
            '(minimul informațional pentru a salva B în A la e0=0) plus overhead-ul constant al forfecării de grad 2.'
        ),
    )
    handoff = dict(
        track='neon_delta',
        source_call='python -I -B ..\\guard.py check.py',
        scope=scope,
        verified=dict(
            **agg,
            algebraic_nogo_verified=True,
            unique_scale_free_gauge='ag_canonical (omega = e0^2 if e0!=0 else e1/a0)',
            stress_m3_passed=True,
            stress_m9_passed=True,
            word_chain_pk_matched_all_3_cohorts=True,
        ),
        projected=projected,
        missing=missing,
        build=False,
        net_saving=None,
    )
    save('receipt.json', dict(VERIFIED=verified, PROJECTED=projected))
    save('handoff.json', handoff)
    print('WROTE receipt.json and handoff.json', flush=True)


if __name__ == '__main__':
    main()
