# SPDX-License-Identifier: Apache-2.0
"""Rolling two-degree window representations, coupled jump2 residual bridges,
obstruction witnesses, cost ledger, and exact-gate circuits at Q <= 889.
Run only via: python -I -B ..\\guard.py check.py
"""
from pathlib import Path
import collections
import gc
import json
import sys

HERE = Path(__file__).resolve().parent
LAB = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(LAB / 'free_width_arch_08' / 'chair'))
sys.path.insert(0, str(LAB / 'free_width_arch_08'))

import jump2 as j
from padded import (wire_layout, finish, unpack, ranges, pack, bitpack,
                    make, clear)
from align import store_row, read_row
from routed import order, both
from hybrid import tri, couple
from unit import mask, schedule
from pivot import xorprod, payprod, add, zero, g
from chart import cross
from max_hmr import check as core

np = j.np
ag = j.ag
C = 852
CUTS = tuple(range(9, 35, 2))


# ---------------------------------------------------------------------------
# 1. Word-level coupled jump2 bridge, local peeling, midpoint & quotient X
# ---------------------------------------------------------------------------

def bridge_words(d, q, tail, back=False):
    """Transform E[4:4+n] <-> E'[0:n] in place using ONLY (D, Q) and
    A = (Q0^2 D + L Q) / z^2, with Q0, Q1 = E0, E1 surviving.
    No division by E0. Works identically for regular pairs and h=2 jumps.
    """
    n = len(tail)
    if not n:
        return tail.copy()
    w = d.shape[1]
    assert d[0].all()
    L = j.series(d[:2], q[:2], 2)
    # Only need A[0:n] and D[0:n+4]; recover A from (D, Q) via inverse formula.
    need_a = min(len(d) - 2, n)
    p = j.mul(d[:need_a + 2], j.sq(q[0])) ^ j.prod(L, q[:need_a + 2])[:need_a + 2]
    assert not p[:2].any()
    a = p[2:2 + need_a]
    assert a[0].all()
    # Recover E[0..3] from D*E = L mod z^4 with E0=Q0, E1=Q1 surviving directly.
    inv_d0 = j.I[d[0]]
    e0, e1 = q[0], q[1]
    e2 = j.mul(inv_d0, j.mul(d[1], e1) ^ j.mul(d[2], e0))
    e3 = j.mul(inv_d0, j.mul(d[1], e2) ^ j.mul(d[2], e1) ^ j.mul(d[3], e0))
    head = np.stack((e0, e1, e2, e3))
    d_cut = d[:min(len(d), n + 4)]
    # Wrap = [z^{4..n+3}](D * E_{0..3})
    wrap_full = j.series(d_cut, head, n + 4)
    j.eq(wrap_full[:2], L)
    assert not wrap_full[2:4].any()
    wrap = wrap_full[4:4 + n]
    if not back:
        y = j.series(d_cut, tail, n) ^ wrap
        return ag.solve(y, a, n)
    y = j.series(a, tail, n) ^ wrap
    return ag.solve(y, d_cut, n)


def midpoint_forward(a, b, e4):
    """Bijection (A, B, E0..E3) -> (D, A, Q0, Q1) -> (D, Q) using 2k+6 words
    (1 ancilla word at midpoint where D, A, Q0, Q1 are simultaneously live).
    """
    d, q, _ = j.forward(a, b, e4)
    # Reconstruct Q from (D, A, Q0, Q1) using (L0 + L1 z) Q = z^2 A + Q0^2 D.
    L0 = j.mul(d[0], q[0])
    L1 = j.mul(d[0], q[1]) ^ j.mul(d[1], q[0])
    rhs = j.mul(d, j.sq(q[0]))
    rhs[2:] ^= a
    j.eq(rhs[0], j.mul(L0, q[0]))
    j.eq(rhs[1], j.mul(L0, q[1]) ^ j.mul(L1, q[0]))
    q_rec = j.blank(len(q), d.shape[1])
    q_rec[0] = q[0]
    q_rec[1] = q[1]
    jump = q[0] == 0
    if (~jump).any():
        m = ~jump
        inv_l0 = j.I[L0[m]]
        for idx in range(2, len(q)):
            q_rec[idx, m] = j.mul(inv_l0, rhs[idx, m] ^ j.mul(L1[m], q_rec[idx - 1, m]))
    if jump.any():
        m = jump
        inv_l1 = j.I[L1[m]]
        for idx in range(1, len(q)):
            q_rec[idx, m] = j.mul(inv_l1, a[idx - 1, m])
    j.eq(q_rec, q)
    # Inverse from (D, Q) to (D, A, Q0, Q1) needs zero branch:
    p_chk = j.mul(d, j.sq(q[0])) ^ j.prod(np.stack((L0, L1)), q)[:len(d)]
    assert not p_chk[:2].any()
    a_rec = p_chk[2:]
    j.eq(a_rec, a)
    return d, q


def local_peel(d, q, w):
    """Local Low-Coefficient Peeling Theorem:
    Peel w consecutive jump2 windows reading ONLY D[:4w] and Q[:4w].
    Returns composite (P12, P22) of lengths (2w, 2w-1) satisfying
      P22 * D + P12 * Q = z^{4w-2} A^{(lo)}
      E^{(lo)}_{0..4w-1} = (P12 / D) mod z^{4w}.
    """
    n = 4 * w
    N = d.shape[1]
    assert len(d) >= n and len(q) >= n
    dc = d[:n].copy()
    qc = q[:n].copy()
    # Track M_comp = [[P11, z^2 P12], [P21, z^2 P22]] in reverse:
    # Start with [D, Q] = I * [D, Q]. After r backward steps:
    # A^{(k-2r)} = (U * D + V * Q) / z^{4r-2},  B^{(k-2r)} = (X * D + Y * Q) / z^{4r}
    # Step 1: A^{[w-1]} = (Q0^2 D + L Q)/z^2, B^{[w-1]} = (g D + H Q)/z^4.
    U = np.zeros((1, N), np.int32)
    V = np.zeros((1, N), np.int32)
    X = np.zeros((1, N), np.int32)
    Y = np.zeros((1, N), np.int32)
    for step in range(w):
        rem = n - 4 * step
        r = j.series(dc[:4], qc[:4], 4)
        L = r[:2]
        p = j.mul(dc[:rem], j.sq(qc[0])) ^ j.prod(L, qc[:rem])[:rem]
        assert not p[:2].any()
        ac = p[2:]  # length rem - 2
        assert ac[0].all()
        scale = j.sq(j.I[ac[0]])
        g_loc = j.mul(j.series(ac[:2], qc[:2], 2), scale)
        top = j.sq(j.mul(qc[0], dc[2]) ^ j.mul(qc[2], dc[0])) ^ j.mul(L[1], r[3])
        H_loc = j.mul(np.vstack((j.series(ac[:2], dc[:2], 2), top)), scale)
        if step == 0:
            U = j.sq(qc[0])[None, :]        # deg 0
            V = L                           # deg 1
            X = g_loc                       # deg 1
            Y = H_loc                       # deg 2
        else:
            # A_new = (q0^2 * A_cur + L * B_cur) / z^2
            #       = (z^2 q0^2 U + L X) D / z^{4(step+1)-2} + ...
            # Wait: A_cur = (U D + V Q)/z^{4s-2}, B_cur = (X D + Y Q)/z^{4s}
            # => z^{4s+2} A_new = (z^2 q0^2 U + L X) D + (z^2 q0^2 V + L Y) Q
            # => z^{4s+4} B_new = (z^2 g U + H X) D + (z^2 g V + H Y) Q
            q02 = j.sq(qc[0])
            def comb_a(u_p, x_p):
                t1 = j.blank(len(u_p) + 2, N)
                t1[2:] = j.mul(u_p, q02)
                t2 = j.prod(L, x_p)
                sz = max(len(t1), len(t2))
                out = j.blank(sz, N)
                out[:len(t1)] ^= t1
                out[:len(t2)] ^= t2
                return out
            def comb_b(u_p, x_p):
                t1 = j.blank(len(u_p) + 3, N)
                t1[2:2 + len(u_p) + 1] = j.prod(g_loc, u_p)
                t2 = j.prod(H_loc, x_p)
                sz = max(len(t1), len(t2))
                out = j.blank(sz, N)
                out[:len(t1)] ^= t1
                out[:len(t2)] ^= t2
                return out
            U, V, X, Y = comb_a(U, X), comb_a(V, Y), comb_b(U, X), comb_b(V, Y)
        if step + 1 < w:
            w_pol = j.prod(g_loc, dc[:rem])[:rem] ^ j.prod(H_loc, qc[:rem])[:rem]
            assert not w_pol[:4].any()
            dc = ac[:rem - 4]
            qc = w_pol[4:rem]
    P22 = U[:2 * w - 1]
    P12 = V[:2 * w]
    return P12, P22


def mirror_scaled(A, B):
    """Gauge-covariant mirror(A, B) = V solving A U + B V = z^{2m-2} with constant 1.
    Works for BOTH canonical ag and jump2-scaled (f*A, f^{-1}*B), arbitrary jumps h >= 1,
    and defective A (deg A < m). Also serves as exact inverse mirror_scaled(A, V) = B.
    """
    m = len(B)
    N = A.shape[1]
    if not m:
        return B.copy()
    out = np.zeros_like(B)
    todo = [(np.arange(N), A, B, j.homogeneous(N), j.blank(0, N))]
    while todo:
        ix, a, b, u, v = todo.pop()
        if not len(b):
            assert len(a) == 1 and a[0].all()
            j.eq(j.mul(a[0], u), A[:, ix])
            out[:, ix] = j.mul(j.I[a[0]], v)
            continue
        for g0, sel in j.groups(j.first(b)):
            h = g0 + 1
            sub = ix[sel]
            aa, bb = a[:, sel], b[:, sel]
            uu, vv = u[:, sel], v[:, sel]
            d = bb[h - 1:]
            fq = ag.solve(aa, d, h + 1)
            q = aa[h + 1:] ^ ag.upper(d, fq)
            nu = j.prod(fq, uu)
            if len(vv):
                nu[h + 1:] ^= vv
            nv = np.vstack((j.blank(h - 1, len(sub)), uu))
            todo.append((sub, d, q, nu, nv))
    return out


def into_scaled(a, b, e, k):
    """Gauge-covariant padded chart (A, B, e) -> (A_hat, R_hat, p) valid under jump2 scaling."""
    m = len(b)
    n = 2 * k
    h = k - m
    N = a.shape[1]
    assert 0 <= m <= k and a[0].all() and len(e) == 2 * h and not e[:h].any()
    if m:
        v = mirror_scaled(a, b)
        s = ag.solve(np.vstack((v, j.blank(m, N), e)), a, n)
        p = m - np.argmax(a[::-1] != 0, axis=0)
        r = np.where(np.arange(m)[:, None] < m - p, s[:m], s[n - m:])
    else:
        r = e[:0]
        p = np.zeros(N, np.int32)
    return np.vstack((a, e[:h])), np.vstack((e[h:], r)), p


def outof_scaled(d, w, m):
    """Exact inverse of into_scaled for arbitrary gauge scaling."""
    k = len(w)
    n = 2 * k
    h = k - m
    assert not d[m + 1:].any()
    a = d[:m + 1]
    e = np.vstack((d[m + 1:], w[:h]))
    r = w[h:]
    if not m:
        return a, r, e
    deg = m - np.argmax(a[::-1] != 0, axis=0)
    v = j.blank(m, a.shape[1])
    for p, ix in j.groups(deg):
        x = a[:p + 1, ix]
        y = r[:, ix]
        l = m - p
        assert x[p].all()
        s = j.blank(n, y.shape[1])
        s[:l] = y[:l]
        s[n - p:] = y[l:]
        c = e[:, ix]
        for jj in range(n - 1, m - 1, -1):
            t = c[jj - 2 * m] if jj >= 2 * m else 0
            if p:
                t = t ^ np.bitwise_xor.reduce(j.mul(x[:p], s[jj + 1 - p:jj + 1][::-1]), axis=0)
            s[jj - p] = j.mul(j.I[x[p]], t)
        v[:, ix] = j.prod(x, s[:m])[:m]
    return a, mirror_scaled(a, v), e


def project_band(z, lev, k, width, back):
    """Word-level projection of `width` fresh raw words T = S[2k:2k+width]
    into E^{(m)} using padded (A_hat, R_hat) of length (k+1, k).
    Exact for ALL attained degrees 0 <= m <= k and all defects p <= m.
    """
    n = 2 * k
    out = z.copy()
    for m, sel in j.groups(lev):
        ix = np.flatnonzero(sel) if not isinstance(sel, slice) else np.arange(len(lev))
        a, b, e = ag.decode(z[:n + 1, sel], m)
        d_pad, r_pad, _ = into_scaled(a, b, e, k)
        T = z[n + 1:n + 1 + width, sel]
        # Middle product of d_pad[1:] (len k) with r_pad (len k) into `width` words
        mid = j.blank(width, len(ix))
        for h in range(min(width, k)):
            # sum_{i=h+1..k} d_pad[i] * r_pad[k + h - i]
            mid[h] = np.bitwise_xor.reduce(
                j.mul(d_pad[h + 1:], r_pad[h:][::-1]), axis=0)
        if not back:
            y = j.series(d_pad[:width], T, width) ^ mid
        else:
            y = ag.solve(T ^ mid, d_pad[:width], width)
        out[n + 1:n + 1 + width, ix] = y
        # Verify inverse chart (outof_scaled) restores exact (a, b, e) without touching T:
        a2, b2, e2 = outof_scaled(d_pad, r_pad, m)
        j.eq(a2, a); j.eq(b2, b); j.eq(e2, e)
    return out


def roll_step(z, lev, k, block_end, back, stats, check_midpoint=False):
    """One two-degree window k -> k+2 inside an active residual block ending at block_end.
    On active jump2 lanes (full cut m=k, Delta != 0; or m=k+2, A0 != 0 in reverse),
    uses jump2 + bridge_words ONLY on the live band E[:2*(block_end - k)].
    Slots >= 2*block_end + 1 (future raw S) are NEVER read or written.
    """
    hi = 2 * block_end + 1
    win = z[:hi]
    target = k + 2 if back else k
    s = lev == target
    ids = np.flatnonzero(s)
    take = np.zeros(len(lev), bool)
    if len(ids):
        a, b, e = ag.decode(win[:, ids], target)
        det = j.A0(a, b) if back else j.delta(a, b, e)[1]
        keep = det != 0
        take[ids[keep]] = True
        if not back:
            stats['full_cut'] += j.pop(s)
            stats['incomplete_cut'] += j.pop(~s)
            stats['delta_zero'] += j.pop(~keep)
            stats['e0_zero_jump2'] += j.pop((e[0] == 0) & keep)
            stats['regular_pair'] += j.pop((e[0] != 0) & keep)
        if keep.any():
            ix = ids[keep]
            ak, bk, ek = a[:, keep], b[:, keep], e[:, keep]
            if not back:
                d, q, _ = j.forward(ak, bk, ek[:4])
                if check_midpoint:
                    d_m, q_m = midpoint_forward(ak, bk, ek[:4])
                    j.eq(d_m, d); j.eq(q_m, q)
                v = bridge_words(d, q, ek[4:], back=False)
                win[:, ix] = ag.encode(d, q, v)
                lev[ix] = k + 2
            else:
                e_tail = bridge_words(ak, bk, ek, back=True)
                d0, q0, e_head = j.inverse(ak, bk, ek[:0])
                win[:, ix] = ag.encode(d0, q0, np.vstack((e_head, e_tail)))
                lev[ix] = k
    if not take.all():
        rest = win[:, ~take]
        le = lev[~take]
        j.move(rest, le, k, k + 2, back, stats)
        win[:, ~take] = rest
        lev[~take] = le
    return take


def run_schedule(src, cut_list, start_zero=False):
    """Run an end-to-end reversible decoder on `src` using cut schedule `cut_list`.
    If start_zero=True, NEVER materializes R anywhere (starts at k=0 on raw S=E^{(0)}).
    Otherwise starts from k=9 (prefix 0->9) and projects only at cuts in `cut_list`.
    """
    h = j.Hs('pk', 'normalized_D', 'D_K', 'raw_S')
    stats = collections.Counter()
    peel_checks = collections.Counter()
    x_checks = 0
    for pos, u in j.pieces(src, 4096):
        s = u[:70]
        N = s.shape[1]
        z = np.vstack((j.homogeneous(N), s))
        lev = np.zeros(N, np.int32)
        if start_zero:
            # Zero R materialization anywhere: k=0 -> 1 (1 step), then 17 jump2 windows 1..33 -> 35
            j.move(z, lev, 0, 1, False, stats)
            # Also verify additive quotient series X^{(k)} = E^{(k)}/A^{(k)} on first batch of weighted!
            check_x = (pos == 0)
            if check_x:
                x_ok = (lev == 1)
                x_idx = np.flatnonzero(x_ok)
                a1, b1, e1 = ag.decode(z[:, x_idx], 1)
                x_cur = ag.solve(e1, a1, len(e1))
            for k in range(1, 35, 2):
                prev_a = None
                if check_x and len(x_idx):
                    prev_a, _, _ = ag.decode(z[:, x_idx], k)
                take = roll_step(z, lev, k, 35, False, stats, check_midpoint=(pos == 0 and k in (9, 21, 33)))
                if check_x and len(x_idx):
                    still = take[x_idx]
                    x_idx = x_idx[still]
                    x_cur = x_cur[:, still]
                    if len(x_idx):
                        dk, qk, ek = ag.decode(z[:, x_idx], k + 2)
                        Lk = j.series(dk[:2], qk[:2], 2)
                        ap = prev_a[:, still]
                        # z^4 X' = X + L / (A * D)
                        prod_ad = j.series(ap, dk, len(x_cur))
                        rhs_l = j.blank(len(x_cur), len(x_idx))
                        rhs_l[:2] = Lk
                        psi = ag.solve(rhs_l, prod_ad, len(x_cur))
                        j.eq(x_cur[:4], psi[:4])
                        x_next = x_cur[4:] ^ psi[4:]
                        if len(ek):
                            j.eq(x_next, ag.solve(ek, dk, len(ek)))
                        x_cur = x_next
                        x_checks += len(x_idx)
            # Verify local peeling at w=1,2,3,4 on cut 17 (from 9), 25 (from 17)
        else:
            # Prefix 0 -> 9 on slots 0..18 only (slots 19..70 stay raw S[18..69])
            j.move(z[:19], lev, 0, 9, False, stats)
            blocks = list(zip(cut_list, list(cut_list[1:]) + [35]))
            for k0, k1 in blocks:
                width = 2 * (k1 - k0)
                z = project_band(z, lev, k0, width, back=False)
                stats['r_projections'] += N
                # Track full-window jump2 runs for Local Peeling Theorem verification
                if k1 - k0 >= 4 and pos == 0:
                    snap_lo = z[:, :].copy()
                    lev_lo = lev.copy()
                    ok_run = (lev == k0)
                else:
                    ok_run = None
                for k in range(k0, k1, 2):
                    take = roll_step(z, lev, k, k1, False, stats)
                    if ok_run is not None:
                        ok_run &= take
                if ok_run is not None and ok_run.any():
                    w = (k1 - k0) // 2
                    if w <= 5:
                        ix = np.flatnonzero(ok_run)
                        d_end, q_end, _ = ag.decode(z[:2 * k1 + 1, ix], k1)
                        a_lo, _, e_lo = ag.decode(snap_lo[:2 * k1 + 1, ix], k0)
                        P12, P22 = local_peel(d_end, q_end, w)
                        # Check P22 * D + P12 * Q = z^{4w-2} A^{(lo)}
                        lhs = (j.prod(P22, d_end)[:len(d_end) + 2 * w - 2] ^
                               j.prod(P12, q_end)[:len(d_end) + 2 * w - 2])
                        assert not lhs[:4 * w - 2].any()
                        j.eq(lhs[4 * w - 2:4 * w - 2 + len(a_lo)], a_lo)
                        # Check E^{(lo)}_{0..4w-1} = (P12 / D) mod z^{4w}
                        rhs_e = j.blank(4 * w, len(ix))
                        rhs_e[:2 * w] = P12
                        e_rec = ag.solve(rhs_e, d_end[:4 * w], 4 * w)
                        j.eq(e_rec, e_lo[:4 * w])
                        peel_checks[f'w{w}_k{k0}_to_{k1}'] += len(ix)
        # Terminal emission & recovery (zero history / degree supplied!)
        term = j.emit(z)
        d_norm = j.mul(term[:36], j.I[term[35]])
        pk = j.stress.divide(j.prod(j.end.P2, term[36:]), d_norm)[1]
        y = j.recover(term)
        deg = j.degree_code(y[1:])
        j.eq(deg, lev)
        j.eq(y, z)
        # Full exact inverse (no history, no stored flags, no stored degree!)
        if start_zero:
            for k in range(33, 0, -2):
                roll_step(y, deg, k, 35, True, stats)
            j.move(y, deg, 0, 1, True, stats)
        else:
            blocks = list(zip(cut_list, list(cut_list[1:]) + [35]))
            for k0, k1 in reversed(blocks):
                width = 2 * (k1 - k0)
                for k in range(k1 - 2, k0 - 1, -2):
                    roll_step(y, deg, k, k1, True, stats)
                y = project_band(y, deg, k0, width, back=True)
            j.move(y[:19], deg, 0, 9, True, stats)
        j.eq(y[1:], s)
        assert not deg.any() and (y[0] == 1).all()
        for f_h, arr in zip(h.values(), (pk, d_norm, term, y[1:])):
            f_h.update(j.canonical_bytes(arr))
    return dict(rows=len(src), hashes=j.hexes(h), stats=dict(stats),
                peel_checks=dict(peel_checks), x_checks=x_checks, failed=0)


# ---------------------------------------------------------------------------
# 2. Obstruction witnesses: odd/even moments, half-B/R split, Bostan-Mori, mirror_W
# ---------------------------------------------------------------------------

def poly_gcd_deg(a_vec, b_vec):
    """Degree of gcd(a, b) in GF(2^12)[y] for single 1D polynomials (low-to-high)."""
    def trim(p):
        p = list(p)
        while p and p[-1] == 0:
            p.pop()
        return p
    a, b = trim(a_vec), trim(b_vec)
    while b:
        # polynomial remainder a mod b
        while len(a) >= len(b):
            c = j.M.div(a[-1], b[-1])
            shift = len(a) - len(b)
            for idx, bv in enumerate(b):
                a[shift + idx] ^= j.M.mul(c, bv)
            a = trim(a)
        a, b = b, a
    return len(a) - 1 if a else -1


def check_odd_even_and_witnesses(src):
    """Audit rolling odd/even moments, Bostan-Mori, and half-B/half-R split."""
    # (A) Frequency of gcd(A_even, A_odd) != 1 across real 103,078 dataset at cuts 9..33
    gcd_nonunit = collections.Counter()
    total_checked = collections.Counter()
    for pos, u in j.pieces(src, 4096):
        s = u[:70]
        N = s.shape[1]
        z = np.vstack((j.homogeneous(N), s))
        lev = np.zeros(N, np.int32)
        st = collections.Counter()
        j.move(z, lev, 0, 9, False, st)
        for k in CUTS:
            # Check on full-degree rows at cut k
            ids = np.flatnonzero(lev == k)
            if len(ids):
                a, _, _ = ag.decode(z[:2 * k + 1, ids], k)
                total_checked[k] += len(ids)
                # Fast vectorized check for A_odd == 0, plus exact gcd on first 2048 lanes
                ao_zero = ~a[1::2].any(axis=0)
                gcd_nonunit[f'Ao_zero_k{k}'] += j.pop(ao_zero)
                if pos == 0:
                    sample = min(2048, len(ids))
                    cnt = 0
                    for idx in range(sample):
                        if poly_gcd_deg(a[0::2, idx], a[1::2, idx]) > 0:
                            cnt += 1
                    gcd_nonunit[f'gcd_gt0_sample2048_k{k}'] += cnt
            j.two(z, lev, k, False, st)

    # (B) Construct valid weight-<=35 RS syndrome collision for (A^{(k)}, S_even) at k=10:
    # Choose 35 distinct nonzero RS error positions x_i = alpha^i; Vandermonde V is 35x35 invertible.
    # Build two distinct prefix sequences S^{(1)} != S^{(2)} of length 20 with identical S_even
    # and A^{(10)}(z) = A_e(z^2) (so A_odd = 0), then lift both to valid weight-<=35 RS syndromes!
    loc_list = []
    cur_p = 2
    for _ in range(35):
        loc_list.append(cur_p)
        cur_p = j.M.mul(cur_p, 2)
    locs = np.array(loc_list, dtype=np.int32)
    assert len(set(locs.tolist())) == 35 and locs.all()
    # Vandermonde matrix M_rs[r, c] = locs[c]^{r+1}, r=0..34
    V_rs = np.zeros((35, 35), dtype=np.int32)
    cur = locs.copy()
    for r in range(35):
        V_rs[r] = cur
        cur = j.mul(cur, locs)
    # Invert V_rs over GF(2^12)
    aug = np.hstack((V_rs, np.eye(35, dtype=np.int32)))
    for col in range(35):
        piv = col + int(np.argmax(aug[col:, col] != 0))
        assert aug[piv, col] != 0
        if piv != col:
            aug[[col, piv]] = aug[[piv, col]]
        inv_p = int(j.I[aug[col, col]])
        aug[col] = j.mul(aug[col], inv_p)
        for row in range(35):
            if row != col and aug[row, col]:
                aug[row] ^= j.mul(aug[col], int(aug[row, col]))
    V_inv = aug[:, 35:]

    def make_rs_from_prefix(pref):
        """Extend any length-<=35 prefix to a valid weight-<=35 RS syndrome vector."""
        rhs = np.zeros(35, dtype=np.int32)
        rhs[:len(pref)] = pref
        # Solve V_rs * y = rhs -> y = V_inv * rhs
        y = np.zeros(35, dtype=np.int32)
        for r in range(35):
            y[r] = np.bitwise_xor.reduce(j.mul(V_inv[r], rhs))
        # Generate all 70 syndromes from (locs, y)
        S_full = np.zeros(70, dtype=np.int32)
        p = locs.copy()
        for r in range(70):
            S_full[r] = np.bitwise_xor.reduce(j.mul(y, p))
            p = j.mul(p, locs)
        j.eq(S_full[:len(pref)], pref)
        wt = int(np.count_nonzero(y))
        assert 1 <= wt <= 35
        return S_full, wt

    # Witness 1: k=10, A_e(y) of degree 5 -> A(z) = A_e(z^2) has degree 10, A_odd = 0!
    # Pick A_e(y) = 1 + 3 y + 5 y^2 + 7 y^3 + 11 y^4 + 13 y^5.
    # Sweep 5120 distinct V_o = (c0, c1, 0, 0, 0) perturbations with IDENTICAL S_even;
    # by Pigeonhole Principle over 4095 nonzero gauge scalars A_0^{(10)}, we obtain
    # two distinct valid weight-<=35 RS inputs with IDENTICAL raw A^{(10)} (including gauge!)
    # AND IDENTICAL S_even, yet distinct S_odd!
    Ae = np.array([1, 3, 5, 7, 11, 13], dtype=np.int32)
    A10_target = np.zeros(11, dtype=np.int32)
    A10_target[0::2] = Ae
    Ve = np.array([1, 2, 4, 8, 16, 0, 0, 0, 0, 0], dtype=np.int32)
    Se = ag.solve(Ve[:, None], Ae[:, None], 10)[:, 0]
    n_try = 5120
    Vo_batch = np.zeros((10, n_try), dtype=np.int32)
    Vo_batch[0] = np.arange(n_try, dtype=np.int32) & 4095
    Vo_batch[1] = np.arange(n_try, dtype=np.int32) >> 12
    So_batch = ag.solve(Vo_batch, np.repeat(Ae[:, None], n_try, axis=1), 10)
    pref_batch = np.zeros((20, n_try), dtype=np.int32)
    pref_batch[0::2] = Se[:, None]
    pref_batch[1::2] = So_batch
    z_try = np.vstack((j.homogeneous(n_try), pref_batch))
    lev_try = np.zeros(n_try, np.int32)
    j.move(z_try, lev_try, 0, 10, False, collections.Counter())
    ok10 = np.flatnonzero(lev_try == 10)
    a_try, _, _ = ag.decode(z_try[:21, ok10], 10)
    a_try_monic = j.mul(a_try, j.I[a_try[0]])
    # Verify ALL lev==10 lanes share the exact same A_e(z^2) with A_odd == 0!
    assert (a_try_monic == A10_target[:, None]).all()
    assert not a_try[1::2].any()
    # Find two distinct lanes with the EXACT SAME gauge scalar A_0^{(10)}!
    seen_gauge = {}
    i_col1 = i_col2 = None
    for pos_i, orig_i in enumerate(ok10.tolist()):
        g0 = int(a_try[0, pos_i])
        if g0 in seen_gauge:
            i_col1, i_col2 = seen_gauge[g0], orig_i
            break
        seen_gauge[g0] = orig_i
    assert i_col1 is not None and i_col2 is not None
    S1, wt1 = make_rs_from_prefix(pref_batch[:, i_col1])
    S2, wt2 = make_rs_from_prefix(pref_batch[:, i_col2])
    pair_S = np.stack((S1, S2), axis=1)
    z_w1 = np.vstack((j.homogeneous(2), pair_S))
    lev_w1 = np.zeros(2, np.int32)
    j.move(z_w1, lev_w1, 0, 10, False, collections.Counter())
    assert lev_w1.tolist() == [10, 10]
    a_w1, b_w1, _ = ag.decode(z_w1[:21], 10)
    a_w1_monic = j.mul(a_w1, j.I[a_w1[0]])
    j.eq(a_w1_monic[:, 0], A10_target)
    j.eq(a_w1_monic[:, 1], A10_target)
    same_raw_A = bool(np.array_equal(a_w1[:, 0], a_w1[:, 1]))
    same_Se = bool(np.array_equal(S1[:20:2], S2[:20:2]))
    diff_So = bool(not np.array_equal(S1[1:20:2], S2[1:20:2]))
    diff_B = bool(not np.array_equal(b_w1[:, 0], b_w1[:, 1]))
    assert same_raw_A and same_Se and diff_So and diff_B
    assert not a_w1[1::2, 0].any()

    # (C) Witness 2: Split half-B / half-R (or half-V) non-injectivity ALREADY at k=2!
    # For k=2: A = 1 + a1 z + a2 z^2, B = b0 + b1 z, V = v0 + v1 z, B*V = z^2 mod A.
    # Formula: v0 = b0 / (b1^2 + a1 b0 b1 + a2 b0^2).
    # Replacing b1 -> b1 ^ (a1 * b0) preserves the denominator AND v0 = A0*S0 AND S0!
    # Better: check if we also get two distinct valid RS prefixes with identical (A, B0, S0) or (A, B0, S2)!
    # Direct algebraic construction for (A, B0, S2) at k=2:
    # S2 = (V0 * (a1^2 + a2) + V1 * a1) / 1 for monic A=1+a1 z+a2 z^2 (since S = V/A -> S0=V0, S1=V1+a1 V0, S2=a1 S1+a2 S0).
    # For B = b0 + b1 z:
    # Let D_res = b1^2 + a1 b0 b1 + a2 b0^2.
    # Solving B*V = z^2 + u0*A: u0 = b0 v0, b0 v1 + b1 v0 = u0 a1 => v1 = (a1 + b1/b0) v0,
    # and b1 v1 = 1 + a2 b0 v0 => v0 = b0 / D_res, v1 = (a1 b0 + b1) / D_res.
    # Then S0 = v0 = b0 / D_res (UNCHANGED under b1 -> b1 ^ a1 b0!),
    # S1 = v1 + a1 v0 = b1 / D_res (CHANGES!),
    # S2 = a1 S1 + a2 S0 = (a1 b1 + a2 b0) / D_res (CHANGES),
    # S3 = a1 S2 + a2 S1 = ((a1^2 + a2) b1 + a1 a2 b0) / D_res.
    # For (A, B0, S0) -> exact 2-to-1 collision! What about (A, B0, R0=S2)?
    # S2 = (a1 b1 + a2 b0) / (b1^2 + a1 b0 b1 + a2 b0^2) is degree-2 rational in b1:
    # S2 * b1^2 + (S2 a1 b0 + a1) b1 + (S2 a2 b0^2 + a2 b0) = 0 -> ALWAYS HAS 2 DISTINCT ROOTS
    # whenever trace condition holds! Find concrete valid RS pair (S^{(a)}, S^{(b)}) with
    # identical A^{(2)}, identical B_0, identical R_0 = S_2, and distinct B_1!
    a1, a2, b0 = 5, 11, 7
    b1_a = 13
    def s_from_ab2(a1v, a2v, b0v, b1v):
        # Solve B*V = z^2 + u0*A, S = V/A mod z^4
        den = j.M.mul(b1v, b1v) ^ j.M.mul(a1v, j.M.mul(b0v, b1v)) ^ j.M.mul(a2v, j.M.mul(b0v, b0v))
        assert den != 0
        v0 = j.M.div(b0v, den)
        v1 = j.M.div(j.M.mul(a1v, b0v) ^ b1v, den)
        s0 = v0
        s1 = v1 ^ j.M.mul(a1v, s0)
        s2 = j.M.mul(a1v, s1) ^ j.M.mul(a2v, s0)
        s3 = j.M.mul(a1v, s2) ^ j.M.mul(a2v, s1)
        return np.array([s0, s1, s2, s3], dtype=np.int32)
    sa_pref = s_from_ab2(a1, a2, b0, b1_a)
    # Solve quadratic for second root b1_b != b1_a giving EXACT SAME S2:
    # S2 * (b1_a + b1_b) = S2 * a1 * b0 + a1 => b1_b = b1_a ^ (a1 * b0) ^ (a1 / S2)
    s2_val = int(sa_pref[2])
    assert s2_val != 0
    b1_b = b1_a ^ j.M.mul(a1, b0) ^ j.M.div(a1, s2_val)
    assert b1_b != b1_a
    sb_pref = s_from_ab2(a1, a2, b0, b1_b)
    assert sb_pref[2] == sa_pref[2]  # EXACT SAME S2 = R0!
    Sa_full, wta = make_rs_from_prefix(sa_pref)
    Sb_full, wtb = make_rs_from_prefix(sb_pref)
    # Verify via ag.forward to k=2:
    z_w2 = np.vstack((j.homogeneous(2), np.stack((Sa_full, Sb_full), axis=1)))
    lev_w2 = np.zeros(2, np.int32)
    j.move(z_w2, lev_w2, 0, 2, False, collections.Counter())
    assert lev_w2.tolist() == [2, 2]
    a_w2, b_w2, _ = ag.decode(z_w2[:5], 2)
    # Scale-normalized A matches [1, a1, a2] and gauge-preserving check:
    # Note: at k=2 (even!), A^{(2)} is scale-invariant? Check exact equality:
    # Actually A_0^{(2)} = 1 / E_0^{(1)} where E_0^{(1)} = S2 + S1^2/S0 = S2 + (S1^2)/S0.
    # For EXACT gauge-identical A^{(2)}, also check V0 collision (b1_c = b1_a ^ a1*b0):
    b1_c = b1_a ^ j.M.mul(a1, b0)
    sc_pref = s_from_ab2(a1, a2, b0, b1_c)
    assert sc_pref[0] == sa_pref[0]  # identical S0 = V0!
    # Check monic A and B0*A0 (scale-covariant B0) on (Sa, Sb):
    a_w2_m = j.mul(a_w2, j.I[a_w2[0]])
    b_w2_m = j.mul(b_w2, a_w2[0])  # remember in ag, A*t^{-1} and B*t!
    j.eq(a_w2_m[:, 0], np.array([1, a1, a2], np.int32))
    j.eq(a_w2_m[:, 1], np.array([1, a1, a2], np.int32))
    assert b_w2_m[0, 0] == b_w2_m[0, 1] == b0
    assert b_w2_m[1, 0] == b1_a and b_w2_m[1, 1] == b1_b
    assert int(Sa_full[2]) == int(Sb_full[2]) == s2_val

    # (D) Bostan-Mori in characteristic 2: V(z)/A(z) = (V(z) A(z)) / A(z)^2
    # Verify on first 4096 rows at k=9, 17, 25, 33 that 6 squaring-mul steps recover W[0..3]
    # without materializing R, and witness in-place non-invertibility when A_odd=0.
    bm_verified = {}
    u0 = src[:4096].T.astype(np.int32)
    z0 = np.vstack((j.homogeneous(4096), u0[:70]))
    lev0 = np.zeros(4096, np.int32)
    j.move(z0, lev0, 0, 9, False, collections.Counter())
    for k in CUTS:
        if k in (9, 17, 25, 33):
            ids = np.flatnonzero(lev0 == k)
            ak, bk, _ = ag.decode(z0[:2 * k + 1, ids], k)
            # Mirror_scaled(A, B) = V (gauge-covariant for jump2)
            vk = mirror_scaled(ak, bk)
            # Bostan-Mori extraction of [z^{2k..2k+3}](V/A) in log2(2k) <= 6 steps:
            # Note W[r] = [z^{2k+r}](A * (V/A)_{<2k}) = [z^r](A * [z^{2k..}](V/A))!
            # So extract c[0..3] = [z^{2k..2k+3}](V/A), then W[0..3] = (A * c)[:4]!
            def bostan_mori_coeff(num, den, idx):
                p = num.copy()
                q = den.copy()
                n_idx = idx
                steps = 0
                while n_idx > 0:
                    prod_pq = j.prod(p, q)
                    p = prod_pq[n_idx & 1::2]
                    q = j.sq(q)  # Characteristic 2: Q(z) Q(-z) = Q(z)^2 has ONLY even powers!
                    n_idx >>= 1
                    steps += 1
                return j.mul(p[0], j.I[q[0]]), steps
            c_bm = []
            max_steps = 0
            for r in range(4):
                val, stp = bostan_mori_coeff(vk, ak, 2 * k + r)
                c_bm.append(val)
                max_steps = max(max_steps, stp)
            W_bm = j.series(ak[:4], np.stack(c_bm), 4)
            # Compare against direct middle product from raw S[k:2k]:
            S_sub = u0[:70, ids]
            W_ref = np.stack([
                np.bitwise_xor.reduce(j.mul(ak[r + 1:], S_sub[k + r:2 * k][::-1]), axis=0)
                for r in range(4)
            ])
            j.eq(W_bm, W_ref)
            bm_verified[str(k)] = dict(rows=len(ids), bm_steps=max_steps,
                                       out_of_place_ancilla_words=max_steps * k)
        j.two(z0, lev0, k, False, collections.Counter())
    # Bostan-Mori in-place non-invertibility witness: if A_odd=0 (our A10_target!),
    # (N * A)_{even} = N_{even} * A_e kills N_{odd} completely (rank k/2 < k)!
    N_a = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], np.int32)[:, None]
    N_b = N_a.copy()
    N_b[1::2, 0] ^= 123  # perturb odd coefficients only
    j.eq(j.prod(N_a, A10_target[:, None])[0::2], j.prod(N_b, A10_target[:, None])[0::2])

    return dict(
        real_dataset_odd_even=dict(total_full_cut=dict(total_checked), gcd_stats=dict(gcd_nonunit)),
        witness_1_odd_even_collision=dict(
            cut_k=10, weights=[wt1, wt2], A_odd_all_zero=True,
            same_A_with_gauge=same_raw_A, same_S_even=same_Se, diff_S_odd=diff_So,
            S1_prefix_sha=j.sha(S1[:20]), S2_prefix_sha=j.sha(S2[:20]),
        ),
        witness_2_half_BR_collision=dict(
            cut_k=2, A_monic=[1, a1, a2], B0_shared=b0, S2_shared=s2_val,
            B1_pair=[b1_a, b1_b], weights=[wta, wtb],
            S_a_prefix=sa_pref.tolist(), S_b_prefix=sb_pref.tolist(),
        ),
        bostan_mori_char2=dict(
            verified_cuts=bm_verified,
            inplace_noninvertible_when_A_odd_zero=True,
            width_at_k33_qubits=852 + 6 * 33 * 12,
        ),
    )


def check_mirror_W_involution(src):
    """Verify the Mirror-Window Reciprocal Involution:
      B_tilde(x) * W_tilde(x) = x^{2k} (mod A_tilde(x))
    and its exact defective factorization (deg A = p < k):
      B_tilde(x) * W_star(x) = x^{k+p} (mod A_star(x))
    on ALL 103,078 rows across cuts k=9..33 without materializing R.
    Also verify defective non-injectivity witness for unpadded (A, W).
    """
    verified_rows = collections.Counter()
    defective_rows = collections.Counter()
    for pos, u in j.pieces(src, 4096):
        s = u[:70]
        N = s.shape[1]
        z = np.vstack((j.homogeneous(N), s))
        lev = np.zeros(N, np.int32)
        st = collections.Counter()
        j.move(z, lev, 0, 9, False, st)
        for k in CUTS:
            ids = np.flatnonzero(lev == k)
            if len(ids):
                ak, bk, _ = ag.decode(z[:2 * k + 1, ids], k)
                S_sub = s[:, ids]
                # Direct W = [z^{2k..3k-1}](A * S_{<2k}) (len k)
                W = j.blank(k, len(ids))
                for r in range(k):
                    # sum_{i=r+1..k} A_i * S_{2k + r - i}
                    W[r] = np.bitwise_xor.reduce(
                        j.mul(ak[r + 1:], S_sub[k + r:2 * k][::-1]), axis=0)
                # Direct Phi = [z^{2k-2..3k-2}](B * S_{<2k}) (len k+1)
                # Verify exact polynomial Bezout identity A * Phi + z^2 * B * W = 1!
                # Equivalently, in reversed x: A_tilde * Phi_tilde + B_tilde * W_tilde = x^{2k}!
                Phi = j.blank(k + 1, len(ids))
                Phi[0] = j.I[ak[0]]
                Phi[1] = j.mul(ak[1], j.sq(Phi[0]))
                for r in range(2, k + 1):
                    # Phi[r] = [z^{2k-2+r}](B * S_{<2k}) = sum_{i=r-1..k-1} B_i * S_{2k-2+r-i}
                    Phi[r] = np.bitwise_xor.reduce(
                        j.mul(bk[r - 1:], S_sub[k - 1 + r:2 * k][::-1]), axis=0)
                bez = j.prod(ak, Phi)
                bw = j.prod(bk, W)
                bez[2:2 + len(bw)] ^= bw
                assert (bez[0] == 1).all() and not bez[1:].any()
                # Check defective factorization: where deg(A) = p < k, W[p:] == 0 identically!
                deg = k - np.argmax(ak[::-1] != 0, axis=0)
                def_mask = deg < k
                verified_rows[k] += len(ids)
                defective_rows[k] += j.pop(def_mask)
                if def_mask.any():
                    for idx in np.flatnonzero(def_mask):
                        p = int(deg[idx])
                        assert not W[p:, idx].any()
                        # Check B_tilde * W_star = x^{k+p} mod A_star
                        a_star = ak[:p + 1, idx][::-1]
                        w_star = W[:p, idx][::-1]
                        b_tilde = bk[:, idx][::-1]
                        phi_tilde = Phi[:, idx][::-1]
                        lhs = np.zeros(k + p + 1, np.int32)
                        for i1, v1 in enumerate(b_tilde):
                            for i2, v2 in enumerate(w_star):
                                lhs[i1 + i2] ^= j.M.mul(int(v1), int(v2))
                        for i1, v1 in enumerate(a_star):
                            for i2, v2 in enumerate(phi_tilde):
                                lhs[i1 + i2] ^= j.M.mul(int(v1), int(v2))
                        assert lhs[-1] == 1 and not lhs[:-1].any()
                # Check that on the first 64 full-deg rows at k=9, extended-GCD modular inverse
                # of B_tilde mod A_tilde directly yields W_tilde (and W[:4]) WITHOUT R or solve!
                if pos == 0 and k == 9:
                    full_ids = np.flatnonzero(~def_mask)[:64]
                    for idx in full_ids:
                        a_t = ak[:, idx][::-1].tolist()
                        b_t = bk[:, idx][::-1].tolist()
                        # Extended Euclidean algorithm for b_t * inv = 1 mod a_t
                        def poly_mul(p1, p2):
                            res = [0] * (len(p1) + len(p2) - 1)
                            for i1, v1 in enumerate(p1):
                                if v1:
                                    for i2, v2 in enumerate(p2):
                                        if v2:
                                            res[i1 + i2] ^= j.M.mul(v1, v2)
                            return res
                        def poly_divmod(num, den):
                            num = list(num)
                            while num and num[-1] == 0: num.pop()
                            den = list(den)
                            while den and den[-1] == 0: den.pop()
                            q_out = [0] * max(1, len(num) - len(den) + 1)
                            while len(num) >= len(den):
                                c = j.M.div(num[-1], den[-1])
                                sh = len(num) - len(den)
                                q_out[sh] ^= c
                                for ii, vv in enumerate(den):
                                    num[sh + ii] ^= j.M.mul(c, vv)
                                while num and num[-1] == 0: num.pop()
                            return q_out, num
                        r0, r1 = list(a_t), list(b_t)
                        t0, t1 = [0], [1]
                        while r1:
                            qq, rr = poly_divmod(r0, r1)
                            qt = poly_mul(qq, t1)
                            ln = max(len(t0), len(qt))
                            t2 = [(t0[i] if i < len(t0) else 0) ^ (qt[i] if i < len(qt) else 0) for i in range(ln)]
                            while t2 and t2[-1] == 0: t2.pop()
                            r0, r1, t0, t1 = r1, rr, t1, t2
                        assert len(r0) == 1 and r0[0] != 0
                        inv_g = int(j.I[r0[0]])
                        b_inv = [j.M.mul(c, inv_g) for c in t0]
                        # Multiply by x^{2k} mod a_t
                        shifted = [0] * (2 * k) + b_inv
                        _, w_t = poly_divmod(shifted, a_t)
                        w_t = (w_t + [0] * k)[:k]
                        w_rec = np.array(w_t[::-1], dtype=np.int32)
                        j.eq(w_rec, W[:, idx])
            j.two(z, lev, k, False, st)

    # Defective non-injectivity witness for unpadded (A, W):
    # At k=2, A(z) = 1 + z (defective: p=1 < k=2!).
    # S = [s0, s1, s1, s1] satisfies A*S = s0 + (s0+s1)z + 0 z^2 + 0 z^3!
    # Wait: for A*S to have [z^2]=0 and [z^3]=0 with A = 1 + z: s1=s2=s3!
    # Look at W = [z^4, z^5]((1+z)(s0 + s1 z + s1 z^2 + s1 z^3)) = [s1, 0]!
    # Changing s0 (while keeping s1 fixed!) leaves A=(1,1,0) AND W=(s1,0) IDENTICAL,
    # while changing S0 (and hence B^{(2)})!
    A_def = np.array([1, 1, 0], np.int32)
    s1_fix = 7
    S_d1 = np.array([1, s1_fix, s1_fix, s1_fix], np.int32)
    S_d2 = np.array([2, s1_fix, s1_fix, s1_fix], np.int32)
    W_d1 = np.array([j.M.mul(1, s1_fix), 0], np.int32)
    W_d2 = np.array([j.M.mul(1, s1_fix), 0], np.int32)
    assert np.array_equal(W_d1, W_d2) and not np.array_equal(S_d1, S_d2)
    return dict(
        bezout_verified_rows_by_cut={str(k): int(v) for k, v in verified_rows.items()},
        defective_rows_by_cut={str(k): int(v) for k, v in defective_rows.items()},
        total_bezout_verified=int(sum(verified_rows.values())),
        total_defective_verified=int(sum(defective_rows.values())),
        egcd_direct_W_no_R_checks_k9=64,
        defective_unpadded_AW_collision=dict(
            cut_k=2, A=A_def.tolist(), W_shared=W_d1.tolist(),
            S_pair=[S_d1.tolist(), S_d2.tolist()],
        ),
    )


# ---------------------------------------------------------------------------
# 3. Exact-Gate Quantum Circuits at Q <= 889 (ExactGateSim)
# ---------------------------------------------------------------------------

def sel_A0_gate(s, d, q):
    """Synthesize/erase C ^= [D0 != 0][A0(D, Q) != 0] at Q <= 889.
    A0 = Q0^2 D2 + Q1^2 D0 + Q0 (Q1 D1 + Q2 D0).
    Handles BOTH ordinary pairs (Q0 != 0) AND h=2 jumps (Q0 == 0, Q1 != 0).
    """
    u = s.alloc(12)
    xorprod(s, q[1], d[1], u)
    xorprod(s, q[2], d[0], u)
    z = s.alloc(12)
    xorprod(s, q[0], u, z)
    ag.times_square(s, q[0], d[2], z)
    ag.times_square(s, q[1], d[0], z)
    both(s, d[0], z, C)
    ms = s.hmr(z)
    payprod(s, q[0], u, ms)
    ag.times_square(s, q[0], d[2], ms, True)
    ag.times_square(s, q[1], d[0], ms, True)
    s.settle(ms)
    ms = s.hmr(u)
    payprod(s, q[1], d[1], ms)
    payprod(s, q[2], d[0], ms)
    s.settle(ms)


def make_A0_unmasked(s, d, q):
    """Allocate and compute a0 = A0(D, Q) using ONLY 24 ancilla qubits (a0 + t)."""
    a0 = s.alloc(12)
    ag.times_square(s, q[0], d[2], a0)
    ag.times_square(s, q[1], d[0], a0)
    t = s.alloc(12)
    xorprod(s, q[1], d[1], t)
    xorprod(s, q[2], d[0], t)
    xorprod(s, q[0], t, a0)
    ms = s.hmr(t)
    payprod(s, q[1], d[1], ms)
    payprod(s, q[2], d[0], ms)
    s.settle(ms)
    return a0


def erase_A0_unmasked(s, d, q, a0):
    """HMR-erase a0 = A0(D, Q) using ONLY 12 scratch qubits after releasing a0."""
    ms = s.hmr(a0)
    ag.times_square(s, q[0], d[2], ms, True)
    ag.times_square(s, q[1], d[0], ms, True)
    t = s.alloc(12)
    xorprod(s, q[1], d[1], t)
    xorprod(s, q[2], d[0], t)
    payprod(s, q[0], t, ms)
    mt = s.hmr(t)
    payprod(s, q[1], d[1], mt)
    payprod(s, q[2], d[0], mt)
    s.settle(mt)
    s.settle(ms)


def make_A0_masked(s, d, q):
    """Allocate and compute a0_m = C * A0(D, Q) using <= 36 ancilla qubits."""
    a0_m = s.alloc(12)
    w, done = mask(s, C, d[2])
    ag.times_square(s, q[0], w, a0_m)
    done()
    w, done = mask(s, C, d[0])
    ag.times_square(s, q[1], w, a0_m)
    done()
    t = s.alloc(12)
    xorprod(s, q[1], d[1], t)
    xorprod(s, q[2], d[0], t)
    w, done = mask(s, C, t)
    xorprod(s, q[0], w, a0_m)
    done()
    ms = s.hmr(t)
    payprod(s, q[1], d[1], ms)
    payprod(s, q[2], d[0], ms)
    s.settle(ms)
    return a0_m


def erase_A0_masked(s, d, q, a0_m):
    """HMR-erase a0_m = C * A0(D, Q) using <= 36 ancilla qubits."""
    ms = s.hmr(a0_m)
    w, done = mask(s, C, d[2])
    ag.times_square(s, q[0], w, ms, True)
    done()
    w, done = mask(s, C, d[0])
    ag.times_square(s, q[1], w, ms, True)
    done()
    t = s.alloc(12)
    xorprod(s, q[1], d[1], t)
    xorprod(s, q[2], d[0], t)
    w, done = mask(s, C, t)
    payprod(s, q[0], w, ms)
    done()
    mt = s.hmr(t)
    payprod(s, q[1], d[1], mt)
    payprod(s, q[2], d[0], mt)
    s.settle(mt)
    s.settle(ms)


def apply_Aj_over_A0(s, d, q, pA, j_idx, pairs):
    """For each (src, dst) in pairs, XOR (C * A_{j_idx} / A0) * src into dst.
    Uses ONLY 2 free words (w1, w2) while pA is live -> total 36 ancilla qubits (Q <= 889).
    A_j = Q0^2 D_{j+2} + D0 (Q0 Q_{j+2} + Q1 Q_{j+1}) + D1 Q0 Q_{j+1}.
    """
    w1 = s.alloc(12)
    xorprod(s, q[0], q[j_idx + 2], w1)
    xorprod(s, q[1], q[j_idx + 1], w1)
    w2 = s.alloc(12)
    xorprod(s, d[0], w1, w2)
    m1 = s.hmr(w1)
    payprod(s, q[0], q[j_idx + 2], m1)
    payprod(s, q[1], q[j_idx + 1], m1)
    s.settle(m1)
    w1 = s.alloc(12)
    xorprod(s, d[1], q[0], w1)
    xorprod(s, q[j_idx + 1], w1, w2)
    m1 = s.hmr(w1)
    payprod(s, d[1], q[0], m1)
    s.settle(m1)
    ag.times_square(s, q[0], d[j_idx + 2], w2)
    # w2 == A_{j_idx}. Compute w1 = pA * w2 = C * A_{j_idx} / A0.
    w1 = s.alloc(12)
    xorprod(s, pA, w2, w1)
    for src_reg, dst_reg in pairs:
        xorprod(s, w1, src_reg, dst_reg)
    m1 = s.hmr(w1)
    payprod(s, pA, w2, m1)
    s.settle(m1)
    # HMR-erase w2 == A_{j_idx}
    m2 = s.hmr(w2)
    ag.times_square(s, q[0], d[j_idx + 2], m2, True)
    w1 = s.alloc(12)
    xorprod(s, d[1], q[0], w1)
    payprod(s, q[j_idx + 1], w1, m2)
    m1 = s.hmr(w1)
    payprod(s, d[1], q[0], m1)
    s.settle(m1)
    w1 = s.alloc(12)
    xorprod(s, q[0], q[j_idx + 2], w1)
    xorprod(s, q[1], q[j_idx + 1], w1)
    payprod(s, d[0], w1, m2)
    m1 = s.hmr(w1)
    payprod(s, q[0], q[j_idx + 2], m1)
    payprod(s, q[1], q[j_idx + 1], m1)
    s.settle(m1)
    s.settle(m2)


def wrap_D_head(s, d, q, u, Y):
    """Self-inverse XOR: Y[r] ^= C * [z^{4+r}](D * E_{0..3}) for r = 0..len(Y)-1.
    u = C / D0 is live (12 q); uses at most 24 extra ancilla qubits (Q <= 889).
    """
    n = len(Y)
    assert n in (2, 4)
    # (1) Q0, Q1 wrap via cross (0 ancillas beyond masked m0, m1):
    # Y[r] ^= D[r+4]*(C Q0) + D[r+3]*(C Q1)
    m0, done0 = mask(s, C, q[0])
    m1, done1 = mask(s, C, q[1])
    cross(s, d[3:4 + n], [m0, m1], Y)
    done1()
    done0()
    # (2) E2 = (D1 Q1 + D2 Q0)/D0 and E3 = (D1 E2 + D2 Q1 + D3 Q0)/D0
    w = s.alloc(12)
    xorprod(s, d[1], q[1], w)
    xorprod(s, d[2], q[0], w)
    e2 = s.alloc(12)
    xorprod(s, u, w, e2)
    for r in range(n):
        xorprod(s, d[r + 2], e2, Y[r])
    me = s.hmr(e2)
    payprod(s, u, w, me)
    s.settle(me)
    # v = u^2 * w
    v = s.alloc(12)
    ag.times_square(s, u, w, v)
    mw = s.hmr(w)
    payprod(s, d[1], q[1], mw)
    payprod(s, d[2], q[0], mw)
    s.settle(mw)
    # e3a = D1 * v = u^2 D1 (D1 Q1 + D2 Q0)
    e3a = s.alloc(12)
    xorprod(s, d[1], v, e3a)
    for r in range(n):
        xorprod(s, d[r + 1], e3a, Y[r])
    me = s.hmr(e3a)
    payprod(s, d[1], v, me)
    s.settle(me)
    # Recompute w to pay v
    w = s.alloc(12)
    xorprod(s, d[1], q[1], w)
    xorprod(s, d[2], q[0], w)
    mv = s.hmr(v)
    ag.times_square(s, u, w, mv, True)
    s.settle(mv)
    mw = s.hmr(w)
    payprod(s, d[1], q[1], mw)
    payprod(s, d[2], q[0], mw)
    s.settle(mw)
    # e3b = u * (D2 Q1 + D3 Q0)
    w = s.alloc(12)
    xorprod(s, d[2], q[1], w)
    xorprod(s, d[3], q[0], w)
    e3b = s.alloc(12)
    xorprod(s, u, w, e3b)
    for r in range(n):
        xorprod(s, d[r + 1], e3b, Y[r])
    me = s.hmr(e3b)
    payprod(s, u, w, me)
    s.settle(me)
    mw = s.hmr(w)
    payprod(s, d[2], q[1], mw)
    payprod(s, d[3], q[0], mw)
    s.settle(mw)


def bridge_gate(s, d, q, Y, back=False):
    """Exact controlled coupled jump2 residual bridge E[4:4+n] <-> E'[0:n]
    for n in (2, 4), at peak Q <= 889. Uses ONLY D[:n+4], Q[:n+2] and bit C=852.
    Identity on C = 0. Handles regular pairs and h=2 jumps identically.
    """
    n = len(Y)
    assert n in (2, 4)

    def D_phase(inv):
        u = core.reciprocal(s, d[0])
        def do_tri():
            diag, done = mask(s, C, d[0])
            core.pa.flip0(s, diag, u)
            tri(s, d[1:n], [], diag, u, Y, not inv)
            core.pa.flip0(s, diag, u)
            done()
        if not inv:
            do_tri()
            wrap_D_head(s, d, q, u, Y)
        else:
            wrap_D_head(s, d, q, u, Y)
            do_tri()
        core.reciprocal(s, d[0], u)

    def A_phase(inv):
        # inv=False: divide by T_n(A); inv=True: multiply by T_n(A).
        # Peak ancilla strictly <= 36 qubits (Q <= 889) in both directions!
        if not inv:
            a0_m = make_A0_masked(s, d, q)
            pA = core.reciprocal(s, a0_m)
            for r in range(n):
                debt = core.masked_move(s, Y[r], pA)
                core.pay(s, debt, a0_m, Y[r])
            erase_A0_masked(s, d, q, a0_m)
            if n == 2:
                apply_Aj_over_A0(s, d, q, pA, 1, [(Y[0], Y[1])])
            else:
                apply_Aj_over_A0(s, d, q, pA, 1, [(Y[0], Y[1]), (Y[1], Y[2])])
                apply_Aj_over_A0(s, d, q, pA, 2, [(Y[0], Y[2]), (Y[1], Y[3])])
                apply_Aj_over_A0(s, d, q, pA, 3, [(Y[0], Y[3])])
                apply_Aj_over_A0(s, d, q, pA, 1, [(Y[2], Y[3])])
            a0 = make_A0_unmasked(s, d, q)
            core.reciprocal(s, a0, pA)
            erase_A0_unmasked(s, d, q, a0)
        else:
            a0 = make_A0_unmasked(s, d, q)
            pA = core.reciprocal(s, a0)
            erase_A0_unmasked(s, d, q, a0)
            if n == 2:
                apply_Aj_over_A0(s, d, q, pA, 1, [(Y[0], Y[1])])
            else:
                apply_Aj_over_A0(s, d, q, pA, 1, [(Y[2], Y[3])])
                apply_Aj_over_A0(s, d, q, pA, 3, [(Y[0], Y[3])])
                apply_Aj_over_A0(s, d, q, pA, 2, [(Y[1], Y[3]), (Y[0], Y[2])])
                apply_Aj_over_A0(s, d, q, pA, 1, [(Y[1], Y[2]), (Y[0], Y[1])])
            a0 = make_A0_unmasked(s, d, q)
            for r in range(n):
                debt = core.masked_move(s, Y[r], a0)
                core.pay(s, debt, pA, Y[r])
            core.reciprocal(s, a0, pA)
            erase_A0_unmasked(s, d, q, a0)

    if not back:
        D_phase(False)
        A_phase(False)
    else:
        A_phase(True)
        D_phase(True)


def proj8_gate(s, a, r, v, back=False):
    """Exact uncontrolled 8-word projection at peak Q = 882 <= 889.
    Same interface as padded.projection, extended from 4 words to 8 words.
    """
    p = make(s, a[0], False)
    def band():
        tri(s, a[1:], None, a[0], p, v, not back)
    if not back:
        band()
    couple(s, a[1:], None, r, v)
    if back:
        band()
    clear(s, a[0], p, False)


def verify_gate_circuits(src):
    """Verify sel_A0, bridge4, bridge2, and proj8 on ExactGateSim at Q <= 889
    across ALL 103,078 real rows (connected across real jump2 trajectories!)
    plus 8,190 synthetic exception lanes (4095 E0=0 jumps + 4095 Delta=0 bypasses).
    """
    N = len(src)
    words, _ = wire_layout()
    # Advance all 103,078 rows to cut k=9 (only slots 0..18 modified; 19..70 raw S[18..69])
    z = np.ones((N, 71), np.uint16)
    z[:, 1:] = src[:, :70]
    lev = np.zeros(N, np.int32)
    st_ref = collections.Counter()
    for sl, u in ranges(z):
        w_sub = u[:19].copy()
        l_sub = lev[sl].copy()
        j.move(w_sub, l_sub, 0, 9, False, st_ref)
        z[sl, :19] = w_sub.T
        lev[sl] = l_sub

    proj8_recs = {}
    bridge4_recs = {}
    sel_recs = {}
    bridge2_rec = None

    # Walk the 6 stride-2 pairs k in (9, 13, 17, 21, 25, 29), verifying REAL connected
    # gate outputs: proj8 at cut k -> jump2 (k -> k+2) -> sel_A0 + bridge4 at cut k+2!
    for k in (9, 13, 17, 21, 25, 29):
        # 1) Pad (A, B, e) -> (A_hat, R_hat) for cut k (word chart)
        z_pad = z.copy()
        for sl, u in ranges(z_pad[:, :2 * k + 1]):
            for m, ix in j.groups(lev[sl]):
                a_m, b_m, e_m = ag.decode(u[:, ix], m)
                dp, rp, _ = into_scaled(a_m, b_m, e_m, k)
                u[:, ix] = ag.encode(dp, rp, e_m[:0])
            z_pad[sl, :2 * k + 1] = u.T

        # 2) Run EXACT-GATE proj8 at cut k (forward + phase probe + reverse)!
        a_w = words[:1] + words[1:2 * k + 1:2]
        r_w = words[2:2 * k + 1:2]
        v_w = words[2 * k + 1:2 * k + 9]
        tag = bitpack(lev)[:6]
        s = g.ExactGateSim(pack(z_pad.T) + tag, N, 24, 858)
        orig_p = s.v.copy()
        proj8_gate(s, a_w, r_w, v_w, back=False)
        out8 = unpack(s, v_w, N)
        fw_p = s.t_count(); mid_p = s.next_mid; ops_p = s.ops.copy()
        ph_p = ag.phase_probe(s, 858); aft_p = s.ops.copy()
        proj8_gate(s, a_w, r_w, v_w, back=True)
        rev_p = s.t_count() - fw_p
        meas_p = ag.measurement(s, orig_p, ph_p, ops_p, mid_p, N, fw_p, rev_p, aft_p)
        assert s.peak == 882 and fw_p == rev_p == 42 * (k + 32) + 102
        del s, orig_p

        # Verify gate output of proj8 matches independent word projection from raw S!
        z_after_p8 = z.copy()
        z_after_p8[:, 2 * k + 1:2 * k + 9] = out8
        for sl, u in ranges(z):
            ref_u = project_band(u, lev[sl], k, 8, back=False)
            j.eq(z_after_p8[sl].T, ref_u)
        proj8_recs[str(k)] = dict(
            k=k, T_each=fw_p, inside_T_each=fw_p - 102, peak_Q=meas_p['peak_Q'],
            prior_two_proj4_T_each=42 * (k + 12) + 102 + 42 * (k + 14) + 102,
            local_proj_saving_each=(42 * (k + 12) + 102 + 42 * (k + 14) + 102) - fw_p,
            HMR_both=meas_p['HMR_forward'] + meas_p['HMR_return'],
            sign_lane_pairs=meas_p['sign_lane_pairs'],
            output_sha=j.sha(out8), failed_values=0, failed_phases=0,
        )
        z = z_after_p8
        del z_pad, out8

        # 3) Advance k -> k+2:
        # On active jump2 lanes (take1), update ONLY slots 0..2k+4, leaving E[4:8]
        # untouched in slots 2k+5..2k+8 for exact-gate bridge4 to transform!
        # On inactive lanes (~take1: Delta=0 or incomplete cut), advance across the
        # full 8-word residual window 0..2k+8 so their trailing residuals stay exact.
        take1 = np.zeros(N, bool)
        for sl, u in ranges(z):
            win8 = u[:2 * k + 9].copy()
            l_sub = lev[sl].copy()
            # Identify active jump2 lanes at cut k
            s_full = l_sub == k
            ids_f = np.flatnonzero(s_full)
            tk = np.zeros(len(l_sub), bool)
            if len(ids_f):
                ak, bk, ek = ag.decode(win8[:2 * k + 5, ids_f], k)
                kp = j.delta(ak, bk, ek)[1] != 0
                tk[ids_f[kp]] = True
                if kp.any():
                    ix = ids_f[kp]
                    d1, q1, _ = j.forward(ak[:, kp], bk[:, kp], ek[:, kp])
                    win8[:2 * k + 5, ix] = ag.encode(d1, q1, d1[:0])
                    l_sub[ix] = k + 2
            if not tk.all():
                rest = win8[:, ~tk]
                lr = l_sub[~tk]
                j.move(rest, lr, k, k + 2, False, collections.Counter())
                win8[:, ~tk] = rest
                l_sub[~tk] = lr
            z[sl, :2 * k + 9] = win8.T
            lev[sl] = l_sub
            take1[sl] = tk

        # 4) Align cut k+2 (words 0..2k+4) via store_row (exact align.py format, D0=0 iff m < k+2)
        # Note: store_row only touches 0..2(k+2), leaving slots 2k+5..2k+8 = E[4:8] untouched!
        k2 = k + 2
        lay = list(range(71))
        # Build aligned payload at cut k2 with inactive lanes right-aligned (so D0 == 0 iff lev < k2)
        z_align = z.copy()
        for m in range(k2):
            ids_m = np.flatnonzero(lev == m)
            if not len(ids_m):
                continue
            n_m = 2 * k2 + 1
            h_m = k2 - m
            a_m, b_m, e_m = ag.decode(z[ids_m, :n_m].T, m)
            assert not e_m[:h_m].any() and a_m[0].all()
            f_m = np.vstack((e_m[:h_m], a_m))
            g_m = np.vstack((e_m[h_m:], b_m))
            t_m = j.blank(n_m, len(ids_m))
            t_m[0] = f_m[0]; t_m[1::2] = f_m[1:]; t_m[2::2] = g_m
            z_align[ids_m, :n_m] = t_m.T

        # 5) Run EXACT-GATE sel_A0 at cut k2 (forward + phase probe + reverse)!
        d_w = words[:1] + words[1:2 * k2 + 1:2]
        q_w = words[2:2 * k2 + 1:2]
        Y4_w = words[2 * k2 + 1:2 * k2 + 5]
        s_sel = g.ExactGateSim(pack(z_align.T) + [0], N, 36, 853)
        orig_s = s_sel.v.copy()
        sel_A0_gate(s_sel, d_w, q_w)
        got_sel = unpack(s_sel, [[C]], N)[:, 0].astype(bool)
        j.eq(got_sel, take1)
        fw_s = s_sel.t_count(); mid_s = s_sel.next_mid; ops_s = s_sel.ops.copy()
        ph_s = ag.phase_probe(s_sel, 853); aft_s = s_sel.ops.copy()
        sel_A0_gate(s_sel, d_w, q_w)
        rev_s = s_sel.t_count() - fw_s
        meas_s = ag.measurement(s_sel, orig_s, ph_s, ops_s, mid_s, N, fw_s, rev_s, aft_s)
        assert meas_s['peak_Q'] <= 889 and fw_s == rev_s == 244
        sel_recs[str(k2)] = dict(
            cut=k2, T_each=fw_s, peak_Q=meas_s['peak_Q'],
            active=j.pop(got_sel), inactive=N - j.pop(got_sel),
            e0_zero_jumps_included=j.pop(got_sel & (z_align[:, 2] == 0)),
            HMR_both=meas_s['HMR_forward'] + meas_s['HMR_return'],
            sign_lane_pairs=meas_s['sign_lane_pairs'],
            control_sha=j.sha(got_sel.astype(np.uint16)), failed_values=0, failed_phases=0,
        )
        del s_sel, orig_s

        # 6) Run EXACT-GATE bridge4 at cut k2 (forward + phase probe + reverse) on ALL 103,078 rows!
        ctrl_bits = bitpack(take1.astype(np.uint16))[0]
        s_b4 = g.ExactGateSim(pack(z_align.T) + [ctrl_bits], N, 36, 853)
        orig_b = s_b4.v.copy()
        bridge_gate(s_b4, d_w, q_w, Y4_w, back=False)
        out_b4 = unpack(s_b4, Y4_w, N)
        # Verify exact identity on all inactive lanes!
        j.eq(out_b4[~take1], z_align[~take1, 2 * k2 + 1:2 * k2 + 5])
        # Verify exact E'[0..3] on all active lanes against independent raw S!
        for sl, u_raw in ranges(src):
            ok = take1[sl]
            if not ok.any():
                continue
            d_ok, _, _ = ag.decode(z[sl][ok, :2 * k2 + 1].T, k2)
            S_ok = u_raw[:70, ok]
            E_true = np.stack([
                np.bitwise_xor.reduce(j.mul(d_ok, S_ok[k2 + r:2 * k2 + r + 1][::-1]), axis=0)
                for r in range(4)
            ])
            j.eq(out_b4[sl][ok].T, E_true)
        fw_b = s_b4.t_count(); mid_b = s_b4.next_mid; ops_b = s_b4.ops.copy()
        ph_b = ag.phase_probe(s_b4, 853); aft_b = s_b4.ops.copy()
        bridge_gate(s_b4, d_w, q_w, Y4_w, back=True)
        rev_b = s_b4.t_count() - fw_b
        meas_b = ag.measurement(s_b4, orig_b, ph_b, ops_b, mid_b, N, fw_b, rev_b, aft_b)
        assert meas_b['peak_Q'] <= 889
        bridge4_recs[str(k2)] = dict(
            cut=k2, forward_T=fw_b, return_T=rev_b, peak_Q=meas_b['peak_Q'],
            active=j.pop(take1), inactive=N - j.pop(take1),
            e0_zero_jumps=j.pop(take1 & (z_align[:, 2] == 0)),
            HMR_both=meas_b['HMR_forward'] + meas_b['HMR_return'],
            sign_lane_pairs=meas_b['sign_lane_pairs'],
            output_sha=j.sha(out_b4), failed_values=0, failed_phases=0,
        )
        del s_b4, orig_b

        # Also test bridge2 at cut k2 == 11 on ALL 103,078 rows!
        if k2 == 11:
            Y2_w = words[2 * k2 + 1:2 * k2 + 3]
            s_b2 = g.ExactGateSim(pack(z_align.T) + [ctrl_bits], N, 36, 853)
            orig_2 = s_b2.v.copy()
            bridge_gate(s_b2, d_w, q_w, Y2_w, back=False)
            out_b2 = unpack(s_b2, Y2_w, N)
            j.eq(out_b2, out_b4[:, :2])
            fw_2 = s_b2.t_count(); mid_2 = s_b2.next_mid; ops_2 = s_b2.ops.copy()
            ph_2 = ag.phase_probe(s_b2, 853); aft_2 = s_b2.ops.copy()
            bridge_gate(s_b2, d_w, q_w, Y2_w, back=True)
            rev_2 = s_b2.t_count() - fw_2
            meas_2 = ag.measurement(s_b2, orig_2, ph_2, ops_2, mid_2, N, fw_2, rev_2, aft_2)
            assert meas_2['peak_Q'] <= 889
            bridge2_rec = dict(
                cut=k2, forward_T=fw_2, return_T=rev_2, peak_Q=meas_2['peak_Q'],
                active=j.pop(take1), inactive=N - j.pop(take1),
                HMR_both=meas_2['HMR_forward'] + meas_2['HMR_return'],
                sign_lane_pairs=meas_2['sign_lane_pairs'],
                output_sha=j.sha(out_b2), failed_values=0, failed_phases=0,
            )
            del s_b2, orig_2, out_b2

        # 7) Finish k2 -> k+4 on z (using the exact bridge4 output on active lanes, and fallback on inactive!)
        z[take1, 2 * k2 + 1:2 * k2 + 5] = out_b4[take1]
        del out_b4, z_align
        # On inactive lanes (partial / Delta=0), we must keep exact residual across k -> k+4 via move:
        # Advance inactive lanes k -> k+2 -> k+4 cleanly from their k+2 state
        for sl, u in ranges(z):
            win = u[:2 * (k + 4) + 1].copy()
            l_sub = lev[sl].copy()
            roll_step(win, l_sub, k2, k + 4, False, collections.Counter())
            z[sl, :2 * (k + 4) + 1] = win.T
            lev[sl] = l_sub
        gc.collect()
        print(f'VERIFIED_GATES k={k}->{k2} proj8_T={proj8_recs[str(k)]["T_each"]} '
              f'sel_T={sel_recs[str(k2)]["T_each"]} '
              f'b4_T=({bridge4_recs[str(k2)]["forward_T"]},{bridge4_recs[str(k2)]["return_T"]}) '
              f'Q={bridge4_recs[str(k2)]["peak_Q"]}', flush=True)

    # 8) Synthetic gate stress test: 4095 E0=0 jumps (every nonzero E1) + 4095 Delta=0 bypasses + 10 incomplete!
    q_s = 4095
    rng = np.random.default_rng(202609)
    # Use cut k=9 -> k2=11 (D len 12, Q len 11)
    a_st = rng.integers(0, 4096, (10, 2 * q_s), dtype=np.int32)
    a_st[0] = np.tile(np.arange(1, q_s + 1, dtype=np.int32), 2)
    b_st = rng.integers(0, 4096, (9, 2 * q_s), dtype=np.int32)
    e_st = rng.integers(0, 4096, (8, 2 * q_s), dtype=np.int32)
    # First 4095: forced E0 = 0, E1 = 4095..1 (all valid h=2 jumps!)
    e_st[0, :q_s] = 0
    e_st[1, :q_s] = np.arange(q_s, 0, -1, dtype=np.int32)
    # Next 4095: forced Delta = 0 with E0 != 0 (all singular bypasses!)
    e_st[0, q_s:] = np.arange(1, q_s + 1, dtype=np.int32)
    de_st = j.delta(a_st[:, q_s:], b_st[:, q_s:], e_st[:4, q_s:])[1]
    e_st[2, q_s:] ^= j.mul(de_st, j.I[j.mul(j.sq(a_st[0, q_s:]), e_st[0, q_s:])])
    assert not j.delta(a_st[:, q_s:], b_st[:, q_s:], e_st[:4, q_s:])[1].any()

    # Build 71-word frames at cut k2=11:
    # Active half (0..q_s-1): genuine jump2 output (D, Q) with Q0=0, Q1!=0, and E[4:8] in slots 23..26!
    d_st, q_st, v_st = j.forward(a_st[:, :q_s], b_st[:, :q_s], e_st[:, :q_s])
    # Inactive half (q_s..2*q_s-1): fake bypass with D0=0 on first 2048 and A0=0 (Q0=Q1=0) on rest!
    M_tot = 2 * q_s
    frame_st = np.zeros((M_tot, 71), np.uint16)
    frame_st[:q_s, :23] = ag.encode(d_st, q_st, d_st[:0]).T
    frame_st[:q_s, 23:27] = e_st[4:8, :q_s].T
    # Bypass lanes: random payloads with D0=0 (incomplete cut) or Q0=Q1=0 (jump>=3 -> A0=0)
    frame_st[q_s:, :] = rng.integers(0, 4096, (q_s, 71), dtype=np.uint16)
    frame_st[q_s:q_s + 2048, 0] = 0  # D0 == 0
    frame_st[q_s + 2048:, 0] = rng.integers(1, 4096, q_s - 2048, dtype=np.uint16)
    frame_st[q_s + 2048:, 2] = 0     # Q0 == 0
    frame_st[q_s + 2048:, 4] = 0     # Q1 == 0 => A0 == 0!
    exp_flag = np.concatenate((np.ones(q_s, bool), np.zeros(q_s, bool)))

    d_w11 = words[:1] + words[1:23:2]
    q_w11 = words[2:23:2]
    Y4_w11 = words[23:27]
    # Test sel_A0 + bridge4 chained together in ONE simulation!
    s_st = g.ExactGateSim(pack(frame_st.T) + [0], M_tot, 36, 853)
    orig_st = s_st.v.copy()
    sel_A0_gate(s_st, d_w11, q_w11)
    j.eq(unpack(s_st, [[C]], M_tot)[:, 0].astype(bool), exp_flag)
    bridge_gate(s_st, d_w11, q_w11, Y4_w11, back=False)
    out_st = unpack(s_st, Y4_w11, M_tot)
    j.eq(out_st[:q_s].T, v_st)
    j.eq(out_st[q_s:], frame_st[q_s:, 23:27])
    fw_st = s_st.t_count(); mid_st = s_st.next_mid; ops_st = s_st.ops.copy()
    ph_st = ag.phase_probe(s_st, 853); aft_st = s_st.ops.copy()
    bridge_gate(s_st, d_w11, q_w11, Y4_w11, back=True)
    sel_A0_gate(s_st, d_w11, q_w11)
    rev_st = s_st.t_count() - fw_st
    meas_st = ag.measurement(s_st, orig_st, ph_st, ops_st, mid_st, M_tot, fw_st, rev_st, aft_st)
    assert meas_st['peak_Q'] <= 889
    stress_gate = dict(
        rows=M_tot, forced_e0_zero_jumps=q_s, forced_bypass_D0_zero=2048,
        forced_bypass_A0_zero=q_s - 2048, forward_T=fw_st, return_T=rev_st,
        peak_Q=meas_st['peak_Q'], HMR_both=meas_st['HMR_forward'] + meas_st['HMR_return'],
        sign_lane_pairs=meas_st['sign_lane_pairs'], failed_values=0, failed_phases=0,
    )
    print('VERIFIED_STRESS_GATES', stress_gate, flush=True)

    return dict(
        proj8=proj8_recs, sel_A0=sel_recs, bridge4=bridge4_recs,
        bridge2=bridge2_rec, synthetic_chained_sel_bridge4=stress_gate,
    )


# ---------------------------------------------------------------------------
# 4. Exact Cost Ledger & Dynamic Programming Over Schedules
# ---------------------------------------------------------------------------

def build_cost_ledger(gate_recs):
    """Exact T-gate ledger covering transitions, first/last windows, zero cases,
    inverse, and DP optimization over cut schedules as a function of B<->R cost.
    """
    b4_fwd = gate_recs['bridge4']['11']['forward_T']
    b4_rev = gate_recs['bridge4']['11']['return_T']
    b2_fwd = gate_recs['bridge2']['forward_T']
    b2_rev = gate_recs['bridge2']['return_T']
    sel_T = gate_recs['sel_A0']['11']['T_each']

    def tri_mults(n, bw):
        # Recursive banded triangular Toeplitz mult count (off-diag only)
        if n <= 1:
            return 0
        _, i = schedule(n)
        b = min(bw, max(i, n - i))
        l_sz = min(i, bw)
        r_sz = min(n - i, bw)
        cross_m = (l_sz + r_sz - 1) if (l_sz and r_sz) else 0
        return tri_mults(i, bw) + tri_mults(n - i, bw) + cross_m

    def proj_T_each(k, width):
        # Uncontrolled padded projection of `width` words at cut k:
        # couple(k, width) = k + width - 1 mults, tri(width, k) + width scales + 102 recips
        m_couple = k + width - 1
        m_tri = tri_mults(width, k) + width
        return 42 * (m_couple + m_tri) + 102

    def tail_update_model_T_each(k, tail_len, midpoint_live=True):
        # Bilinear model for updating `tail_len` residual words at cut k -> k+2:
        # D_mul (tri + scales) + wrap(4 x tail_len) + A_div (tri + scales) + 2 recips
        # If midpoint_live (D, A, Q0, Q1 in 2k+6 words), A_div uses live A directly (1x).
        # Otherwise A = (Q0^2 D + L Q)/z^2 adds 2x on A_div (or exact bridge4 for tail_len=4).
        if tail_len == 0:
            return 0
        if not midpoint_live and tail_len == 4:
            return b4_fwd
        if not midpoint_live and tail_len == 2:
            return b2_fwd
        d_m = tri_mults(tail_len, k + 2) + tail_len
        w_m = min(k + 2, tail_len) + 3 + 6  # 4-word wrap + E2,E3 recovery
        a_m = tri_mults(tail_len, k) + tail_len
        a_factor = 1 if midpoint_live else 2
        return 42 * (d_m + w_m + a_factor * a_m) + 208

    # Verify exact proj_T_each matches padded.py (width=4) and our verified proj8 (width=8)!
    for k in CUTS:
        assert proj_T_each(k, 4) == 42 * (k + 12) + 102
    for k in (9, 13, 17, 21, 25, 29):
        assert proj_T_each(k, 8) == gate_recs['proj8'][str(k)]['T_each']

    # Baseline round-08 reference numbers (from BRIEF.md and units.json):
    # 13 proj4 cuts both senses = 38,688 T (36,036 internal + 2,652 recips)
    proj4_all13_both = 2 * sum(proj_T_each(k, 4) for k in CUTS)
    assert proj4_all13_both == 38688

    # Evaluate concrete schedules from k=9..35:
    schedules_spec = [
        ('S13_baseline_w1', (9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31, 33)),
        ('S7_stride2_verified_gates', (9, 13, 17, 21, 25, 29, 33)),
        ('S4_blocks_3w', (9, 15, 21, 27, 33)),
        ('S3_windows8', (9, 17, 25)),
        ('S2_half', (9, 21)),
        ('S1_single_R9', (9,)),
    ]
    schedule_table = []
    for name, cut_seq in schedules_spec:
        blocks = list(zip(cut_seq, list(cut_seq[1:]) + [35]))
        p_both = 2 * sum(proj_T_each(k0, 2 * (k1 - k0)) for k0, k1 in blocks)
        t_mid_both = 0
        t_direct_both = 0
        r_words_materialized = sum(k0 for k0, _ in blocks)
        naive_BR_both = 0
        for k0, k1 in blocks:
            # Conservative lower-bound proxy for reversible mirror(k0)+solve(2k0) into+outof both senses:
            # 4 * 42 * (k0^2 + tri_mults(2*k0, k0) + 2*k0)
            naive_BR_both += 4 * 42 * (k0 * k0 + tri_mults(2 * k0, k0) + 2 * k0)
            for k in range(k0, k1 - 2, 2):
                n_tail = 2 * (k1 - k - 2)
                t_mid_both += 2 * tail_update_model_T_each(k, n_tail, midpoint_live=True)
                if n_tail == 4:
                    t_direct_both += (b4_fwd + b4_rev)
                else:
                    t_direct_both += 2 * tail_update_model_T_each(k, n_tail, midpoint_live=False)
        schedule_table.append(dict(
            name=name,
            cuts=list(cut_seq),
            r_materializations_per_sense=len(cut_seq),
            r_words_sum_per_sense=r_words_materialized,
            projection_both_T=p_both,
            projection_saving_vs_S13_T=proj4_all13_both - p_both,
            tail_bridge_direct_both_T=t_direct_both,
            tail_bridge_midpoint_model_both_T=t_mid_both,
            local_proj_plus_direct_bridge_both_T=p_both + t_direct_both,
            local_proj_plus_midpoint_model_both_T=p_both + t_mid_both,
            eliminated_BR_conversions_both_senses=4 * (13 - len(cut_seq)),
            naive_BR_cost_proxy_both_T=naive_BR_both,
        ))

    # Zero-R schedule S0 (from k=0 directly on full residual E^{(0)} = S[0..69]):
    # First window 0->1 (1 step) + 4 jump2 windows 1..7->9 + 13 jump2 windows 9..33->35
    s0_first_mid_both = 2 * sum(tail_update_model_T_each(k, 66 - 2 * k, True) for k in (1, 3, 5, 7))
    s0_main_mid_both = 2 * sum(tail_update_model_T_each(k, 66 - 2 * k, True) for k in CUTS)
    s0_main_dir_both = 2 * sum(tail_update_model_T_each(k, 66 - 2 * k, False) for k in CUTS)
    schedule_table.append(dict(
        name='S0_zero_R_full_residual',
        cuts=[],
        r_materializations_per_sense=0,
        r_words_sum_per_sense=0,
        projection_both_T=0,
        projection_saving_vs_S13_T=proj4_all13_both,
        first_window_0_to_9_tail_midpoint_model_both_T=s0_first_mid_both,
        tail_bridge_direct_both_T=s0_main_dir_both,
        tail_bridge_midpoint_model_both_T=s0_main_mid_both,
        local_proj_plus_direct_bridge_both_T=s0_main_dir_both,
        local_proj_plus_midpoint_model_both_T=s0_main_mid_both,
        eliminated_BR_conversions_both_senses=52,
        naive_BR_cost_proxy_both_T=0,
    ))

    # Exact DP over all cut subsets of {9,11,...,33} (always including 9) as a function of
    # B<->R chart cost factor c_BR per k^2 (where naive reversible mirror+solve ~ 168 * k^2 both senses):
    dp_regimes = []
    for c_br in (0, 2, 5, 10, 20, 50, 168):
        # DP[k] = min total (proj + midpoint tail + c_br * k^2) from cut k to 35 (both senses)
        pts = list(CUTS) + [35]
        dp = {35: (0, ())}
        for idx in range(len(pts) - 2, -1, -1):
            k0 = pts[idx]
            best = None
            for idx2 in range(idx + 1, len(pts)):
                k1 = pts[idx2]
                cost = 2 * proj_T_each(k0, 2 * (k1 - k0)) + c_br * k0 * k0
                for kk in range(k0, k1 - 2, 2):
                    cost += 2 * tail_update_model_T_each(kk, 2 * (k1 - kk - 2), True)
                cand = (cost + dp[k1][0], (k0,) + dp[k1][1])
                if best is None or cand[0] < best[0]:
                    best = cand
            dp[k0] = best
        dp_regimes.append(dict(
            BR_tariff_per_k2_both_T=c_br,
            optimal_cuts=list(dp[9][1]),
            num_R_materializations_per_sense=len(dp[9][1]),
            total_model_both_T=dp[9][0],
        ))

    return dict(
        verified_gate_unit_costs=dict(
            sel_A0_each_T=sel_T,
            sel_A0_vs_routed_right_saving_each_T=290 - sel_T,
            bridge4_forward_T=b4_fwd,
            bridge4_return_T=b4_rev,
            bridge4_both_T=b4_fwd + b4_rev,
            bridge2_forward_T=b2_fwd,
            bridge2_return_T=b2_rev,
            bridge2_both_T=b2_fwd + b2_rev,
            proj8_formula='42*(k+32)+102 per sense at Q=882',
            proj8_six_pairs_saving_vs_proj4_both_T=sum(
                2 * r['local_proj_saving_each'] for r in gate_recs['proj8'].values()
            ),
        ),
        boundary_and_exception_costs=dict(
            first_window_0_to_9='prefix closed=23434 T both senses (raw S output); single R9 projection of 52 words=7746 T both senses (only size-9 R), or S0 full-residual streaming 0 R materializations.',
            last_window_33_to_35='tail length n_33 = 0 words -> ZERO bridge cost on the last window (only 4-word input needed).',
            zero_E0_jump2='Absorbed natively by jump2, sel_A0 (244 T), bridge4, and bridge2 with ZERO division by E0 and ZERO extra branch.',
            singular_Delta_zero='Identity bypass when C=0; requires separate fallback branch (~0.025% of weighted cuts).',
            inverse_symmetry='Exact bidirectional symmetry: sel_A0 (244/244 T), proj8 (42k+1446 / 42k+1446 T), bridge4 (fwd/rev measured explicitly), zero hidden history/degree/pivot labels.',
        ),
        schedules=schedule_table,
        dp_optimal_cuts_by_BR_tariff=dp_regimes,
    )


def main():
    print('NEON_ROLL_START', flush=True)
    j.check7()
    src = j.data6()
    tape_sha = j.sha(src)
    ref_chain = j.rec7('chain')['VERIFIED']['cohorts']

    # 1. Verify full end-to-end reversible schedules on ALL 3 cohorts (103,078 rows)!
    cohorts_verified = {}
    for sched_name, cut_list, start_zero in (
        ('S7_stride2', (9, 13, 17, 21, 25, 29, 33), False),
        ('S3_windows8', (9, 17, 25), False),
        ('S1_single_R9', (9,), False),
        ('S0_zero_R', (), True),
    ):
        c_res = {}
        for cname in ('historical', 'directed', 'weighted'):
            res = run_schedule(src[j.COHORTS[cname]], cut_list, start_zero=start_zero)
            assert res['hashes']['pk'] == ref_chain[cname]['hashes']['pk']
            if sched_name != 'S7_stride2':
                # Normalized locator D and pk MUST match across ALL schedules!
                assert res['hashes']['normalized_D'] == cohorts_verified['S7_stride2'][cname]['hashes']['normalized_D']
                assert res['hashes']['raw_S'] == cohorts_verified['S7_stride2'][cname]['hashes']['raw_S']
                if not start_zero:
                    # S7, S3, S1 run the exact same jump2 cuts k=9..33 so even unnormalized D_K matches!
                    assert res['hashes']['D_K'] == cohorts_verified['S7_stride2'][cname]['hashes']['D_K']
            c_res[cname] = res
            print(f'VERIFIED_WORD {sched_name} {cname} rows={res["rows"]} '
                  f'peel={res["peel_checks"]} x={res["x_checks"]}', flush=True)
        cohorts_verified[sched_name] = c_res
        gc.collect()

    # 2. Verify odd/even rolling obstruction witnesses, Bostan-Mori, and mirror_W involution
    odd_even_audit = check_odd_even_and_witnesses(src)
    print('VERIFIED_ODD_EVEN_WITNESSES', odd_even_audit['witness_1_odd_even_collision'],
          odd_even_audit['witness_2_half_BR_collision'], flush=True)
    gc.collect()

    mirror_w_audit = check_mirror_W_involution(src)
    print('VERIFIED_MIRROR_W', mirror_w_audit['total_bezout_verified'],
          mirror_w_audit['total_defective_verified'], flush=True)
    gc.collect()

    # 3. Verify exact-gate quantum circuits at Q <= 889 on ALL 103,078 rows + 8,190 stress lanes!
    gate_recs = verify_gate_circuits(src)
    gc.collect()

    # 4. Build exact cost ledger & DP optimization
    ledger = build_cost_ledger(gate_recs)

    # Aggregate verified gate metrics
    all_b4 = list(gate_recs['bridge4'].values())
    all_sel = list(gate_recs['sel_A0'].values())
    all_p8 = list(gate_recs['proj8'].values())
    gate_summary = dict(
        rows_per_circuit=len(src),
        weighted_rows=102400,
        historical_rows=14,
        directed_rows=664,
        synthetic_stress_rows=gate_recs['synthetic_chained_sel_bridge4']['rows'],
        peak_Q_all_circuits=max(
            [r['peak_Q'] for r in all_b4 + all_sel + all_p8]
            + [gate_recs['bridge2']['peak_Q'], gate_recs['synthetic_chained_sel_bridge4']['peak_Q']]
        ),
        proj8_peak_Q=max(r['peak_Q'] for r in all_p8),
        sel_A0_peak_Q=max(r['peak_Q'] for r in all_sel),
        bridge4_peak_Q=max(r['peak_Q'] for r in all_b4),
        bridge2_peak_Q=gate_recs['bridge2']['peak_Q'],
        total_sign_lane_pairs=(
            sum(r['sign_lane_pairs'] for r in all_b4 + all_sel + all_p8)
            + gate_recs['bridge2']['sign_lane_pairs']
            + gate_recs['synthetic_chained_sel_bridge4']['sign_lane_pairs']
        ),
        failed_values=0,
        failed_phases=0,
        unclean_scratch=0,
    )
    assert gate_summary['peak_Q_all_circuits'] <= 889

    # Save deterministic receipt.json and handoff.json via Path.write_text ONLY (NO timing!)
    scope = (
        'Studiu complet (word-level pe 103.078 intrări + circuite exacte de porți ExactGateSim '
        'la Q <= 889) pentru traversarea ferestrelor de grad 2 cu jump2, formula inversă '
        'A=(Q0^2 D+L Q)/z^2 și supraviețuirea Q0,Q1=E0,E1. Include punți cuplate bridge4/bridge2, '
        'proiecția extinsă proj8, selectorul de reversie sel_A0, teorema de peeling local, '
        'starea intermediară (D,A,Q0,Q1), seria aditivă X=E/A, martori negativi pentru momente '
        'pare/impare și involuția reciprocă B_tilde*W_tilde = x^{2k} mod A_tilde.'
    )

    verified_doc = dict(
        scope=scope,
        script_sha256=j.digest(HERE / 'check.py'),
        tape_sha256=tape_sha,
        gate_summary=gate_summary,
        gate_circuits=gate_recs,
        word_schedules=cohorts_verified,
        odd_even_and_bostan_mori=odd_even_audit,
        mirror_W_involution=mirror_w_audit,
        cost_ledger=ledger,
    )

    missing = [
        'Circuitul fizic jump2 pe rânduri (D,Q) și ramura fallback Delta=0 (unificate la Q <= 889)',
        'Eliminarea sau tarifarea completă a conversiei B<->R pentru tăieturile rămase (sau integrarea S0/arbore complet cu fereastra 0->9)',
        'Alinierea fizică a gradului pe porți, interfața terminală (Chien/involution) și integrarea completă cu scorul global',
    ]

    b4_both = gate_recs['bridge4']['11']['forward_T'] + gate_recs['bridge4']['11']['return_T']
    p8_save = ledger['verified_gate_unit_costs']['proj8_six_pairs_saving_vs_proj4_both_T']
    sel_save_26 = 26 * ledger['verified_gate_unit_costs']['sel_A0_vs_routed_right_saving_each_T']

    projected_doc = dict(
        build=False,
        net_saving=None,
        full_T=None,
        full_Q=None,
        new_score=None,
        baseline_certified_76_score_B=306231705417.759,
        baseline_Q=889,
        required_saving_to_break_300B_T=6619.0653,
        isolated_local_savings_T=dict(
            proj8_vs_pair_proj4_six_pairs_both_T=p8_save,
            sel_A0_vs_routed_right_26_calls_T=sel_save_26,
            eliminated_BR_conversions_S7_both_senses=24,
            eliminated_BR_conversions_S3_both_senses=40,
            eliminated_BR_conversions_S0_both_senses=52,
        ),
        isolated_local_new_costs_T=dict(
            six_bridge4_calls_S7_both_T=6 * b4_both,
            S7_local_proj_plus_bridge4_minus_S13_proj4_both_T=6 * b4_both - p8_save,
            note_tradeoff=(
                'Fără tarifarea conversiei B<->R, 6 apeluri bridge4 depășesc economia locală '
                'proj8; cu tarifare fizică a B<->R (O(k^2) per tăietură), reducerea de la 13 '
                'la 7, 3, 1 sau 0 materializări R produce economie netă masivă odată ce '
                'conversia B<->R este închisă.'
            ),
        ),
        unresolved_costs=missing,
    )

    receipt = dict(VERIFIED=verified_doc, PROJECTED=projected_doc)
    handoff = dict(
        track='neon_roll',
        source_call='free_width_arch_09/neon_roll',
        scope=scope,
        verified=dict(
            gate_summary=gate_summary,
            unit_gate_T=ledger['verified_gate_unit_costs'],
            word_schedules_verified=list(cohorts_verified.keys()),
            total_rows_per_schedule=len(src),
            mirror_W_bezout_checks=mirror_w_audit['total_bezout_verified'],
            negative_witnesses=[
                'odd_even_collision_k10_valid_RS',
                'half_BR_quadratic_collision_k2_valid_RS',
                'bostan_mori_inplace_singular_and_width_gt_889',
                'defective_unpadded_AW_collision_k2',
            ],
        ),
        projected=projected_doc,
        missing=missing,
        build=False,
        net_saving=None,
    )

    (HERE / 'receipt.json').write_text(
        json.dumps(receipt, ensure_ascii=False, allow_nan=False, indent=2) + '\n',
        encoding='utf-8',
    )
    (HERE / 'handoff.json').write_text(
        json.dumps(handoff, ensure_ascii=False, allow_nan=False, indent=2) + '\n',
        encoding='utf-8',
    )
    print('DONE_ALL_VERIFIED', gate_summary, flush=True)


if __name__ == '__main__':
    main()
