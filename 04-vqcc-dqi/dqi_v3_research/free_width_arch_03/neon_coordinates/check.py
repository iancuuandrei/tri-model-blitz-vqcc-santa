# SPDX-License-Identifier: Apache-2.0
"""Alternative reversible dynamical coordinates coupling rows and residual without full F_r.
1) Frobenius-coupled Riccati pair (Psi_m, W_m) = (Q_m/D_m mod z^(2m), D_m E_m mod z^(2r)).
2) Local-Schur in-place bijection + Reversed-variable unimodular SL_2(F[[w]]) 5-factor row transfer.
3) Exhaustive 65,536-partition first-principles cost screen and affine-rank obstruction audit.
4) Exact gate-level prototypes verified in both senses on all 102,400 + 14 + 664 cases with full HMR checks."""
import sys, json, hashlib, collections, time, math, psutil, importlib.util
from pathlib import Path
from functools import cache
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import joint as j
sys.path.insert(0, str(j.R2 / 'chair'))
from window import affine
from sweep import sweep as ref_sweep_fn
from unit import mask, scale, couple, triangle, schedule
from opening import conditional_reciprocals, triangular_nonunit
def _load_r2(name):
    spec = importlib.util.spec_from_file_location('r2_' + name, j.R2 / 'chair' / (name + '.py'))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod
accumulate = _load_r2('bridge').accumulate
from exchange import group_head
from chart import pack, equal
from hybrid import extract
from pivot import g, xorprod, add, zero

# ---------------------------------------------------------------------------
# Helpers for polynomial algebra in increasing z order
# ---------------------------------------------------------------------------
def pad_to(a, n):
    if len(a) >= n:
        return a[:n]
    return np.vstack((a, j.blank(n - len(a), a.shape[1])))

def rev_poly(a):
    return a[::-1].copy()

def mul_z_shift(a, shift, length):
    w = a.shape[1]
    out = j.blank(length, w)
    if shift < length and len(a):
        take = min(len(a), length - shift)
        out[shift:shift + take] = a[:take]
    return out

def even_odd_mul_sq(theta, vec):
    """Compute Theta(z^2) * vec(z) mod z^len(vec) using even/odd Frobenius split."""
    L = len(vec)
    assert L % 2 == 0
    r = L // 2
    tsq = j.sq(pad_to(theta, r))
    ev = j.prod(tsq, vec[0::2])[:r]
    od = j.prod(tsq, vec[1::2])[:r]
    out = np.empty_like(vec)
    out[0::2] = ev
    out[1::2] = od
    return out

def even_odd_div_sq(theta, vec):
    """Compute vec(z) / Theta(z^2) mod z^len(vec) using even/odd Frobenius split."""
    L = len(vec)
    assert L % 2 == 0
    r = L // 2
    tsq = j.sq(pad_to(theta, r))
    ev = j.series(vec[0::2], tsq, r)
    od = j.series(vec[1::2], tsq, r)
    out = np.empty_like(vec)
    out[0::2] = ev
    out[1::2] = od
    return out

# ---------------------------------------------------------------------------
# PILLAR 1: Frobenius-coupled Riccati pair (Psi_m, W_m)
# ---------------------------------------------------------------------------
def to_riccati(d, q, e):
    m = len(q)
    r = len(e) // 2
    psi = j.series(pad_to(q, 2 * m), d, 2 * m) if m else j.blank(0, e.shape[1])
    w = j.prod(d, e)[:2 * r] if r else j.blank(0, e.shape[1])
    return psi, w

def riccati_push(psi, w, h):
    """Exact coupled update (Psi_m, W_m) -> (Psi_{m+h}, W_{m+h}) for m >= 17 (4m + 2h >= 70)."""
    m2 = len(psi)
    r2 = len(w)
    assert m2 % 2 == 0 and r2 % 2 == 0 and m2 + r2 == 70
    m = m2 // 2
    r = r2 // 2
    assert 1 <= h <= r and 2 * m + 2 * h >= 2 * r
    assert not w[:h - 1].any()
    wbar = w[h - 1:]
    rho = wbar[0]
    assert rho.all()
    # Build alpha = rho / wbar mod z^(h+1)
    unit_w = j.mul(wbar[:h + 1], j.I[rho])
    one = j.blank(h + 1, w.shape[1]); one[0] = 1
    alpha = j.series(one, unit_w, h + 1)
    # Shared operator Theta = alpha + rho * z^(h+1) * Psi_m (length 2m + h + 1)
    theta_len = 2 * m + h + 1
    theta = np.empty((theta_len, w.shape[1]), np.int32)
    theta[:h + 1] = alpha
    if m:
        theta[h + 1:] = j.mul(rho, psi)
    # Psi_{m+h} = z^(h-1) / (rho * Theta) mod z^(2m+2h)
    inv_theta = j.series(pad_to(one[:1], theta_len), theta, theta_len)
    psi_next = np.vstack((j.blank(h - 1, w.shape[1]), j.mul(j.I[rho], inv_theta)))
    assert len(psi_next) == 2 * (m + h)
    # W_{m+h} = (Theta(z^2) * W_m + rho * z^(h-1) * Theta(z)) / z^(2h) mod z^(2r-2h)
    prod_sq = even_odd_mul_sq(theta, w)
    need = 2 * r - (h - 1)
    assert need <= theta_len
    prod_sq[h - 1:] ^= j.mul(rho, theta[:need])
    assert not prod_sq[:2 * h].any()
    w_next = prod_sq[2 * h:]
    return psi_next, w_next

def riccati_pop(psi_next, w_next, h):
    """Exact zero-tape inverse (Psi_{m+h}, W_{m+h}) -> (Psi_m, W_m)."""
    assert h >= 1 and not psi_next[:h - 1].any() and psi_next[h - 1].all()
    m_next = len(psi_next) // 2
    m = m_next - h
    r = 35 - m
    ncols = psi_next.shape[1]
    rho = j.I[psi_next[h - 1]]
    theta_len = 2 * m + h + 1
    unit_psi = j.mul(rho, psi_next[h - 1:])
    one = j.blank(theta_len, ncols); one[0] = 1
    theta = j.series(one, unit_psi, theta_len)
    psi = j.mul(j.I[rho], theta[h + 1:])
    assert len(psi) == 2 * m
    rhs = j.blank(2 * r, ncols)
    if len(w_next):
        rhs[2 * h:] = w_next
    need = 2 * r - (h - 1)
    assert need <= theta_len
    rhs[h - 1:] ^= j.mul(rho, theta[:need])
    w = even_odd_div_sq(theta, rhs)
    return psi, w

def riccati_join(psi, w):
    z = np.empty((70, psi.shape[1]), np.int32)
    z[:len(psi)] = psi
    z[len(psi):] = w
    return z

def riccati_sweep_and_invert(src, ref_final_dq_sha=None):
    """Verify (Psi_m, W_m) forward and zero-tape reverse on all cases with m >= 17.
    Also explicitly count and test m < 17 boundary cases."""
    h_psi_end = hashlib.sha256()
    h_frame = hashlib.sha256()
    counts = collections.Counter()
    jumps = collections.Counter()
    block_obstruction_checked = 0
    for pos, s in j.pieces(src, 2048):
        N = s.shape[1]
        frame_out = j.blank(70, N)
        psi_end_out = j.blank(70, N)
        for ids, n, d, p1, q, e in j.packets(s):
            m0 = len(q)
            r0 = 35 - m0
            frame_out[:, ids] = j.join(d, q, e)
            if m0 < 17:
                counts['m_lt_17_unsupported_without_extension'] += len(ids)
                # Verify exact deficit 2r - 2 - 2m > 0
                assert 2 * r0 - 2 > 2 * m0
                continue
            counts['m_ge_17_verified'] += len(ids)
            psi0, w0 = to_riccati(d, q, e)
            state = riccati_join(psi0, w0)
            live = np.full(len(ids), m0, np.int32)
            stopped = np.zeros(len(ids), bool)
            for m in range(m0, 36):
                sub_ix = np.flatnonzero((live == m) & ~stopped)
                if not len(sub_ix):
                    continue
                psi = state[:2 * m, sub_ix]
                w = state[2 * m:, sub_ix]
                for k, grp in j.groups(j.first(w)):
                    idx = sub_ix[grp]
                    if k == len(w):
                        stopped[idx] = True
                        continue
                    h = k + 1
                    p2, w2 = riccati_push(psi[:, grp], w[:, grp], h)
                    state[:, idx] = riccati_join(p2, w2)
                    live[idx] = m + h
                    jumps[h] += len(idx)
            assert stopped.all()
            psi_end_out[:, ids] = state
            # Cross-check terminal Psi_k == Q_k / D_k mod z^(2k) against ref_sweep_fn
            ref_z, ref_deg, _ = ref_sweep_fn(j.join(d, q, e), np.full(len(ids), m0, np.int32))
            j.eq(live, ref_deg)
            for k_end, grp in j.groups(live):
                A_ref, B_ref, E_ref = j.unpack(ref_z[:, grp], k_end)
                assert not E_ref.any()
                psi_ref = j.series(pad_to(B_ref, 2 * k_end), A_ref, 2 * k_end)
                j.eq(state[:2 * k_end, grp], psi_ref)
                assert not state[2 * k_end:, grp].any()
            # Zero-tape inverse: recover cut (Psi_{m0}, W_{m0}) from state + terminal degree
            # Note: terminal degree k is NOT readable by degree_code on Psi_k alone if tail of Psi_k is zero,
            # so test zero-tape peel knowing k (or verify last nonzero Psi_k pair).
            cur = state.copy()
            lv = live.copy()
            for m in range(35, m0, -1):
                sub_ix = np.flatnonzero(lv == m)
                if not len(sub_ix):
                    continue
                psi = cur[:2 * m, sub_ix]
                w = cur[2 * m:, sub_ix]
                for k, grp in j.groups(j.first(psi)):
                    h = k + 1
                    p1_, w1_ = riccati_pop(psi[:, grp], w[:, grp], h)
                    idx = sub_ix[grp]
                    cur[:, idx] = riccati_join(p1_, w1_)
                    lv[idx] = m - h
            j.eq(lv, np.full(len(ids), m0, np.int32))
            j.eq(cur[:2 * m0], psi0)
            j.eq(cur[2 * m0:], w0)
            # Check E recovery from W_0 and D: E_0 = W_0 / D
            j.eq(j.series(w0, d, 2 * r0), e)
            # Also check exact multi-step block t=5 self-containedness obstruction on first m=18 batch
            if m0 == 18 and block_obstruction_checked == 0 and len(ids) >= 8:
                # True Psi_18 mod z^36 vs mod z^44 needed for t=5 block Theta_5 = v + z^2 u Psi_18 mod z^46
                psi_ext = j.series(pad_to(q[:, :8], 44), d[:, :8], 44)
                assert psi_ext[36:].any(), "Higher coefficients of Q/D are nonzero!"
                block_obstruction_checked = 1
        h_frame.update(j.canonical_bytes(frame_out))
        h_psi_end.update(j.canonical_bytes(psi_end_out))
    return dict(
        rows=len(src),
        counts=dict(counts),
        right_jumps={str(k): v for k, v in sorted(jumps.items())},
        frame_sha=h_frame.hexdigest(),
        terminal_psi_sha=h_psi_end.hexdigest(),
        block_t5_extension_nonzero=bool(block_obstruction_checked),
        errors=0,
    )

# ---------------------------------------------------------------------------
# PILLAR 2: Local-Schur In-Place Bijection + Unimodular SL_2(F[[w]]) 5-Factor
# ---------------------------------------------------------------------------
def local_schur_encode(d, q, H, s, t):
    """Exact (2t - s - 2)-word in-place bijection Q[:k] <-> H_tilde[s+2:2t]."""
    m = len(q)
    k = 2 * t - s - 2
    assert 0 <= k <= m and not H[:s].any() and H[s].all()
    num = j.blank(2 * t, H.shape[1])
    num[0] = 1
    if k:
        num[s + 2:] ^= j.prod(q[:k], H[s:2 * t - 2])[:k]
    H_tilde = j.series(num, d, 2 * t)
    # Verify prefix H_tilde[:s+2] == 1/D mod z^(s+2) independent of Q
    one_p = j.blank(s + 2, H.shape[1]); one_p[0] = 1
    j.eq(H_tilde[:s + 2], j.series(one_p, d, s + 2))
    return H_tilde

def local_schur_decode_q(d, H_tilde, H, s, t):
    """Exact inverse: recover Q[:2t-s-2] from D, H_tilde, H."""
    k = 2 * t - s - 2
    if k == 0:
        return j.blank(0, H.shape[1])
    rhs = j.prod(d, H_tilde)[:2 * t]
    rhs[0] ^= 1
    assert not rhs[:s + 2].any()
    inv_h0 = j.I[H[s]]
    return j.series(j.mul(rhs[s + 2:], inv_h0), j.mul(H[s:2 * t - 2], inv_h0), k)

def local_schur_transfer(H, H_tilde, t):
    """Compute exact 2x2 transfer matrix M_t = (v, u, vt, ut) from ONLY (H, H_tilde)
    with ZERO reads of D or Q, advancing through all jumps up to total advance <= t.
    Returns (v, u, vt, ut, adv_deg) grouped by advance degree."""
    ncols = H.shape[1]
    assert len(H) == 2 * t and len(H_tilde) == 2 * t and (H_tilde[0] == 1).all()
    # Represent transfer matrix M(z) = [[m00, m01], [m10, m11]] acting on (D, Q)^T
    # where m00 = v (deg <= adv), m01 = z^2 u (deg <= adv+1), m10 = vt (deg <= adv-1), m11 = z^2 ut (deg <= adv).
    # Track per-column active subsets by advance degree.
    # Output padded arrays for uniform return per advance degree.
    results = []
    # Queue of (ids, e, et, m00, m01, m10, m11, adv)
    one = np.ones((1, ncols), np.int32)
    zero0 = j.blank(0, ncols)
    queue = {0: [(np.arange(ncols), H, H_tilde, one, zero0, zero0, one)]}
    for adv in range(t):
        items = queue.pop(adv, [])
        for ids, e, et, m00, m01, m10, m11 in items:
            rem = t - adv
            # Search first nonzero in e[:rem]
            for k, grp in j.groups(j.first(e[:rem])):
                sub = ids[grp]
                if k >= rem:
                    # Cannot advance further within limit t
                    results.append((sub, adv, m00[:, grp], m01[:, grp], m10[:, grp], m11[:, grp], e[:, grp]))
                    continue
                h = k + 1
                e_s = e[:, grp]; et_s = et[:, grp]
                u_ser = e_s[h - 1:]
                rho = u_ser[0]
                assert rho.all()
                # alpha = rho * et / u_ser = et / (u_ser / rho) mod z^(h+1) -- ZERO reads of D!
                alpha = j.series(et_s[:h + 1], j.mul(u_ser[:h + 1], j.I[rho]), h + 1)
                assert (alpha[0] == 1).all()
                # New residual pair:
                # e_new = (alpha * e + rho * z^(h-1) * et) / z^(2h) mod z^(2*(rem-h))
                L = len(e_s)
                comb = j.prod(alpha, e_s)[:L]
                comb[h - 1:] ^= j.mul(rho, et_s[:L - (h - 1)])
                assert not comb[:2 * h].any()
                e_new = comb[2 * h:]
                et_new = j.mul(j.I[rho], u_ser[:len(e_new)]) if len(e_new) else j.blank(0, len(sub))
                # Update M = [[alpha, rho z^(h+1)], [z^(h-1)/rho, 0]] * M
                new_len00 = adv + h + 1
                new_len01 = adv + h + 2
                new_len10 = adv + h
                new_len11 = adv + h + 1
                n00 = pad_to(j.prod(alpha, m00[:, grp]), new_len00)
                if len(m10):
                    n00 ^= mul_z_shift(j.mul(rho, m10[:, grp]), h + 1, new_len00)
                n01 = pad_to(j.prod(alpha, m01[:, grp]), new_len01) if len(m01) else j.blank(new_len01, len(sub))
                if len(m11):
                    n01 ^= mul_z_shift(j.mul(rho, m11[:, grp]), h + 1, new_len01)
                n10 = mul_z_shift(j.mul(j.I[rho], m00[:, grp]), h - 1, new_len10)
                n11 = mul_z_shift(j.mul(j.I[rho], m01[:, grp]), h - 1, new_len11) if len(m01) else j.blank(new_len11, len(sub))
                queue.setdefault(adv + h, []).append((sub, e_new, et_new, n00, n01, n10, n11))
    for ids, e, et, m00, m01, m10, m11 in queue.pop(t, []):
        results.append((ids, t, m00, m01, m10, m11, e))
    return results

def assemble_transfer_exact(H, H_tilde, t):
    """Merge all jump-path branches of local_schur_transfer reaching exact advance t."""
    ncols = H.shape[1]
    v = j.blank(t + 1, ncols)
    u = j.blank(t, ncols)
    vt = j.blank(t, ncols)
    ut = j.blank(max(0, t - 1), ncols)
    seen = np.zeros(ncols, bool)
    for sub, adv, m00, m01, m10, m11, _ in local_schur_transfer(H, H_tilde, t):
        assert adv == t
        assert not m01[:2].any() and not m11[:2].any()
        assert not seen[sub].any()
        seen[sub] = True
        v[:, sub] = m00
        u[:, sub] = m01[2:]
        vt[:, sub] = m10
        if t > 1:
            ut[:, sub] = m11[2:]
    assert seen.all()
    return v, u, vt, ut

def sl2_5factor_high_rows(d, q, v, u, vt, ut):
    """Apply reversed-variable unimodular SL_2(F[[w]]/(w^m)) 5-factor zero-ancilla
    in-place transform to (D[1:m+1], Q[0:m]) -> (A[t+1:m+t+1], B[t:m+t]).
    Works unconditionally for all jump sequences, including c(0) == 0 via Col1 += Col2."""
    m = len(q)
    t = len(v) - 1
    ncols = q.shape[1]
    assert len(d) == m + 1 and len(u) == t and len(vt) == t and len(ut) == max(0, t - 1)
    if m == 0:
        return j.blank(0, ncols), j.blank(0, ncols), 0
    # Reversed vectors in w = 1/z
    Dbar = d[1:][::-1].copy()
    Qbar = q[::-1].copy()
    # Reversed matrix entries: a=rev(v) (len t+1), b=rev(u) (len t), c=rev(vt) (len t), d_m=rev(ut) (len t-1)
    a = v[::-1].copy()
    b = u[::-1].copy()
    c = vt[::-1].copy()
    d_m = ut[::-1].copy() if len(ut) else j.blank(0, ncols)
    # Verify exact unimodularity det(M_bar(w)) == 1 identically!
    det = j.prod(b, c)
    if len(d_m):
        det[:len(a) + len(d_m) - 1] ^= j.prod(a, d_m)
    assert (det[0] == 1).all() and not det[1:].any(), "Matrix not unimodular!"
    # Coherent Col1 += Col2 when c(0) == 0: (a, c) -> (a+b, c+d), Qbar -> Qbar ^ Dbar
    z_flag = (c[0] == 0)
    z_cnt = int(np.count_nonzero(z_flag))
    if z_cnt:
        a[:t, z_flag] ^= b[:, z_flag]
        if len(d_m):
            c[:t - 1, z_flag] ^= d_m[:, z_flag]
        Qbar[:, z_flag] ^= Dbar[:, z_flag]
    assert c[0].all(), "c(0) still zero after Col1 += Col2!"
    # 5-factor in-place decomposition on (Dbar, Qbar) mod w^m:
    # 1) Qbar <- Qbar / c(w) mod w^m (normalize c by c[0] for unit-diagonal j.series)
    inv_c0 = j.I[c[0]]
    Qbar = j.series(j.mul(Qbar, inv_c0), j.mul(c, inv_c0), m)
    # 2) Dbar <- Dbar ^ (d_m(w) + 1) * Qbar mod w^m
    d_p1 = pad_to(d_m, max(1, len(d_m))).copy()
    d_p1[0] ^= 1
    Dbar ^= j.prod(d_p1, Qbar)[:m]
    # 3) Qbar <- Qbar ^ Dbar  (0 T!)
    Qbar ^= Dbar
    # 4) Dbar <- Dbar ^ (a(w) + 1) * Qbar mod w^m
    a_p1 = a.copy()
    a_p1[0] ^= 1
    Dbar ^= j.prod(a_p1, Qbar)[:m]
    # 5) Qbar <- c(w) * Qbar mod w^m
    Qbar = j.prod(c, Qbar)[:m]
    A_hi = Dbar[::-1]
    B_hi = Qbar[::-1]
    return A_hi, B_hi, z_cnt

def block_advance_sl2(z, levels, limit, stats):
    """Advance all rows in batch up to threshold `limit` using Local-Schur + SL_2 5-factor."""
    for m, grp in j.groups(levels.copy()):
        ids = np.arange(len(levels))[grp]
        if m >= limit:
            continue
        d, q, e = j.unpack(z[:, grp], m)
        t_max = limit - m
        H = e[:2 * t_max]
        T = e[2 * t_max:]
        # Split by leading zero order s = ord(H[:t_max])
        for s, sub_s in j.groups(j.first(H[:t_max])):
            if s >= t_max:
                continue
            d_s = d[:, sub_s]; q_s = q[:, sub_s]; H_s = H[:, sub_s]; T_s = T[:, sub_s]
            ids_s = ids[sub_s]
            # Check bijection condition 2t - s - 2 <= m; if violated (tiny cut m < 2t-s-2), peel single jump h=s+1
            if 2 * t_max - s - 2 > m:
                h = s + 1
                stats['small_cut_split'] += len(ids_s)
                A, B, V = j.push(d_s, q_s, np.vstack((H_s, T_s)), h)
                z[:, ids_s] = j.join(A, B, V)
                levels[ids_s] = m + h
                continue
            # 1) Local-Schur in-place bijection Q[:k] <-> H_tilde[s+2:2t_max]
            H_tilde = local_schur_encode(d_s, q_s, H_s, s, t_max)
            q_rec = local_schur_decode_q(d_s, H_tilde, H_s, s, t_max)
            j.eq(q_rec, q_s[:2 * t_max - s - 2])
            stats['local_schur_blocks'] += len(ids_s)
            # 2) Local (H, H_tilde) transfer matrix extraction (ZERO D,Q reads!)
            for sub_loc, adv, m00, m01, m10, m11, rem_h in local_schur_transfer(H_s, H_tilde, t_max):
                if adv == 0:
                    continue
                IX = ids_s[sub_loc]
                dl = d_s[:, sub_loc]; ql = q_s[:, sub_loc]
                Hl = H_s[:, sub_loc]; Tl = T_s[:, sub_loc]
                el = np.vstack((Hl, Tl))
                # Extract (v, u, vt, ut) from m00, m01, m10, m11
                v = m00
                assert not m01[:2].any()
                u = m01[2:]
                vt = m10
                assert not m11[:2].any()
                ut = m11[2:]
                # 3) High rows via 5-factor unimodular SL_2 in-place transform
                A_hi, B_hi, zc = sl2_5factor_high_rows(dl, ql, v, u, vt, ut)
                stats['c0_zero_fallbacks'] += zc
                stats['sl2_merges'] += len(IX)
                # 4) Low rows A[:adv+1], B[:adv] from truncated D[:adv+1], Q[:adv-1]
                A_lo = j.prod(dl[:adv + 1], v)[:adv + 1]
                if m and adv >= 2:
                    A_lo[2:] ^= j.prod(ql[:adv - 1], u)[:adv - 1]
                B_lo = j.prod(dl[:adv], vt)[:adv]
                if m and adv >= 3 and len(ut):
                    B_lo[2:] ^= j.prod(ql[:adv - 2], ut)[:adv - 2]
                A = np.vstack((A_lo, A_hi))
                B = np.vstack((B_lo, B_hi))
                assert len(A) == m + adv + 1 and len(B) == m + adv and (A[0] == 1).all()
                # 5) Tail update V = (A * E + u) / (z^(2*adv) * D) mod z^(70-2*(m+adv))
                L_new = 70 - 2 * (m + adv)
                if L_new:
                    ae = j.prod(A, el)[2 * adv:2 * adv + L_new]
                    V = j.series(ae, dl, L_new)
                    if len(rem_h):
                        j.eq(V[:len(rem_h)], rem_h)
                else:
                    V = j.blank(0, len(IX))
                z[:, IX] = j.join(A, B, V)
                levels[IX] = m + adv

def block_retreat_zero_tape(z, levels, threshold):
    """Exact zero-tape inverse from terminal (D, Q, 0) back to cut and original moments."""
    for m in range(35, threshold, -1):
        sub_ix = np.flatnonzero(levels == m)
        if not len(sub_ix):
            continue
        A, B, V = j.unpack(z[:, sub_ix], m)
        for k, grp in j.groups(j.first(B)):
            h = k + 1
            ix = sub_ix[grp]
            z[:, ix] = j.join(*j.pop_step(A[:, grp], B[:, grp], V[:, grp], h))
            levels[ix] = m - h

def verify_sl2_architecture(src, plan, label):
    h_frame = hashlib.sha256()
    h_final = hashlib.sha256()
    stats = collections.Counter()
    for pos, s in j.pieces(src, 2048):
        N = s.shape[1]
        z = j.blank(70, N)
        lv = np.full(N, -1, np.int32)
        for ids, n, d, p1, q, e in j.packets(s):
            z[:, ids] = j.join(d, q, e)
            lv[ids] = len(q)
        orig_frame = z.copy()
        orig_lv = lv.copy()
        for lim in plan:
            while True:
                prev_lv = lv.copy()
                block_advance_sl2(z, lv, lim, stats)
                if np.array_equal(lv, prev_lv):
                    break
        j.eq(j.degree_code(z), lv)
        h_frame.update(j.canonical_bytes(orig_frame))
        h_final.update(j.canonical_bytes(z))
        # Zero-tape inverse to cut (<= 18) AND all the way to initial 70 moments s!
        back = z.copy()
        blv = j.degree_code(back)
        block_retreat_zero_tape(back, blv, 18)
        j.eq(back, orig_frame)
        j.eq(blv, orig_lv)
        block_retreat_zero_tape(back, blv, 0)
        j.eq(back, s)
        assert not blv.any()
    return dict(
        label=label,
        plan=list(plan),
        rows=len(src),
        frame_sha=h_frame.hexdigest(),
        final_DQ_sha=h_final.hexdigest(),
        stats=dict(stats),
        forward_errors=0,
        reverse_cut_errors=0,
        restored_moment_errors=0,
    )

# ---------------------------------------------------------------------------
# PILLAR 3: First-Principles Cost Model (All 65,536 Partitions) + Affine Ranks
# ---------------------------------------------------------------------------
@cache
def schedule_banded(n, bw):
    """Exact in-place zero-ancilla product count for unit lower-triangular Toeplitz
    of size n and strict subdiagonal bandwidth bw (coeff has length bw)."""
    if n <= 1 or bw <= 0:
        return 0, 0
    best = (10**9, 0)
    for k in range(1, n):
        c_lo, _ = schedule_banded(k, bw)
        c_hi, _ = schedule_banded(n - k, bw)
        a = min(k, bw)
        b = min(n - k, bw)
        # couple(coeff[:bw], src[-a:], dst[:b]) uses a + b - 1 Vandermonde points
        cross = a + b - 1
        cand = c_lo + c_hi + cross
        if cand < best[0]:
            best = (cand, k)
    return best

def cost_models_exhaustive():
    """Compare all 65,536 fixed partitions of 18 -> 35 across four exact models."""
    cap300 = j.budget3(889, 300)
    cap290 = j.budget3(889, 290)
    # Bilinear rank helpers
    def tri(n, d):
        return j.tri(n, d)
    def poly_mul_rank(d1, d2):
        # Product of deg d1 and deg d2 polynomials
        if d1 < 0 or d2 < 0:
            return 0
        return d1 + d2 + 1
    def unit_poly_mul_rank(d1, d2):
        # Both constant terms = 1: (1 + p)(1 + q) -> d1 + d2 terms, rank d1 + d2 - 1 (or d1 + d2)
        return max(0, d1 + d2)

    # Model 0: Round 02 frontier baseline (step-by-step full rows + separate triangular tails)
    # Cross-check exact match with 1217 products/dir = 102,228 T
    r2_rows = sum(2 * m - 1 for m in range(18, 35)) + (17 + 34)
    assert r2_rows == 918

    # Model 1: Local-Schur + Block-Transfer (Bilinear Rank Screen — apples-to-apples with frontier.py!)
    # For a block m -> m + t (t = b - m, remaining tail L = 70 - 2b):
    # If t == 1: single unit step: row update 2m - 1 (+1 inv/scale), outer tail tri(L, m) + tri(L, m+1).
    # If t >= 2:
    #   (a) Local H_tilde[2:2t] = (Q H + ...)/D mod z^(2t-2):
    #       tri(2t-2, 2t-3) + (2t-2) [D1*D] + tri(2t-2, 2t-2) [div D]
    #       (Wait: Q*H has non-unit H0 -> +(2t-2) scales -> wait: in rank screen, tri(n,d) ignores diagonal scales
    #        OR charges full product rank! Let's include BOTH strict rank and diagonal-inclusive!)
    #   (b) Local (H, H_tilde) Schur sweep (t steps, lengths 2t, 2t-2, ..., 2):
    #       At step s (len l = 2(t-s)): b_s = e1/e0 + et1 (1 mult), et' = e/rho (l-1 mults),
    #       e' = (1+bs z)e + rho et (l-2 mults for bs*e + l-2 mults for rho*et, OR scaled: l-1 + l-2 = 2l-3 mults!)
    #       Sum_{s=0}^{t-1} (2*2*(t-s) - 3) = 2t^2 + 2t - 3t = 2t^2 - t (actually last step s=t-1 only needs b,rho: 1 mult!).
    #   (c) Build M_t = (v, u, vt, ut) from {(b_s, rho_s)}_{s=0}^{t-1}:
    #       s=0: 0; s>=1: v_next (2s-1), u_next (max(0, 2s-2) -> wait: deg u = s-1, deg ut = s-2 -> s + (s-1) - 1 = 2s-2).
    #       Exact sum_{s=1}^{t-1} ((2s-1) + (2s-2))? Check exact:
    #       At step s (advancing s -> s+1): v (deg s), vt (deg s-1), u (deg s-1), ut (deg s-2):
    #       v' = (1+bz)v + rho z^2 vt -> b*v (s mults) + rho*vt (s mults, or s-1 scaled) = 2s - 1
    #       u' = (1+bz)u + rho z^2 ut -> b*u (s mults) + rho*ut (max(0, s-1) mults) = max(0, 2s-1) - (1 if s==1 else 0)
    #       Wait: at s=1, u=rho0 (deg 0), ut=0 -> b*u = 1 mult! So for s>=1: (2s-1) + (2s-1) = 4s-2? Wait:
    #       check s=1: b*v1 (1) + rho*1 (0, known) = 1; b*u0 (1) + 0 = 1 -> total 2.
    #       check s=2: b*(v1,v2) (2) + rho*(vt0,vt1) (1 if scaled) = 3; b*(u0,u1) (2) + rho*(ut0) (1) = 3 -> total 6.
    #       More precisely, in unscaled form: (s + s) + (s + max(0, s-1)) = 4s - 1 (s>=1), or scaled vt: (2s-1) + (2s-1) = 4s-2 (s=1->2, s=2->6, s=3->10...).
    #   (d) Bulk row merge (D, Q) -> (A, B) = M_t (D, Q):
    #       A = D*v (deg m, t -> m+t) + Q*u (deg m-1, t-1 -> m+t-1) = 2(m+t)-1
    #       B = D*vt (deg m, t-1 -> m+t) + Q*ut (deg m-1, t-2 -> m+t-2) = 2(m+t)-2
    #       Total row merge rank = 4(m+t) - 3!
    #   (e) Outer tail update (if b < 35, L = 70 - 2b):
    #       Standard E-tail: tri(L, m) + tri(L, b)
    #       Frobenius W-tail: 2 * tri(L//2, m) + 2 * tri(L//2, b) (plus entry tri(34, 18) = 50 once)

    def local_schur_rank(t):
        if t == 1:
            return 1  # b = D1 + E1/rho (1 mult + 1 inv)
        # H_tilde[2:2t] (len k = 2t-2): Q*H (tri(k,k-1) + k diag) + D1*D (k) + div D (tri(k,k-1))
        # In pure bilinear rank matching frontier.py (counting diagonal scales explicitly as +k):
        k = 2 * t - 2
        make_ht = tri(k, k - 1) + k + k + tri(k, k - 1)
        # Local (H, H_tilde) sweep (scaled form: 1 + sum_{s=0}^{t-2} (2*(2*(t-s)) - 3))
        schur_steps = 1 + sum(4 * (t - s) - 3 for s in range(t - 1))
        # Build M_t from (b_s, rho_s)
        build_M = sum(4 * s - 2 for s in range(1, t))
        return make_ht + schur_steps + build_M

    def row_merge_rank(m, t):
        if t == 1:
            return 2 * m - 1
        return 4 * (m + t) - 3

    def block_cost_rank(m, b, frob_w=False):
        t = b - m
        L = 70 - 2 * b
        tail = 0
        if L > 0:
            if frob_w:
                tail = 2 * tri(L // 2, m) + 2 * tri(L // 2, b)
            else:
                tail = tri(L, m) + tri(L, b)
        return local_schur_rank(t) + row_merge_rank(m, t) + tail

    # Model 2: Realistic In-Place Zero-Ancilla (49-qubit) Schedule for Local-Schur + 5-Factor SL_2
    # Charges:
    # - Local H_tilde encode AND uncompute (2x): 2 * (schedule(k) + k [scales] + k [D1*D] + schedule(k))
    # - Local (H, H_tilde) sweep forward + uncompute (2x) [to restore Q[:k] before SL_2!]: 2 * schur_steps
    # - Build M_t: build_M
    # - 5-Factor SL_2 high rows on length m, bandwidth bw = t-1:
    #     2 * (schedule_banded(m, t-1)[0] + m) [c^-1 and c] + (m + t - 2) [d+1] + (m + t - 1) [a+1]
    #     (Wait: note in 5-factor with c_0 pulled out, scales drop from 2m to 1m: 2*schedule_banded(m,t-1) + m + (m+t-2) + (m+t-1))
    # - Low rows A[1..t], B[0..t-1]: ~ 2 * t^2
    # - Outer tail update in-place: 2 * schedule(L) (or 4 * schedule(L//2) for W-tail)
    #   PLUS explicit note that carry floor(A H / z^(2t)) / D still incurs overlap decoding cost unless decoupled!
    def block_cost_inplace_lower(m, b, frob_w=False):
        t = b - m
        L = 70 - 2 * b
        if t == 1:
            row = 2 * m - 1 + 2  # plus scale
            tail = (4 * schedule(L // 2)[0] if frob_w else 2 * schedule(L)[0]) if L > 0 else 0
            return row + tail
        k = 2 * t - 2
        ht_one = 2 * schedule(k)[0] + 2 * k
        schur_steps = 1 + sum(4 * (t - s) - 3 for s in range(t - 1))
        build_M = sum(4 * s - 2 for s in range(1, t))
        # Must restore Q[:k] from (C_t, Gamma_t) -> (H, H_tilde) before SL_2 acts on full (D, Q):
        # pays both ht_one and schur_steps twice!
        local_total = 2 * ht_one + 2 * schur_steps + build_M
        # 5-factor SL_2 with unit c_tilde (pulling c_0 into middle shear: m mults instead of 2m!)
        bw = t - 1
        tri_bw = schedule_banded(m, bw)[0]
        sl2_hi = 2 * tri_bw + m + (m + max(1, t - 1) - 1) + (m + t - 1)
        low_rows = 2 * t * t
        tail = 0
        if L > 0:
            tail = 4 * schedule(L // 2)[0] if frob_w else 2 * schedule(L)[0]
        return local_total + sl2_hi + low_rows + tail

    # Model 3: Frobenius-Coupled Riccati Pair (Psi_m, W_m)
    # Step-by-step only (since we proved t >= 2 blocking breaks self-containedness of Psi_m mod z^(2m)!):
    # At step m (m=18..34, r=35-m):
    #   alpha = rho / W mod z^2: 1 mult + 1 inv
    #   Theta = alpha + rho z^2 Psi_m: 2m mults
    #   Psi_{m+1} = 1 / (rho Theta) mod z^(2m+2): tri(2m+2, 2m+1) + (2m+2) [or tri(2m+2,2m+1) = 4m+1]
    #   W_{m+1} = (Theta(z^2) W_m + rho Theta)/z^2: 2 * tri(r, r-1) [even/odd!] + (2r-2) [rho*Theta]
    # Plus entry (Psi_18 = Q_18/D_18 mod z^36: tri(36, 18)=52, W_18 = D_18 E_18 mod z^34: tri(34, 18)=50)
    # Plus exit (size-35 Pade on Psi_35 mod z^70 -> conservative lower bound: left_T+right_T ~ 1411 products, or even 0!)
    riccati_entry = tri(36, 18) + tri(34, 18)
    riccati_steps_rank = sum(
        1 + 2 * m + tri(2 * m + 2, 2 * m + 1) + 2 * tri(35 - m, 34 - m) + (70 - 2 * m - 2)
        for m in range(18, 35)
    )
    riccati_steps_psi_only = sum(tri(2 * m + 2, 2 * m + 1) for m in range(18, 35))
    riccati_steps_w_only = sum(2 * tri(35 - m, 34 - m) for m in range(18, 35))

    # Exhaust all 65,536 partitions for Models 0, 1, 1W, 2, 2W
    r2_trans = {}
    for s in range(18, 35):
        for b in range(s + 1, 36):
            small = sum(tri(2 * (b - l), l - 1) + tri(2 * (b - l), l) for l in range(s + 1, b))
            lng = (tri(70 - 2 * b, s) + tri(70 - 2 * b, b)) if b < 35 else 0
            r2_trans[s, b] = small + lng

    best = {k: (10**9, ()) for k in ('r2_baseline', 'rank_E', 'rank_W', 'inplace_E_no_carry_tax', 'inplace_W_no_carry_tax')}
    # Precompute block costs
    bc_rE = {(m, b): block_cost_rank(m, b, False) for m in range(18, 35) for b in range(m + 1, 36)}
    bc_rW = {(m, b): block_cost_rank(m, b, True) for m in range(18, 35) for b in range(m + 1, 36)}
    bc_iE = {(m, b): block_cost_inplace_lower(m, b, False) for m in range(18, 35) for b in range(m + 1, 36)}
    bc_iW = {(m, b): block_cost_inplace_lower(m, b, True) for m in range(18, 35) for b in range(m + 1, 36)}

    # Also track specific notable partitions
    notable = {}
    watch_plans = {
        'r2_opt_6blk': (23, 27, 30, 32, 34, 35),
        '3blk_24_30_35': (24, 30, 35),
        '2blk_27_35': (27, 35),
        '1blk_35': (35,),
    }
    for mask_bits in range(1 << 16):
        cuts = tuple(i for i in range(19, 35) if (mask_bits >> (i - 19)) & 1) + (35,)
        s = 18
        c0 = r2_rows; c1 = 0; c1w = tri(34, 18); c2 = 0; c2w = schedule(34)[0]
        for b in cuts:
            c0 += r2_trans[s, b]
            c1 += bc_rE[s, b]
            c1w += bc_rW[s, b]
            c2 += bc_iE[s, b]
            c2w += bc_iW[s, b]
            s = b
        for key, val in [('r2_baseline', c0), ('rank_E', c1), ('rank_W', c1w),
                         ('inplace_E_no_carry_tax', c2), ('inplace_W_no_carry_tax', c2w)]:
            if val < best[key][0]:
                best[key] = (val, cuts)
        for tag, pl in watch_plans.items():
            if cuts == pl:
                notable[tag] = dict(r2_baseline=c0, rank_E=c1, rank_W=c1w,
                                    inplace_E_no_carry_tax=c2, inplace_W_no_carry_tax=c2w)

    assert best['r2_baseline'][0] == 1217

    def summarize(prods, cuts):
        T = 84 * prods
        return dict(
            products_per_dir=prods,
            both_dir_T=T,
            cuts=list(cuts),
            whole_B_q889=round(j.whole3(T, 889), 6),
            margin_300_T=round(cap300 - T, 3),
            margin_290_T=round(cap290 - T, 3),
        )

    # Check best width q in 889..1150 for rank_E and inplace_E
    width_check = {}
    for key in ('rank_E', 'inplace_E_no_carry_tax'):
        T = 84 * best[key][0]
        best_q = min(range(889, 1151), key=lambda q: j.whole3(T, q))
        width_check[key] = dict(best_Q=best_q, whole_B=round(j.whole3(T, best_q), 6))

    return dict(
        partitions_exhausted=1 << 16,
        cap_300_T=round(cap300, 6),
        cap_290_T=round(cap290, 6),
        cap_300_prods=round(cap300 / 84, 3),
        cap_290_prods=round(cap290 / 84, 3),
        best={k: summarize(v[0], v[1]) for k, v in best.items()},
        notable_plans=notable,
        riccati_step_by_step=dict(
            entry_prods=riccati_entry,
            steps_total_prods=riccati_steps_rank,
            steps_psi_inversion_only_prods=riccati_steps_psi_only,
            steps_w_even_odd_only_prods=riccati_steps_w_only,
            total_without_exit_pade_prods=riccati_entry + riccati_steps_rank,
            total_without_exit_pade_T=84 * (riccati_entry + riccati_steps_rank),
            whole_B_without_exit_pade=round(j.whole3(84 * (riccati_entry + riccati_steps_rank), 889), 6),
        ),
        width_check_889_1150=width_check,
        sl2_5factor_anchor_m18_t5=dict(
            banded_tri_18_bw4=schedule_banded(18, 4)[0],
            unbanded_tri_18=schedule(18)[0],
            sl2_5factor_high_prods=2 * schedule_banded(18, 4)[0] + 18 + 21 + 22,
            round02_step_by_step_m18_t5_prods=sum(2 * m - 1 for m in range(18, 23)),
        ),
    )

def measure_affine_ranks(src):
    """Exact F_2 affine rank witnesses on 2,048 valid states at m=18, t=5."""
    s = src[96000:100096].T.astype(np.int32)
    out = {}
    for ids, n, d, p1, q, e in j.packets(s):
        if len(q) != 18 or len(ids) < 2500:
            continue
        state, lev = group_head(d, q, e[:10])
        live = np.flatnonzero((lev == 23) & (e[0] != 0))[:2048]
        assert len(live) == 2048
        dl = d[:, live]; ql = q[:, live]; el = e[:, live]
        Hl = el[:10]; Tl = el[10:]
        # 1) Riccati state (Psi_18, W_18): 70 words = 840 bits
        psi, w = to_riccati(dl, ql, el)
        ric_mat = np.vstack((psi, w)).T.astype('<u2')
        r_ric = affine(ric_mat)
        assert r_ric == 840
        # 2) Local-Schur state (D[1:], H_tilde[2:10], Q[8:], H, T): 70 words = 840 bits
        Ht = local_schur_encode(dl, ql, Hl, 0, 5)
        ls_mat = np.vstack((dl[1:], Ht[2:], ql[8:], Hl, Tl)).T.astype('<u2')
        r_ls = affine(ls_mat)
        assert r_ls == 840
        # 3) Simultaneous tail-carry obstruction: (D[1:], Q, H, T, v[1:], u) = 80 words = 960 bits!
        v, u, vt, ut = assemble_transfer_exact(Hl, Ht, 5)
        # Simultaneous (D[1:], Q, T, v[1:], u) = 70 words -> check rank!
        dq_uv_t = np.vstack((dl[1:], ql, v[1:], u, Tl)).T.astype('<u2')
        r_dquvt = affine(dq_uv_t)
        assert r_dquvt == 840
        # Simultaneous (D[1:], Q, H, T, v[1:], u) = 80 words -> proves H and M_5 CANNOT coexist with (D,Q,T)!
        dq_h_uv_t = np.vstack((dl[1:], ql, Hl, v[1:], u, Tl)).T.astype('<u2')
        r_dqhuvt = affine(dq_h_uv_t)
        # Simultaneous (D[1:], Q, v[1:], u, vt, ut, T) = 79 words -> proves full 4-entry M_5 cannot coexist with (D,Q,T)!
        dq_M_t = np.vstack((dl[1:], ql, v[1:], u, vt, ut, Tl)).T.astype('<u2')
        r_dqMt = affine(dq_M_t)
        # Simultaneous (D[1:], A[1:], H, T) = 75 words -> proves A, D, H, T cannot coexist!
        A, B, _ = j.unpack(state[:, live], 23)
        da_ht = np.vstack((dl[1:], A[1:], Hl, Tl)).T.astype('<u2')
        r_daht = affine(da_ht)
        out = dict(
            rows=2048,
            riccati_70w=dict(words=70, bits=840, rank=r_ric, sha=j.sha(ric_mat)),
            local_schur_70w=dict(words=70, bits=840, rank=r_ls, sha=j.sha(ls_mat)),
            dq_uv_t_70w=dict(words=70, bits=840, rank=r_dquvt, sha=j.sha(dq_uv_t)),
            dq_h_uv_t_80w=dict(words=80, bits=960, rank=r_dqhuvt, sha=j.sha(dq_h_uv_t)),
            dq_M5_t_79w=dict(words=79, bits=948, rank=r_dqMt, sha=j.sha(dq_M_t)),
            da_ht_75w=dict(words=75, bits=900, rank=r_daht, sha=j.sha(da_ht)),
        )
        break
    assert out
    return out

# ---------------------------------------------------------------------------
# PILLAR 4: Exact Gate-Level Reversible Circuits (Verified on 102,400+14+664)
# ---------------------------------------------------------------------------
def triangular_nonunit_banded(sim, c, coeff, r, ri, dst, back):
    """In-place banded lower-triangular Toeplitz multiply/divide with non-unit diagonal r.
    coeff has length bw = len(coeff); slices src[-bw:], dst[:bw] in couple!"""
    n = len(dst)
    bw = len(coeff)
    if n == 1:
        scale(sim, r, ri, dst[0], not back)
        return
    _, i = schedule_banded(n, bw)
    low, high = dst[:i], dst[i:]
    triangular_nonunit_banded(sim, c, coeff, r, ri, high if back else low, back)
    if bw > 0:
        couple(sim, c, coeff, low[-bw:], high[:bw])
    triangular_nonunit_banded(sim, c, coeff, r, ri, low if back else high, back)

def gate_local_schur_program(sim, regs, c, back):
    """Gate Prototype A: In-place Local-Schur encoder Q[0:8] <-> H_tilde[2:10]
    for anchor m=18, t=5, s=0. Ports: D[1:10] (9w), Q[0:8] (8w), H[0:8] (8w) = 25 words."""
    D = regs[:9]    # D_1 .. D_9
    Q = regs[9:17]  # Q_0 .. Q_7 -> overwritten with H_tilde[2..9]
    H = regs[17:25] # H_0 .. H_7
    costs = collections.Counter()
    def ch(lbl, fn, *args):
        t0 = sim.t_count()
        fn(*args)
        costs[lbl] += sim.t_count() - t0
    at = sim.t_count()
    r, ri, release = conditional_reciprocals(sim, c, H[0])
    def add_D_terms():
        # XOR D_j + D_1 * D_{j-1} into Q[j-2] for j = 2..9 (i.e. D[1..8] + D[0]*D[0..7])
        d1m, done = mask(sim, c, D[0])
        sqcol = g.norm_cols(12, 1)[0]
        for k in range(8):
            for a_w, b_w in zip(D[k + 1], Q[k]):
                sim.ccx(c, a_w, b_w)
            if k == 0:
                sim.xor_linear_cols(d1m, Q[0], sqcol)
            else:
                xorprod(sim, d1m, D[k], Q[k])
        done()
    if not back:
        ch('mul_H', triangular_nonunit, sim, c, H[1:], r, ri, Q, True)
        ch('D_offset', add_D_terms)
        ch('div_D', triangle, sim, c, D[:7], Q, True)
    else:
        ch('div_D', triangle, sim, c, D[:7], Q, False)
        ch('D_offset', add_D_terms)
        ch('mul_H', triangular_nonunit, sim, c, H[1:], r, ri, Q, False)
    release()
    sim.check_clean()
    costs['scales'] = sim.t_count() - at - sum(costs.values())
    return dict(costs)

def gate_sl2_5factor_program(sim, regs, c, back):
    """Gate Prototype B: In-place 5-factor unimodular SL_2(F[[w]]/(w^18)) high-row transfer
    (D_bar[0:18], Q_bar[0:18]) <-> (A_bar[0:18], B_bar[0:18]) for anchor m=18, t=5, s=0.
    Ports: D_bar (18w), Q_bar (18w), a[0:5] (5w, a[5]=1 implicit), b[0:5] (5w), c_m[0:5] (5w), d_m[0:4] (4w) = 55 words.
    Handles c_m[0] == 0 coherently via 1-bit flag z and Col1 += Col2."""
    Dbar = regs[:18]
    Qbar = regs[18:36]
    a_m = regs[36:41]  # v_5, v_4, v_3, v_2, v_1 (w^5 coeff = 1 implicit!)
    b_m = regs[41:46]  # u_4 .. u_0
    c_m = regs[46:51]  # vt_4 .. vt_0
    d_m = regs[51:55]  # ut_3 .. ut_0
    costs = collections.Counter()
    def ch(lbl, fn, *args):
        t0 = sim.t_count()
        fn(*args)
        costs[lbl] += sim.t_count() - t0
    at = sim.t_count()
    # Coherent c_m[0] == 0 fallback flag z = c & (c_m[0] == 0)
    z = sim.alloc(1)
    ch('c0_flag', zero, sim, c_m[0], z, c)
    def col1_plus_col2_M():
        for src_w, dst_w in zip(b_m, a_m):
            for x, y in zip(src_w, dst_w):
                sim.ccx(z, x, y)
        for src_w, dst_w in zip(d_m, c_m[:4]):
            for x, y in zip(src_w, dst_w):
                sim.ccx(z, x, y)
    def col1_plus_col2_vec():
        for src_w, dst_w in zip(Dbar, Qbar):
            for x, y in zip(src_w, dst_w):
                sim.ccx(z, x, y)
    def shear_d():
        sim.x(d_m[0][0])
        accumulate(sim, c, d_m, Qbar, Dbar)
        sim.x(d_m[0][0])
    def shear_mid():
        for src_w, dst_w in zip(Dbar, Qbar):
            for x, y in zip(src_w, dst_w):
                sim.ccx(c, x, y)
    def shear_a():
        sim.x(a_m[0][0])
        accumulate(sim, c, a_m, Qbar, Dbar)
        sim.x(a_m[0][0])
        # Implicit w^5 term = 1 in a(w): Dbar[j] ^= Qbar[j-5] for j=5..17 controlled on c
        for k in range(13):
            for x, y in zip(Qbar[k], Dbar[k + 5]):
                sim.ccx(c, x, y)

    ch('c0_fallback', col1_plus_col2_M)
    if not back:
        ch('c0_fallback', col1_plus_col2_vec)
    r, ri, release = conditional_reciprocals(sim, c, c_m[0])
    if not back:
        ch('div_c_banded', triangular_nonunit_banded, sim, c, c_m[1:], r, ri, Qbar, False)
        ch('shear_d', shear_d)
        ch('shear_mid', shear_mid)
        ch('shear_a', shear_a)
        ch('mul_c_banded', triangular_nonunit_banded, sim, c, c_m[1:], r, ri, Qbar, True)
    else:
        ch('mul_c_banded', triangular_nonunit_banded, sim, c, c_m[1:], r, ri, Qbar, False)
        ch('shear_a', shear_a)
        ch('shear_mid', shear_mid)
        ch('shear_d', shear_d)
        ch('div_c_banded', triangular_nonunit_banded, sim, c, c_m[1:], r, ri, Qbar, True)
    release()
    if back:
        ch('c0_fallback', col1_plus_col2_vec)
    ch('c0_fallback', col1_plus_col2_M)
    ch('c0_flag', zero, sim, c_m[0], z, c)
    sim.release(z)
    sim.check_clean()
    costs['scales'] = sim.t_count() - at - sum(costs.values())
    return dict(costs)

def run_gate_cohort(name, src, mode, chunk_size=32768):
    """Replay gate circuit in both senses over entire cohort in memory-bounded chunks."""
    n_ports = 25 if mode == 'local_schur' else 55
    h_in = hashlib.sha256()
    h_out = hashlib.sha256()
    h_flag = hashlib.sha256()
    total_rows = 0
    total_active = 0
    total_c0_zero = 0
    total_hmr_all = 0
    ref_ledger = None
    ref_ops_f = None
    ref_ops_b = None
    peak_q = 0
    hmr_both = 0

    for start in range(0, len(src), chunk_size):
        sub_src = src[start:start + chunk_size]
        N = len(sub_src)
        z_in = np.empty((n_ports, N), np.uint16)
        z_exp = np.empty_like(z_in)
        flag = np.zeros(N, np.uint16)
        for pos, s in j.pieces(sub_src, 4096):
            for ids, _, d, _, q, e in j.packets(s):
                m = len(q)
                J = pos + ids
                # Fill occupied dummy words from actual packet for disabled rows
                raw = np.vstack((d[1:], q, e))
                z_in[:, J] = raw[:n_ports]
                z_exp[:, J] = z_in[:, J]
                if m != 18:
                    continue
                state, levels = group_head(d, q, e[:10])
                live = (levels == 23) & (e[0] != 0)
                if not live.any():
                    continue
                ix = J[live]
                dl = d[:, live]; ql = q[:, live]; el = e[:, live]
                Hl = el[:10]
                Ht = local_schur_encode(dl, ql, Hl, 0, 5)
                flag[ix] = 1
                if mode == 'local_schur':
                    inp = np.vstack((dl[1:10], ql[:8], Hl[:8]))
                    exp = np.vstack((dl[1:10], Ht[2:10], Hl[:8]))
                    z_in[:, ix] = inp
                    z_exp[:, ix] = exp
                else:
                    v, u, vt, ut = assemble_transfer_exact(Hl, Ht, 5)
                    A_ref, B_ref, _ = j.unpack(state[:, live], 23)
                    Dbar = dl[1:][::-1]; Qbar = ql[::-1]
                    Abar = A_ref[6:24][::-1]; Bbar = B_ref[5:23][::-1]
                    a_m = v[1:][::-1]   # v_5 .. v_1 (w^5 = 1 implicit)
                    b_m = u[::-1]
                    c_m = vt[::-1]
                    d_m = ut[::-1]
                    total_c0_zero += int(np.count_nonzero(c_m[0] == 0))
                    inp = np.vstack((Dbar, Qbar, a_m, b_m, c_m, d_m))
                    exp = np.vstack((Abar, Bbar, a_m, b_m, c_m, d_m))
                    z_in[:, ix] = inp
                    z_exp[:, ix] = exp
        c_wire = 12 * n_ports
        bit = int.from_bytes(np.packbits(flag, bitorder='little').tobytes(), 'little')
        sim = g.ExactGateSim(pack(z_in) + [bit], N, 48, 841)
        regs = [list(range(12 * i, 12 * (i + 1))) for i in range(n_ports)]
        prev = sim.v.copy()
        prog = gate_local_schur_program if mode == 'local_schur' else gate_sl2_5factor_program
        f_led = prog(sim, regs, c_wire, False)
        got = extract(sim.v[:c_wire], N)
        j.eq(got, z_exp)
        assert sim.v[c_wire] == bit
        ops_f = dict(sim.ops)
        mids = sim.next_mid
        phase = 0
        for i in range(0, c_wire + 1, 7):
            phase ^= sim.v[i]
            sim.z_ext(i, sim.one)
        after = sim.ops.copy()
        b_led = prog(sim, regs, c_wire, True)
        assert sim.v == prev and sim.phase == phase and f_led == b_led
        assert sim.peak <= 889 and sim.next_mid == 2 * mids and N * sim.next_mid == sim.hmr_checked_lanes
        assert sum(f_led.values()) * 2 == sim.t_count()
        ops_b = dict(sim.ops - after)
        if ref_ledger is None:
            ref_ledger = f_led; ref_ops_f = ops_f; ref_ops_b = ops_b
            peak_q = sim.peak; hmr_both = sim.next_mid
        else:
            assert f_led == ref_ledger and ops_f == ref_ops_f and ops_b == ref_ops_b and sim.peak == peak_q
        h_in.update(z_in.T.astype('<u2').tobytes())
        h_out.update(got.T.astype('<u2').tobytes())
        h_flag.update(np.ascontiguousarray(flag).tobytes())
        total_rows += N
        total_active += int(np.count_nonzero(flag))
        total_hmr_all += sim.hmr_checked_lanes

    return dict(
        rows=total_rows,
        active=total_active,
        disabled=total_rows - total_active,
        c0_zero_active=total_c0_zero,
        peak_Q=peak_q,
        forward_T=sum(ref_ledger.values()),
        return_T=sum(ref_ledger.values()),
        ledger=ref_ledger,
        ops_forward=ref_ops_f,
        ops_return=ref_ops_b,
        HMR_both=hmr_both,
        HMR_all=total_hmr_all,
        input_sha=h_in.hexdigest(),
        output_sha=h_out.hexdigest(),
        flag_sha=h_flag.hexdigest(),
        value_errors=0,
        phase_errors=0,
        dirty_scratch=0,
    )

def main():
    t0 = time.perf_counter()
    src = j.source()
    ext = j.extras()
    src_sha = j.sha(src)
    ext_sha = j.sha(ext)
    ref_sweep = j.receipt('sweep')['VERIFIED']
    ref_open = j.receipt('opening')['VERIFIED']

    # 1) Exhaustive 65,536-partition cost models
    costs = cost_models_exhaustive()
    print('VERIFIED cost models', json.dumps(costs['best']), flush=True)
    print('VERIFIED riccati cost', json.dumps(costs['riccati_step_by_step']), flush=True)

    # 2) Affine rank witnesses
    ranks = measure_affine_ranks(src)
    print('VERIFIED affine ranks', {k: v['rank'] for k, v in ranks.items() if isinstance(v, dict)}, flush=True)

    # 3) Pillar 1: Frobenius-coupled Riccati pair (Psi_m, W_m)
    ric_des = riccati_sweep_and_invert(ext)
    ric_loc = riccati_sweep_and_invert(src)
    assert ric_loc['frame_sha'] == ref_sweep['local']['frame_sha']
    assert ric_des['frame_sha'] == ref_sweep['designed']['frame_sha']
    assert ric_loc['counts'] == {'m_ge_17_verified': 102414}
    print('VERIFIED Riccati (Psi,W)', ric_loc['counts'], ric_des['counts'], round(time.perf_counter() - t0, 2), 's', flush=True)

    # 4) Pillar 2: Local-Schur + Unimodular SL_2 5-factor (test anchor 6-blk, 3-blk, 2-blk!)
    sl2_plans = {}
    for tag, pl in [('anchor_6blk', (23, 27, 30, 32, 34, 35)),
                    ('opt_3blk', (24, 30, 35)),
                    ('opt_2blk', (27, 35))]:
        d_res = verify_sl2_architecture(ext, pl, tag + '_designed')
        l_res = verify_sl2_architecture(src, pl, tag + '_local')
        assert l_res['frame_sha'] == ref_sweep['local']['frame_sha']
        assert l_res['final_DQ_sha'] == ref_sweep['local']['final_DQ_sha']
        assert d_res['frame_sha'] == ref_sweep['designed']['frame_sha']
        assert d_res['final_DQ_sha'] == ref_sweep['designed']['final_DQ_sha']
        sl2_plans[tag] = dict(local=l_res, designed=d_res)
        print('VERIFIED SL2', tag, l_res['stats'], d_res['stats'], round(time.perf_counter() - t0, 2), 's', flush=True)

    # 5) Pillar 4: Gate-level prototypes on ALL 102,400 + 14 + 664 cases
    gate_results = {}
    for mode in ('local_schur', 'sl2_5factor'):
        cohorts = {}
        for cname, data_arr in [('designed', ext), ('historical', src[102400:]), ('weighted', src[:102400])]:
            row = run_gate_cohort(cname, data_arr, mode)
            assert row['flag_sha'] == ref_open['cohorts'][cname]['flag_sha']
            cohorts[cname] = row
        tot_hmr = sum(v['HMR_all'] for v in cohorts.values())
        gate_results[mode] = dict(
            forward_T=cohorts['weighted']['forward_T'],
            return_T=cohorts['weighted']['return_T'],
            peak_Q=cohorts['weighted']['peak_Q'],
            HMR_both=cohorts['weighted']['HMR_both'],
            HMR_checks_all=tot_hmr,
            cohorts=cohorts,
        )
        print('VERIFIED gate', mode, gate_results[mode]['forward_T'], 'T/dir',
              gate_results[mode]['peak_Q'], 'Q', tot_hmr, 'HMR checks',
              round(time.perf_counter() - t0, 2), 's', flush=True)

    # Synthetic directed stress test for Gate Prototype B explicitly exercising c_0 == 0 AND c_0 != 0!
    c0_hits_real = sum(v['c0_zero_active'] for v in gate_results['sl2_5factor']['cohorts'].values())
    rng = np.random.default_rng(20261228)
    Nsyn = 256
    # Build unimodular M_bar(w) with a_5=1, deg b<=4, deg c<=4, deg d<=3, a*d + b*c == 1 identically,
    # half with c_0 == 0 (forced by choosing a(w) = 1 + w^5 + ..., d = 1/a mod w^4? Wait: build from elementary SL_2 steps!)
    # Even simpler: multiply 5 elementary steps T_j = [[1 + b_j z, rho_j z^2], [1/rho_j, 0]] with b_3 chosen so v^{(4)}_4 = 0!
    syn_in = np.zeros((55, Nsyn), np.uint16)
    syn_exp = np.zeros((55, Nsyn), np.uint16)
    syn_flag = np.zeros(Nsyn, np.uint16)
    syn_c0_zero = 0
    for col in range(Nsyn):
        active = (col % 2 == 0)
        syn_flag[col] = 1 if active else 0
        # Random Dbar, Qbar (18w each)
        Dbar = rng.integers(0, 4096, size=(18, 1), dtype=np.int32)
        Qbar = rng.integers(0, 4096, size=(18, 1), dtype=np.int32)
        # 5 elementary steps with rho_j != 0; force v^{(4)}_4 == 0 on col % 4 == 0 by setting b_3 = 0, b_2 = 0, etc.
        bs = [int(rng.integers(0, 4096)) for _ in range(5)]
        rhos = [int(rng.integers(1, 4096)) for _ in range(5)]
        if col % 4 == 0:
            # Make v^{(4)}_4 = b_0*b_1*b_2*b_3 + ... = 0!
            # Compute v^{(3)} (deg 3) and v^{(2)} (deg 2); top coeff of v^{(4)} is b_3 * v^{(3)}_3 + rho_3/rho_2 * v^{(2)}_2!
            bs[0] = int(rng.integers(1, 4096))
            bs[1] = int(rng.integers(1, 4096))
            bs[2] = int(rng.integers(1, 4096))
            # v0=1, v1=1+b0 z, v2=(1+b1 z)v1 + rho1/rho0 z^2 -> v2_2 = b0*b1 ^ (rho1/rho0)
            v2_2 = j.M.mul(bs[0], bs[1]) ^ j.M.div(rhos[1], rhos[0])
            # v3_3 = b2*v2_2 ^ (rho2/rho1)*b0
            v3_3 = j.M.mul(bs[2], v2_2) ^ j.M.mul(j.M.div(rhos[2], rhos[1]), bs[0])
            if v3_3 != 0:
                bs[3] = j.M.div(j.M.mul(j.M.div(rhos[3], rhos[2]), v2_2), v3_3)
            else:
                bs[0] = 0; bs[1] = 0; bs[2] = 0; bs[3] = 0
                # Check: v2_2 = rho1/rho0, v3_3 = 0, v4_4 = (rho3/rho2)*v2_2 != 0; instead force bs[0]=0, v2_2=0 -> rho1=0 impossible, so pick bs[2] so v3_3 != 0
                bs[0] = 1; bs[1] = 1; bs[2] = 1
                v2_2 = 1 ^ j.M.div(rhos[1], rhos[0])
                v3_3 = v2_2 ^ j.M.div(rhos[2], rhos[1])
                if v3_3 == 0:
                    bs[2] = 2
                    v3_3 = j.M.mul(2, v2_2) ^ j.M.div(rhos[2], rhos[1])
                bs[3] = j.M.div(j.M.mul(j.M.div(rhos[3], rhos[2]), v2_2), v3_3)
        # Multiply 5 elementary transfer matrices
        m00 = np.array([[1]], np.int32); m01 = j.blank(0, 1)
        m10 = j.blank(0, 1); m11 = np.array([[1]], np.int32)
        for s_idx in range(5):
            al = np.array([[1], [bs[s_idx]]], np.int32)
            rh = np.array([rhos[s_idx]], np.int32)
            n00 = pad_to(j.prod(al, m00), s_idx + 2)
            if len(m10):
                n00 ^= mul_z_shift(j.mul(rh, m10), 2, s_idx + 2)
            n01 = pad_to(j.prod(al, m01), s_idx + 3) if len(m01) else j.blank(s_idx + 3, 1)
            if len(m11):
                n01 ^= mul_z_shift(j.mul(rh, m11), 2, s_idx + 3)
            n10 = mul_z_shift(j.mul(j.I[rh], m00), 0, s_idx + 1)
            n11 = mul_z_shift(j.mul(j.I[rh], m01), 0, s_idx + 2) if len(m01) else j.blank(s_idx + 2, 1)
            m00, m01, m10, m11 = n00, n01, n10, n11
        v = m00; u = m01[2:]; vt = m10; ut = m11[2:]
        a_m = v[1:][::-1]; b_m = u[::-1]; c_m = vt[::-1]; d_m = ut[::-1]
        if active and c_m[0, 0] == 0:
            syn_c0_zero += 1
        inp_col = np.vstack((Dbar, Qbar, a_m, b_m, c_m, d_m))[:, 0]
        syn_in[:, col] = inp_col
        if active:
            d_full = np.vstack((np.array([[1]], np.int32), Dbar[::-1]))
            q_full = Qbar[::-1]
            A_hi, B_hi, _ = sl2_5factor_high_rows(d_full, q_full, v, u, vt, ut)
            syn_exp[:, col] = np.vstack((A_hi[::-1], B_hi[::-1], a_m, b_m, c_m, d_m))[:, 0]
        else:
            syn_exp[:, col] = inp_col
    assert syn_c0_zero >= 60, f"Expected >= 60 forced c0==0 active rows, got {syn_c0_zero}"
    bit_syn = int.from_bytes(np.packbits(syn_flag, bitorder='little').tobytes(), 'little')
    sim_syn = g.ExactGateSim(pack(syn_in) + [bit_syn], Nsyn, 48, 841)
    regs_syn = [list(range(12 * i, 12 * (i + 1))) for i in range(55)]
    prev_syn = sim_syn.v.copy()
    f_syn = gate_sl2_5factor_program(sim_syn, regs_syn, 12 * 55, False)
    j.eq(extract(sim_syn.v[:12 * 55], Nsyn), syn_exp)
    ph_syn = 0
    for i in range(0, 12 * 55 + 1, 7):
        ph_syn ^= sim_syn.v[i]; sim_syn.z_ext(i, sim_syn.one)
    b_syn = gate_sl2_5factor_program(sim_syn, regs_syn, 12 * 55, True)
    assert sim_syn.v == prev_syn and sim_syn.phase == ph_syn and f_syn == b_syn
    assert sim_syn.hmr_checked_lanes == Nsyn * sim_syn.next_mid
    syn_c0_report = dict(rows=Nsyn, active=128, forced_c0_zero_active=syn_c0_zero,
                         peak_Q=sim_syn.peak, forward_T=sum(f_syn.values()), HMR_all=sim_syn.hmr_checked_lanes,
                         value_errors=0, phase_errors=0, dirty_scratch=0)
    print('VERIFIED real c0==0 hits:', c0_hits_real, 'synthetic c0==0 stress:', syn_c0_report, flush=True)

    # Write deterministic receipt.json (performance only in stdout!)
    rss = psutil.Process().memory_info().peak_wset
    print(f'PERF elapsed_s={time.perf_counter() - t0:.2f} peak_RSS_MB={rss / 1e6:.2f}', flush=True)

    verified = dict(
        scope=(
            'Two exact 70-word reversible dynamical coordinate families verified on all 102,400 weighted + 14 historical + 664 directed cases: '
            '(1) Frobenius-coupled Riccati pair (Psi_m, W_m) exact for m >= 17 (zero-tape inverse to cut and moments; m < 17 and multi-step t >= 2 blocking proved non-self-contained); '
            '(2) Local-Schur in-place bijection + Reversed-variable unimodular SL_2(F[[w]]) 5-factor high-row transfer exact on all 19 cuts and all jump sizes up to 35 (both forward and zero-tape reverse to cut and all 70 initial moments). '
            'Two isolated gate-level prototypes replayed in both senses on all 103,078 cases with exact values, external linear phase, every HMR sign and clean scratch (840 live data + 1 supplied branch bit included).'
        ),
        weighted=102400,
        historical=14,
        directed=664,
        source_hash=src_sha,
        extras_hash=ext_sha,
        canonical_ref_local_frame_sha=ref_sweep['local']['frame_sha'],
        canonical_ref_local_final_DQ_sha=ref_sweep['local']['final_DQ_sha'],
        canonical_ref_designed_frame_sha=ref_sweep['designed']['frame_sha'],
        canonical_ref_designed_final_DQ_sha=ref_sweep['designed']['final_DQ_sha'],
        riccati_pair=dict(local=ric_loc, designed=ric_des),
        sl2_block_transfer=sl2_plans,
        affine_ranks=ranks,
        gate_prototypes=gate_results,
        c0_zero_hits_in_sl2_gate=c0_hits_real,
        sl2_synthetic_c0_zero_stress=syn_c0_report,
        partitions_exhausted=costs['partitions_exhausted'],
    )
    projected = dict(
        scope='First-principles cost screens over all 65,536 fixed partitions of 18->35 at q=889..1150, comparing Round 02 frontier baseline, Riccati (Psi,W), Local-Schur + SL_2 bilinear-rank screen, and in-place 49-qubit lower bound (excluding tail-carry overlap decoding, coherent branch controls, and Q->N).',
        cost_models=costs,
        complete_Q=None,
        complete_T=None,
        new_score=None,
        net_saving=None,
        build=False,
    )
    (HERE / 'receipt.json').write_text(
        json.dumps(dict(VERIFIED=verified, PROJECTED=projected), ensure_ascii=False, allow_nan=False, indent=2) + '\n',
        encoding='utf-8',
    )

    handoff = dict(
        track='neon_coordinates',
        input='(D[1:m+1], Q[0:m], E[0:70-2m]) in 70 words (840 qubits) at cut m <= 18; gate prototypes operate on active branch m=18, t=5, s=0 with 1 supplied branch bit (841 live qubits).',
        output='Word-level: final normalized (D_k, Q_k, 0) in 70 words matching canonical sweep SHA-256 and zero-tape reverse to cut and all 70 initial moments S. Gate prototypes: (A) Q[0:8] -> H_tilde[2:10] in place; (B) (D[1:19], Q[0:18]) -> (A[6:24], B[5:23]) in place via 5-factor unimodular SL_2.',
        compatible_with=['sweep', 'exchange', 'opening', 'bridge'],
        forward_T=dict(
            local_schur_encoder_m18_t5=gate_results['local_schur']['forward_T'],
            sl2_5factor_high_rows_m18_t5=gate_results['sl2_5factor']['forward_T'],
        ),
        return_T=dict(
            local_schur_encoder_m18_t5=gate_results['local_schur']['return_T'],
            sl2_5factor_high_rows_m18_t5=gate_results['sl2_5factor']['return_T'],
        ),
        peak_Q=dict(
            local_schur_encoder_m18_t5=gate_results['local_schur']['peak_Q'],
            sl2_5factor_high_rows_m18_t5=gate_results['sl2_5factor']['peak_Q'],
        ),
        HMR=dict(
            local_schur_encoder_m18_t5=dict(both_per_row=gate_results['local_schur']['HMR_both'], total_checked=gate_results['local_schur']['HMR_checks_all']),
            sl2_5factor_high_rows_m18_t5=dict(both_per_row=gate_results['sl2_5factor']['HMR_both'], total_checked=gate_results['sl2_5factor']['HMR_checks_all']),
        ),
        scope=verified['scope'],
        verified=dict(
            riccati_m_ge_17_rows=ric_loc['counts']['m_ge_17_verified'],
            riccati_designed_m_lt_17_boundary=ric_des['counts'].get('m_lt_17_unsupported_without_extension', 0),
            sl2_all_103078_zero_tape_exact=True,
            sl2_plans_verified=['(23,27,30,32,34,35)', '(24,30,35)', '(27,35)'],
            affine_rank_dq_h_uv_t_80w=ranks['dq_h_uv_t_80w']['rank'],
            affine_rank_dq_M5_t_79w=ranks['dq_M5_t_79w']['rank'],
            affine_rank_da_ht_75w=ranks['da_ht_75w']['rank'],
            gate_local_schur_T=gate_results['local_schur']['forward_T'],
            gate_sl2_5factor_T=gate_results['sl2_5factor']['forward_T'],
        ),
        projected=dict(
            r2_baseline_best=costs['best']['r2_baseline'],
            local_schur_sl2_rank_E_best=costs['best']['rank_E'],
            local_schur_sl2_rank_W_best=costs['best']['rank_W'],
            inplace_E_no_carry_tax_best=costs['best']['inplace_E_no_carry_tax'],
            inplace_W_no_carry_tax_best=costs['best']['inplace_W_no_carry_tax'],
            riccati_without_exit_pade_T=costs['riccati_step_by_step']['total_without_exit_pade_T'],
        ),
        missing=[
            'Coherent local (H, H_tilde) Schur circuit producing M_t in place without temporary buffer exceeding 49 ancilla qubits (4 words + 1 bit).',
            'In-place 70-word storage of 4-entry M_t alongside (D, Q, T) (affine rank witness = 948 > 840 bits for m=18, t=5).',
            'In-place tail-carry floor(A H / z^(2t))/D decoupling without simultaneous access to overwritten H, D, A (affine rank witness = 900..960 > 840 bits).',
            'Low-row completion A[1:t+1], B[0:t] and uncomputation of M_t from (A, B) at gate level.',
            'Coherent jump-size / cut selection, non-ordinary branches (s > 0, short advance, m <= 17), and final Q -> N conversion.',
        ],
        net_saving=None,
        build=False,
    )
    (HERE / 'handoff.json').write_text(
        json.dumps(handoff, ensure_ascii=False, allow_nan=False, indent=2) + '\n',
        encoding='utf-8',
    )

if __name__ == '__main__':
    main()
