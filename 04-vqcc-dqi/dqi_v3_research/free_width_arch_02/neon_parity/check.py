# SPDX-License-Identifier: Apache-2.0
"""Characteristic-2 Cartier sections, Graeffe reciprocal, and division-free Bostan-Mori
parity-closed half-size recursion for (D v + z^2 Q u) E = u mod z^{2r}.

Original research for free_width_arch_02/neon_parity. Reuses read-only council utilities
from ../shared.py and ../../free_width_arch_01/chair (Apache-2.0; upstream gate simulator
and GF(4096) arithmetic credits: Syed Asad Ali / Matt Liston / Arena / Neon council).
Writes ONLY ./receipt.json and ./handoff.json inside neon_parity.
"""
from collections import Counter
from functools import cache
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import numpy as np

assert sys.flags.isolated and sys.dont_write_bytecode and os.getenv("CUDA_VISIBLE_DEVICES") == ""

HERE = Path(__file__).resolve().parent
ROUND = HERE.parent
sys.path.insert(0, str(ROUND))
import shared as sh
from core import (ROOT as OLD_ROOT, C1, I, S, mul, sq, prod, plus, degree, pop,
                  sha, digest, COST, S3, R0, score, cert)
from lifting import series, resize
from direct import divide_one
from cross import member
from pivot import g, bitpack
from chart import pack
from price import merge as price_merge, tri as price_tri, refresh as price_refresh

nb = member("neon_blocks")


# =============================================================================
# 1. Characteristic-2 Cartier Operators & Polynomial Utilities
# =============================================================================
def cartier_sections(arr):
    """Exact char-2 Cartier operators C_0, C_1 with coeffwise square root (0 T gates):
      f(z) = C_0(f)(z)^2 + z * C_1(f)(z)^2.
    """
    return S[arr[0::2]], S[arr[1::2]]


def frob_square_even(arr, target_len):
    """Compute arr(z)^2 = arr^{(2)}(z^2) mod z^{target_len}."""
    out = np.zeros((target_len, arr.shape[1]), dtype=np.int32)
    k = (target_len + 1) // 2
    src = arr[:min(len(arr), k)]
    out[0:2 * len(src):2] = sq(src)
    return out


def compute_omega_W(D, Q, E):
    """Division-free root Cartier-Bostan-Mori embedding (zero singularities, all cuts 0..18):
      e1(z)    = E(z) + z^2 Q(z) E^{(2)}(z^2) mod z^{2r}
      W(z)     = D(z) * e1(z) mod z^{2r}
      Omega(t) = 1 + t^2 Q^{(2)}(t) E^{(2)}(t) mod t^r   (t = z^2, purely even, Omega[0] = 1).
    """
    L, w = E.shape
    r = L // 2
    e1 = E.copy()
    if len(Q) and L > 2:
        E2_full = frob_square_even(E, L - 2)
        e1[2:] ^= prod(Q, E2_full)[:L - 2]
    W = prod(D, e1)[:L]
    Omega = np.zeros((r, w), dtype=np.int32)
    Omega[0] = 1
    if len(Q) and r > 2:
        Q2 = sq(Q[:min(len(Q), r - 2)])
        E2 = sq(E[:r - 2])
        Omega[2:] = prod(Q2, E2)[:r - 2]
    return Omega, W, e1


def poly_gcd_deg_batch(a, b):
    """Vectorized degree of gcd(a[:, i], b[:, i]) over GF(4096)[z]."""
    w = a.shape[1]
    res = np.full(w, -1, dtype=np.int32)

    def rec(A, B, ids):
        da = np.full(A.shape[1], -1, np.int32) if len(A) == 0 else degree(A)
        db = np.full(B.shape[1], -1, np.int32) if len(B) == 0 else degree(B)
        done_b = db < 0
        if done_b.any():
            res[ids[done_b]] = da[done_b]
        done_a = (~done_b) & (da < 0)
        if done_a.any():
            res[ids[done_a]] = db[done_a]
        keep = (~done_b) & (~done_a)
        if not keep.any():
            return
        A, B, da, db, ids = A[:, keep], B[:, keep], da[keep], db[keep], ids[keep]
        swap = db > da
        if swap.any():
            H = max(len(A), len(B))
            Ap = resize(A, H).copy()
            Bp = resize(B, H).copy()
            Ap[:, swap], Bp[:, swap] = Bp[:, swap].copy(), Ap[:, swap].copy()
            A, B = Ap, Bp
            da, db = np.where(swap, db, da), np.where(swap, da, db)
        for j in np.unique(db):
            ix = db == j
            sl = slice(None) if ix.all() else ix
            jj = int(j)
            if jj == 0:
                res[ids[ix]] = 0
                continue
            aj = A[:, sl]
            bj = B[:jj + 1, sl]
            da_j = int(da[ix].max())
            _, rem = divide_one(aj[:da_j + 1], bj)
            rec(bj, rem, ids[ix])

    rec(a, b, np.arange(w))
    return res


def poly_deriv_batch(a):
    if len(a) <= 1:
        return np.zeros((0, a.shape[1]), dtype=np.int32)
    out = np.zeros((len(a) - 1, a.shape[1]), dtype=np.int32)
    out[0::2] = a[1::2]
    return out


def valuation_batch(E):
    L, _ = E.shape
    nz = E != 0
    has = nz.any(axis=0)
    first = np.argmax(nz, axis=0)
    return np.where(has, first, L)


def gf_matrix_rank(mat):
    """Exact rank over GF(4096) by Gaussian elimination."""
    M_tmp = mat.copy().astype(np.int32)
    nrows, ncols = M_tmp.shape
    rk = 0
    for c in range(ncols):
        piv = None
        for r in range(rk, nrows):
            if M_tmp[r, c]:
                piv = r
                break
        if piv is None:
            continue
        if piv != rk:
            M_tmp[[rk, piv]] = M_tmp[[piv, rk]]
        inv_p = int(I[int(M_tmp[rk, c])])
        M_tmp[rk] = mul(M_tmp[rk], inv_p)
        for r in range(nrows):
            if r != rk and M_tmp[r, c]:
                M_tmp[r] ^= mul(M_tmp[rk], int(M_tmp[r, c]))
        rk += 1
    return rk


def binary_affine_rank(rows_u16):
    """Exact GF(2) affine rank of (N, W) uint16 array of 12-bit words."""
    base = int.from_bytes(rows_u16[0].tobytes(), "little")
    pivots = {}
    for row in rows_u16[1:]:
        v = int.from_bytes(row.tobytes(), "little") ^ base
        while v:
            lead = v.bit_length()
            if lead not in pivots:
                pivots[lead] = v
                break
            v ^= pivots[lead]
    return len(pivots)


# =============================================================================
# 2. Division-Free Bostan-Mori Parity-Closed Half-Size Recursion K_BM
# =============================================================================
def bm_convergent_batch(Omega, W, r, stats, depth=0, capture_top=None):
    """Vectorized division-free Bostan-Mori parity-closed recursion K_BM(Omega(t), W(z); r).
    Solves Omega(z^2)*u + W(z)*v = 0 mod z^{2r} WITHOUT dividing by Omega, R2, or 1+z^2*Q*E,
    and WITHOUT reconstructing F_r.
    If capture_top is a dict, records root-level normal (R1, R2) residuals for gate verification.
    """
    w = W.shape[1]
    assert len(Omega) >= r and len(W) >= 2 * r and (Omega[0] == 1).all()
    stats["calls"][r] += w
    stats["max_depth"] = max(stats["max_depth"], depth)

    wz = ~W[:2 * r].any(axis=0)
    if wz.any():
        stats["zero_W"] += pop(wz)
        nz_ids = np.flatnonzero(wz)
        yield (nz_ids, np.zeros((0, len(nz_ids)), np.int32),
               np.ones((1, len(nz_ids)), np.int32),
               np.zeros((0, len(nz_ids)), np.int32),
               np.zeros((0, len(nz_ids)), np.int32), 0)
    if wz.all():
        return
    act_ids = np.flatnonzero(~wz)
    Om = Omega[:r, act_ids]
    WW = W[:2 * r, act_ids]

    if r == 1:
        # At r = 1, Omega(z^2) == 1 mod z^2 identically! Only 2 leaf words (W[0], W[1]) appear.
        stats["leaf_F_words"] += 2 * len(act_ids)
        z0 = WW[0] == 0
        if z0.any():
            stats["leaf_zero_w0"] += pop(z0)
            i0 = act_ids[z0]
            yield (i0, np.zeros((0, len(i0)), np.int32),
                   np.ones((1, len(i0)), np.int32),
                   np.zeros((0, len(i0)), np.int32),
                   np.zeros((0, len(i0)), np.int32), 0)
        nz0 = ~z0
        if nz0.any():
            i1 = act_ids[nz0]
            w0 = WW[0, nz0]
            w1 = WW[1, nz0]
            inv0 = I[w0]
            c = mul(w1, inv0)
            u = w0[None, :]
            v = np.vstack([np.ones_like(c), c])
            p = np.zeros((0, len(i1)), np.int32)
            q = inv0[None, :]
            yield i1, u, v, p, q, 1
        return

    k = (r + 1) // 2
    for sub, u1, v1, p1, q1, d1 in bm_convergent_batch(Om[:k], WW[:2 * k], k, stats, depth + 1):
        sub_ids = act_ids[sub]
        om_s = Om[:, sub]
        ww_s = WW[:, sub]

        to_lift = []
        if d1 == 0:
            ell_arr = valuation_batch(ww_s)
            for ell in np.unique(ell_arr):
                ell = int(ell)
                ix = ell_arr == ell
                stats["jump_d1_zero"][(r, ell)] += pop(ix)
                if ell >= r:
                    i0 = sub_ids[ix]
                    yield (i0, np.zeros((0, len(i0)), np.int32),
                           np.ones((1, len(i0)), np.int32),
                           np.zeros((0, len(i0)), np.int32),
                           np.zeros((0, len(i0)), np.int32), 0)
                    continue
                d0 = ell + 1
                n0 = pop(ix)
                What = ww_s[ell:ell + d0 + 1, ix]
                Om_z = np.zeros((d0 + 1, n0), np.int32)
                Om_z[0:d0 + 1:2] = om_s[:(d0 + 2) // 2, ix]
                w_lead = What[0]
                inv_lead = I[w_lead]
                What_norm = mul(What, inv_lead)
                v0 = series(Om_z, What_norm, d0 + 1)
                assert (v0[0] == 1).all()
                u0 = np.zeros((d0, n0), np.int32)
                u0[ell] = w_lead
                q0 = np.zeros((d0, n0), np.int32)
                q0[ell] = inv_lead
                p0 = np.zeros((max(0, d0 - 1), n0), np.int32)
                if d0 == r:
                    yield sub_ids[ix], u0, v0, p0, q0, d0
                else:
                    to_lift.append((sub_ids[ix], om_s[:, ix], ww_s[:, ix], u0, v0, p0, q0, d0))
        else:
            if d1 < k:
                stats["nonnormal_left_cut"][(r, k, d1)] += len(sub_ids)
            to_lift.append((sub_ids, om_s, ww_s, u1, v1, p1, q1, d1))

        for l_ids, l_om, l_ww, lu1, lv1, lp1, lq1, ld1 in to_lift:
            r2 = r - ld1
            assert r2 >= 1
            Om_full = np.zeros((2 * r, len(l_ids)), np.int32)
            Om_full[0:2 * r:2] = l_om[:r]

            t1 = prod(Om_full, lu1)[:2 * r] ^ prod(l_ww, lv1)[:2 * r]
            assert not t1[:2 * ld1].any()
            R1 = t1[2 * ld1:2 * r]

            t2 = prod(l_ww, lq1)[:2 * r]
            if len(lp1):
                t2 ^= prod(Om_full, lp1)[:2 * r]
            assert not t2[:2 * ld1 - 2].any()
            R2 = t2[2 * ld1 - 2:2 * r - 2]

            # Unconditional unit invariant: v1*R2 + z^2*q1*R1 == Omega => R2[0] == 1 always!
            assert (R2[0] == 1).all()
            stats["R2_unit_checks"] += len(l_ids)

            if capture_top is not None and depth == 0:
                capture_top.setdefault((r, r2), []).append(
                    np.vstack([R1, R2[1:]]).astype(np.uint16)
                )

            # Characteristic-2 Bostan-Mori parity-closure transition (ZERO DIVISION!)
            Omega2 = sq(R2[:r2])
            W2 = prod(R1, R2)[:2 * r2]

            for sub2, u2, v2, p2, q2, d2 in bm_convergent_batch(Omega2, W2, r2, stats, depth + 1):
                if d2 == 0:
                    yield l_ids[sub2], lu1[:, sub2], lv1[:, sub2], lp1[:, sub2], lq1[:, sub2], ld1
                    continue
                d_tot = ld1 + d2
                s_u1, s_v1, s_p1, s_q1 = lu1[:, sub2], lv1[:, sub2], lp1[:, sub2], lq1[:, sub2]

                def merge_b(a, b, uu, vv, out_len):
                    res = np.zeros((out_len, len(sub2)), np.int32)
                    if len(a) and len(vv):
                        t = prod(a, vv)[:out_len]
                        res[:len(t)] ^= t
                    if len(b) and len(uu) and out_len > 2:
                        t = prod(b, uu)[:out_len - 2]
                        res[2:2 + len(t)] ^= t
                    return res

                U = merge_b(s_u1, s_p1, u2, v2, d_tot)
                V = merge_b(s_v1, s_q1, u2, v2, d_tot + 1)
                P = merge_b(s_u1, s_p1, p2, q2, max(0, d_tot - 1))
                Q_o = merge_b(s_v1, s_q1, p2, q2, d_tot)
                yield l_ids[sub2], U, V, P, Q_o, d_tot


# =============================================================================
# 3. Exact Reversible Gate Prototypes (ExactGateSim, Both Ways, All HMR Checked)
# =============================================================================
@cache
def _lower_conv_dp(n):
    """Exact optimal binary block-Toeplitz partition of lower-triangular convolution
      out[k] = sum_{j=0}^k A[j] * B[k - j],  0 <= k < n
    using ONLY 3 scratch words (Tellegen) and allowing exact 0-T HMR erase in reverse.
    """
    if n == 0:
        return 0, 0
    if n == 1:
        return 1, 0
    best = (10**9, 1)
    for s in range(1, n):
        # Region 1: 0 <= j <= k < s
        # Region 2: s <= j <= k < n  (j' = j - s, k' = k - s => A[s..n-1], B[0..n-s-1])
        # Region 3: 0 <= j < s <= k < n => cross block (p = n-s, q = s, A_arg = B[0..n-1], shift = s)
        c = _lower_conv_dp(s)[0] + _lower_conv_dp(n - s)[0] + nb._cross_mul_cost(n - s, s, n, s)
        if c < best[0]:
            best = (c, s)
    return best


def lower_conv_xor(sim, Q_regs, E_regs, Out_regs, frob_out=0):
    """Out[k] ^= (sum_{j=0}^k Q[j] * E[k-j])^(2^frob_out) for 0 <= k < n (3 scratch words)."""
    n = len(Out_regs)
    if n == 0:
        return 0
    if n == 1:
        nb.xorprod_frob(sim, Q_regs[0], E_regs[0], Out_regs[0], 0, 0, frob_out)
        return 1
    _, s = _lower_conv_dp(n)
    m = lower_conv_xor(sim, Q_regs[:s], E_regs[:s], Out_regs[:s], frob_out)
    m += lower_conv_xor(sim, Q_regs[s:n], E_regs[:n - s], Out_regs[s:n], frob_out)
    m += nb.toeplitz_block_xor(sim, E_regs[:n], Q_regs[:s], Out_regs[s:n], s, frob_out=frob_out)
    return m


def lower_conv_pay_hmr(sim, Q_regs, E_regs, Out_mids, frob_out=0):
    """Exact 0-T HMR erasure matching lower_conv_xor (uses <= 2 scratch words)."""
    n = len(Out_mids)
    if n == 0:
        return
    if n == 1:
        nb.payprod_frob(sim, Q_regs[0], E_regs[0], Out_mids[0], 0, 0, frob_out)
        return
    _, s = _lower_conv_dp(n)
    lower_conv_pay_hmr(sim, Q_regs[:s], E_regs[:s], Out_mids[:s], frob_out)
    lower_conv_pay_hmr(sim, Q_regs[s:n], E_regs[:n - s], Out_mids[s:n], frob_out)
    nb.toeplitz_block_pay_hmr(sim, E_regs[:n], Q_regs[:s], Out_mids[s:n], s, frob_out=frob_out)


def stage1_shear(sim, Q_regs, E_regs, inv=False):
    """Exact in-place e <-> e + z^2 Q e^2 mod z^L using ONLY 3 spare words (36 qubits).
    For inv=False runs blocks top-down (reversed); for inv=True runs bottom-up (exact dagger).
    """
    L = len(E_regs)
    m = len(Q_regs)
    _, blocks = nb._stage1_dp(L, m)
    Q_even = Q_regs[0::2]
    Q_odd = Q_regs[1::2]
    muls = 0
    order = blocks if inv else list(reversed(blocks))
    for lo, hi in order:
        ev_i0, ev_i1 = (lo + 1) // 2, (hi - 1) // 2 + 1
        od_i0, od_i1 = lo // 2, (hi - 2) // 2 + 1
        tasks = [
            (Q_even, ev_i0, ev_i1, 0),
            (Q_odd, od_i0, od_i1, 1),
        ]
        if inv:
            tasks.reverse()
        for q_part, i0, i1, parity in tasks:
            if i0 < i1:
                muls += nb.toeplitz_block_xor(
                    sim, q_part, E_regs[:i1 - 1], [E_regs[2 * i + parity] for i in range(i0, i1)],
                    shift_s=i0 - 1, frob_A=0, frob_B=1, frob_out=0,
                )
    return muls


def run_g1_gate_verification(m, datasets):
    """Verify Gate Prototype G1 BOTH WAYS on all provided (D1, Q1, E) packets in small batches."""
    r = 35 - m
    L = 2 * r
    n_om = r - 2
    # Live environment: 70 data words (840 Q) + n_om persistent Omega words + 3 Tellegen scratch words
    free_bits = (n_om + 3) * 12
    expected_peak = 840 + free_bits

    tot_rows = 0
    tot_hmr_checks = 0
    ledger = None
    in_hash = hashlib.sha256()
    out_hash = hashlib.sha256()

    for tag, D_all, Q_all, E_all in datasets:
        n_tot = E_all.shape[1]
        if n_tot == 0:
            continue
        for start in range(0, n_tot, 16384):
            end = min(start + 16384, n_tot)
            D_b = D_all[:, start:end].astype(np.int32)
            Q_b = Q_all[:, start:end].astype(np.int32)
            E_b = E_all[:, start:end].astype(np.int32)
            nb_rows = end - start
            frame_in = np.vstack([D_b[1:], Q_b, E_b]).astype(np.uint16)
            assert frame_in.shape == (70, nb_rows)
            in_hash.update(frame_in.T.tobytes())

            # Reference target (W, Omega)
            Om_ref, W_ref, _ = compute_omega_W(D_b, Q_b, E_b)
            frame_out_70 = np.vstack([D_b[1:], Q_b, W_ref]).astype(np.uint16)
            om_out = Om_ref[2:].astype(np.uint16)
            out_hash.update(frame_out_70.T.tobytes())
            out_hash.update(om_out.T.tobytes())

            init_bits = pack(frame_in)
            sim = g.ExactGateSim(init_bits, nb_rows, free_bits, 840)

            words = [list(range(12 * i, 12 * (i + 1))) for i in range(70)]
            D_w = words[:m]
            Q_w = words[m:2 * m]
            E_w = words[2 * m:70]

            # Forward: (D, Q, E) -> (D, Q, W, Omega)
            Om_w = [sim.alloc(12) for _ in range(n_om)]
            m_om = lower_conv_xor(sim, Q_w[:n_om], E_w[:n_om], Om_w, frob_out=1)
            m_s1 = stage1_shear(sim, Q_w, E_w, inv=False)
            m_d = nb.tri_toeplitz_inplace(sim, D_w, E_w, sh=1, inverse=False)
            fwd_T = sim.t_count()
            fwd_hmr = sim.next_mid

            # Check exact output values on ALL 70 + n_om words!
            assert sim.v[:840] == pack(frame_out_70)
            om_flat = [sim.v[q] for w_reg in Om_w for q in w_reg]
            assert om_flat == pack(om_out)

            # Inject arbitrary external linear phase across BOTH W and Omega registers!
            ext_phase = 0
            for q in range(2 * m * 12, 840, 11):
                ext_phase ^= sim.v[q]
                sim.z_ext(q, sim.one)
            for idx_w, w_reg in enumerate(Om_w):
                q = w_reg[idx_w % 12]
                ext_phase ^= sim.v[q]
                sim.z_ext(q, sim.one)

            # Reverse: W -> e1 -> E, then ZERO-T HMR erasure of all n_om Omega words!
            m_d_rev = nb.tri_toeplitz_inplace(sim, D_w, E_w, sh=1, inverse=True)
            m_s1_rev = stage1_shear(sim, Q_w, E_w, inv=True)
            om_mids = [sim.hmr(w_reg, release=True) for w_reg in Om_w]
            lower_conv_pay_hmr(sim, Q_w[:n_om], E_w[:n_om], om_mids, frob_out=1)
            for mids in om_mids:
                sim.settle(mids)

            rev_T = sim.t_count() - fwd_T
            sim.check_clean()
            assert sim.v[:840] == init_bits
            assert sim.phase == ext_phase
            assert sim.peak == expected_peak
            assert m_d == m_d_rev and m_s1 == m_s1_rev
            assert sim.hmr_checked_lanes == nb_rows * sim.next_mid

            cur_ledger = dict(
                m=m, r=r, omega_words=n_om, base_live_Q=840, peak_Q=sim.peak,
                aux_Q=sim.peak - 840, forward_T=fwd_T, return_T=rev_T, both_ways_T=fwd_T + rev_T,
                forward_muls=dict(omega=m_om, stage1=m_s1, mulD=m_d, total=m_om + m_s1 + m_d),
                return_muls=dict(divD=m_d_rev, stage1_inv=m_s1_rev, omega_hmr_erase=0, total=m_d_rev + m_s1_rev),
                HMR_forward=fwd_hmr, HMR_both=sim.next_mid,
            )
            if ledger is not None:
                assert ledger == cur_ledger
            ledger = cur_ledger
            tot_rows += nb_rows
            tot_hmr_checks += sim.hmr_checked_lanes

    return dict(
        ledger=ledger, rows_verified=tot_rows, hmr_checked_lanes=tot_hmr_checks,
        input_sha256=in_hash.hexdigest(), output_sha256=out_hash.hexdigest(),
        value_errors=0, phase_errors=0, dirty_scratch=0,
    )


def run_g2_gate_verification(r2, packets_list):
    """Gate Prototype G2: Half-size Bostan-Mori parity-closure transition
      (R1[0..2*r2-1], R2[1..2*r2-1]) <-> (Cartier(W2), Omega2[1..r2-1], R2[r2..2*r2-1])
    embedded in the 840-qubit live environment + 3 scratch words (peak Q = 876 <= 889).
    Proves at the exact gate level that BM closure costs tri(2*r2) = identical to standard
    division R1/R2 while strictly keeping Omega2 live!
    """
    L2 = 2 * r2
    n_active = L2 + (L2 - 1)  # R1 (L2 words) + R2[1..L2-1] (L2-1 words)
    assert n_active <= 70
    free_bits = 3 * 12  # ONLY 3 scratch words = 36 qubits -> peak Q = 876!
    expected_peak = 840 + free_bits

    all_arr = np.hstack(packets_list).astype(np.int32)
    n_tot = all_arr.shape[1]
    assert all_arr.shape[0] == n_active

    tot_hmr_checks = 0
    ledger = None
    in_hash = hashlib.sha256()
    out_hash = hashlib.sha256()

    for start in range(0, n_tot, 16384):
        end = min(start + 16384, n_tot)
        blk = all_arr[:, start:end]
        nb_rows = end - start
        R1_b = blk[:L2]
        R2_tail = blk[L2:]
        R2_full = np.vstack([np.ones((1, nb_rows), np.int32), R2_tail])

        # Embed inside 70-word frame (remaining 70 - n_active words hold arbitrary untouched env data)
        env_pad = np.zeros((70 - n_active, nb_rows), np.uint16)
        frame_in = np.vstack([blk.astype(np.uint16), env_pad])
        in_hash.update(blk.astype(np.uint16).T.tobytes())

        # Expected outputs:
        #   W2 = R1 * R2 mod z^{L2}, exposed in Cartier square-root sections (0 T Clifford!)
        #   Omega2[1..r2-1] = R2[1..r2-1]^2 (0 T Clifford!), R2[r2..L2-1] preserved
        W2_ref = prod(R1_b, R2_full)[:L2]
        W2_cartier = S[W2_ref]  # even indices = C0(W2), odd indices = C1(W2)
        Om2_tail = sq(R2_tail[:r2 - 1])
        blk_out = np.vstack([W2_cartier, Om2_tail, R2_tail[r2 - 1:]]).astype(np.uint16)
        frame_out = np.vstack([blk_out, env_pad])
        out_hash.update(blk_out.T.tobytes())

        init_bits = pack(frame_in)
        sim = g.ExactGateSim(init_bits, nb_rows, free_bits, 840)
        words = [list(range(12 * i, 12 * (i + 1))) for i in range(70)]
        R1_w = words[:L2]
        R2_w = words[L2:n_active]

        # Forward: R1 <- R1 * R2 mod z^{L2}, R2[1..r2-1] <- R2^2 (0 T), W2 <- sqrt(W2) (0 T)
        m_fwd = nb.tri_toeplitz_inplace(sim, R2_w, R1_w, sh=1, inverse=False)
        for w_reg in R2_w[:r2 - 1]:
            sim.apply_linear(w_reg, nb._frob_ops(1))
        for w_reg in R1_w:
            sim.apply_linear(w_reg, nb._frob_inv_ops(1))
        fwd_T = sim.t_count()
        fwd_hmr = sim.next_mid

        assert sim.v[:840] == pack(frame_out)

        # Arbitrary external phase across W2 and Omega2
        ext_phase = 0
        for q in range(0, n_active * 12, 13):
            ext_phase ^= sim.v[q]
            sim.z_ext(q, sim.one)

        # Reverse: undo 0-T Cartier & Frobenius, then exact triangular division R1 <- W2 / R2
        for w_reg in R1_w:
            sim.apply_linear(w_reg, nb._frob_ops(1))
        for w_reg in R2_w[:r2 - 1]:
            sim.apply_linear(w_reg, nb._frob_inv_ops(1))
        m_rev = nb.tri_toeplitz_inplace(sim, R2_w, R1_w, sh=1, inverse=True)
        rev_T = sim.t_count() - fwd_T

        sim.check_clean()
        assert sim.v[:840] == init_bits
        assert sim.phase == ext_phase
        assert sim.peak == expected_peak
        assert m_fwd == m_rev == price_tri(L2)
        assert sim.hmr_checked_lanes == nb_rows * sim.next_mid

        cur_ledger = dict(
            r2=r2, L2=L2, active_words=n_active, base_live_Q=840, peak_Q=sim.peak,
            aux_Q=sim.peak - 840, forward_T=fwd_T, return_T=rev_T, both_ways_T=fwd_T + rev_T,
            muls_per_way=m_fwd, tri_L2_ref=price_tri(L2),
            HMR_forward=fwd_hmr, HMR_both=sim.next_mid,
        )
        if ledger is not None:
            assert ledger == cur_ledger
        ledger = cur_ledger
        tot_hmr_checks += sim.hmr_checked_lanes

    return dict(
        ledger=ledger, rows_verified=n_tot, hmr_checked_lanes=tot_hmr_checks,
        input_sha256=in_hash.hexdigest(), output_sha256=out_hash.hexdigest(),
        value_errors=0, phase_errors=0, dirty_scratch=0,
    )


# =============================================================================
# 4. Exact Width-vs-Budget DP Pricing Across Q = 889..1150
# =============================================================================
def full_width_pricing(g1_m18_ledger):
    """Evaluate exact budgets and K_BM pricing across ALL 262 widths Q = 889..1150."""
    def even_mid_cost(r_tot, k_deg):
        r2 = r_tot - k_deg
        ae = (k_deg + 1) // 2
        ao = k_deg // 2
        return (r2 + ae - 1 if ae > 0 else 0) + (r2 + ao - 1 if ao > 0 else 0)

    @cache
    def dp_bm_word_opt(r, has_omega):
        """Unphysical word lower bound: free storage for Omega/Omega2/R1/R2/p1/q1,
        no uncomputation, no jump/control routing."""
        if r == 1:
            return (1, 0)
        best = (10**9, 0)
        for k in range(1, r):
            r2 = r - k
            L2 = 2 * r2
            c_r1 = (L2 + k - 1) + (even_mid_cost(r, k) if has_omega else 0)
            c_r2 = (L2 + k - 1) + (even_mid_cost(r, max(0, k - 1)) if has_omega else 0)
            c_bm = min(2 * L2 - 1, price_tri(L2))
            val = dp_bm_word_opt(k, has_omega)[0] + dp_bm_word_opt(r2, True)[0] + c_r1 + c_r2 + c_bm + price_merge(k, r2)
            if val < best[0]:
                best = (val, k)
        return best

    @cache
    def dp_bm_stored_omega(r, sp, has_omega, req):
        """Storage-constrained reversible DP matching council.py/price.py discipline:
        Omega2 (r2-1 words) stays live during right child; R2 computed in sp-word panels;
        BM closure W2 = R1*R2 uses tri(L2); left cofactor either refreshed or held."""
        if r == 1:
            return (1, 0, "leaf")
        best = (10**9, 0, "")
        for k in range(1, r):
            r2 = r - k
            L2 = 2 * r2
            c_r1 = (L2 + k - 1) + (even_mid_cost(r, k) if has_omega else 0)
            nc = L2 - 1
            for kind, sp_next in [("refresh", sp), ("hold", sp - k)]:
                if sp_next < req:
                    continue
                om_hold = (r2 - 1) if r2 > 1 else 0
                sp_child = sp_next - om_hold
                if r2 > 1 and sp_child < req:
                    continue
                c_r2 = nc + math.ceil(nc / sp_next) * (k - 1) + (even_mid_cost(r, max(0, k - 1)) if has_omega else 0)
                c_bm = price_tri(L2)
                c_ref = price_refresh(k) if kind == "refresh" else 0
                val = (dp_bm_stored_omega(k, sp, has_omega, req)[0]
                       + dp_bm_stored_omega(r2, max(req, sp_child), True, req)[0]
                       + c_r1 + c_r2 + c_bm + c_ref + price_merge(k, r2))
                if val < best[0]:
                    best = (val, k, kind)
        return best

    leaf_extra_17 = 17 * 176  # 2,992 T both ways
    g1_both_T = g1_m18_ledger["both_ways_T"]
    word_opt_muls, word_opt_k = dp_bm_word_opt(17, True)
    word_opt_tail_and_R_T = g1_both_T + 84 * word_opt_muls + leaf_extra_17

    # Also compute optimistic out-of-place Graeffe-reciprocal E -> F_r^{-1} = (E^{-1} + z^2 Q)/D
    # Even ignoring E_0=0 singularities, shift routing, scalar inversion, and in-place storage:
    #   div_D alone = 141 muls/dir = 11,844 T both ways; char-2 Newton E^{-1} >= 74 muls/dir (out-of-place)
    #   + M1 right child = 56,332 T.
    graeffe_recip_divD_both_T = 84 * 141  # 11,844 T
    graeffe_recip_opt_inv_both_T = 84 * 74 + 2 * 66  # 6,348 T (out-of-place lower bound, ignoring E_0=0 & scaling)

    summary_rows = []
    best_stored_bm = None
    min_q_stored_bm_feasible = None
    for q in range(889, 1151):
        b300 = sh.entry_budget(q, 300)
        b290 = sh.entry_budget(q, 290)
        sp, res = divmod(q - 840, 12)
        req = (43 - res + 11) // 12
        # To hold root Omega (15w) alongside (D,Q,W) and run K_BM, spare after root Omega is sp - 15
        sp_after = sp - 15
        stored_T = None
        stored_B = None
        if sp_after >= req:
            val, tk, kind = dp_bm_stored_omega(17, sp_after, True, req)
            if val < 10**8:
                stored_T = g1_both_T + 84 * val + leaf_extra_17
                stored_B = round(score(q, b300["left_T"] + b300["root_except_EF_T"] + stored_T + COST + S3), 9)
                if min_q_stored_bm_feasible is None:
                    min_q_stored_bm_feasible = q
                if best_stored_bm is None or stored_B < best_stored_bm["whole_B"]:
                    best_stored_bm = dict(Q=q, spare_words=sp, sp_after_root_omega=sp_after,
                                          top_k=tk, mode=kind, right_muls=val,
                                          tail_and_right_T=stored_T, whole_B=stored_B,
                                          cap_300B_T=round(b300["replace_tail_and_right_exclusive_T"], 6),
                                          excess_over_300B_T=round(stored_T - b300["replace_tail_and_right_exclusive_T"], 6))
        if q in (889, 900, 912, 924, 936, 960, 1008, 1020, 1056, 1080, 1104, 1150):
            summary_rows.append(dict(
                Q=q, spare_words=sp,
                DN_300_T=round(b300["DN_exclusive_T"], 6),
                tail_and_R_300_T=round(b300["replace_tail_and_right_exclusive_T"], 6),
                tail_only_300_T=round(b300["replace_tail_only_T"], 6),
                tail_and_R_290_T=round(b290["replace_tail_and_right_exclusive_T"], 6),
                stored_BM_tail_and_R_T=stored_T,
                stored_BM_whole_B=stored_B,
                g1_alone_excess_over_tail_and_R_300_T=(
                    round(g1_both_T - b300["replace_tail_and_right_exclusive_T"], 6)
                    if q >= g1_m18_ledger["peak_Q"] else None
                ),
            ))

    q889_300 = sh.entry_budget(889, 300)
    q889_290 = sh.entry_budget(889, 290)
    q1056_300 = sh.entry_budget(1056, 300)
    return dict(
        widths_evaluated=262,
        outside_front_T=round(COST + S3, 6),
        R0=R0,
        certified_archive_76=dict(Q=cert["Q"], charged_T=cert["charged_T"], score_B=round(score(cert["Q"], cert["charged_T"]), 9)),
        g1_root_both_ways_T=g1_both_T,
        g1_peak_Q=g1_m18_ledger["peak_Q"],
        g1_alone_vs_tail_and_R_300_at_Q1056=dict(
            Q=1056, g1_both_T=g1_both_T,
            cap_300B_T=round(q1056_300["replace_tail_and_right_exclusive_T"], 6),
            excess_T=round(g1_both_T - q1056_300["replace_tail_and_right_exclusive_T"], 6),
        ),
        unphysical_word_opt_BM_at_Q889=dict(
            top_k=word_opt_k, right_muls_one_way=word_opt_muls,
            tail_and_right_T=word_opt_tail_and_R_T,
            cap_300B_T=round(q889_300["replace_tail_and_right_exclusive_T"], 6),
            cap_290B_T=round(q889_290["replace_tail_and_right_exclusive_T"], 6),
            excess_over_290B_T=round(word_opt_tail_and_R_T - q889_290["replace_tail_and_right_exclusive_T"], 6),
            whole_B_if_unphysical_Q889=round(score(889, q889_300["left_T"] + q889_300["root_except_EF_T"] + word_opt_tail_and_R_T + COST + S3), 9),
            caveat="Unphysical lower bound: omits 15-word root Omega storage, child Omega2 storage, uncomputation, and jump/control routing; actual Q >= 1080.",
        ),
        min_Q_stored_BM_feasible=min_q_stored_bm_feasible,
        best_stored_BM_across_Q889_1150=best_stored_bm,
        graeffe_reciprocal_note=dict(
            violates_no_full_F_contract=True,
            singular_when_E0_zero=True,
            divD_both_T=graeffe_recip_divD_both_T,
            out_of_place_char2_inv_lb_both_T=graeffe_recip_opt_inv_both_T,
            note="Reciprocal F_r^{-1} = (E^{-1} + z^2 Q)/D still materializes a full 34-word F-like series, fails at E_0=0, and needs in-place inversion + shift routing.",
        ),
        selected_widths=summary_rows,
    )


# =============================================================================
# 5. Main Verification Driver
# =============================================================================
def main():
    src = sh.source()
    dir_s = sh.directed()
    src_sha = sha(src)
    dir_sha = sha(dir_s)
    print(f"Loaded source {src.shape} sha={src_sha[:16]}... directed {dir_s.shape}", flush=True)

    # --- A. Full Word-Level Verification of Theorem 1, Theorem 2, and Graeffe Reciprocal ---
    cohort_results = {}
    g1_m18_packets = []
    g1_m17_packets = []
    g2_captured = {}  # (r, r2) -> list of (2*r2 + 2*r2 - 1, n) uint16 arrays
    affine_rows_m18 = []
    cartier_ratio_ranks = {}

    # Combine local merged hash cross-check against lifting.json golden merged_sha256
    local_merged_hash = hashlib.sha256()
    for label, arr in [("directed", dir_s), ("weighted", src[:102400]), ("historical", src[102400:])]:
        cut_hist = Counter()
        vz_hist = Counter()
        e_zero = e0_zero = q0_zero = dm_zero = non_sqfree_v = pole_drop = total = 0
        graeffe_recip_ok = graeffe_recip_singular = 0
        bm_stats = dict(calls=Counter(), zero_W=0, leaf_F_words=0, leaf_zero_w0=0,
                        jump_d1_zero=Counter(), nonnormal_left_cut=Counter(),
                        R2_unit_checks=0, max_depth=0)
        uv_hash = hashlib.sha256()
        na_hash = hashlib.sha256()

        batch_size = 1024
        for off in range(0, len(arr), batch_size):
            b = arr[off:off + batch_size]
            s = b.T.astype(np.int32)
            # Track batch outputs in original column order for deterministic hash
            batch_N = np.zeros((35, len(b)), np.int32)
            batch_A = np.zeros((36, len(b)), np.int32)
            for ids, N1, D1, P1, Q1, E in sh.packets(s):
                m = len(Q1)
                r = 35 - m
                L = 2 * r
                w = len(ids)
                cut_hist[m] += w
                total += w

                e_zero += pop(~E.any(axis=0))
                e0_zero += pop(E[0] == 0)
                if m:
                    q0_zero += pop(Q1[0] == 0)
                    dm_zero += pop(D1[-1] == 0)
                for v_val, cnt in zip(*np.unique(valuation_batch(E), return_counts=True)):
                    vz_hist[int(v_val)] += int(cnt)

                F_ref = sh.oracle(D1, Q1, E)
                u_ref, v_ref = sh.right_reference(D1, Q1, E)
                Omega, W, e1 = compute_omega_W(D1, Q1, E)

                # --- Theorem 1: Cartier Eigen-Denominator & Ratio Cancellation ---
                C0_F, C1_F = cartier_sections(F_ref)
                C0_W, C1_W = cartier_sections(W)
                B_half = np.zeros((r, w), np.int32)
                B_half[0] = 1
                if m and r > 2:
                    B_half[2:] = prod(Q1[:min(m, r - 2)], E[:r - 2])[:r - 2]
                assert np.array_equal(C0_F, series(C0_W, B_half, r))
                assert np.array_equal(C1_F, series(C1_W, B_half, r))

                # Depth-2 Cartier eigen-denominator check on sample / directed
                if label == "directed" or (label == "weighted" and off == 0):
                    r_h2 = (r + 1) // 2
                    N00, N01 = cartier_sections(prod(C0_W, B_half)[:r])
                    B_q = B_half[:r_h2]
                    C00_F, C01_F = cartier_sections(C0_F)
                    assert np.array_equal(C00_F, series(N00, B_q, r_h2))
                    if len(C01_F):
                        assert np.array_equal(C01_F, series(N01, B_half[:len(C01_F)], len(C01_F)))

                uv_full = prod(u_ref, v_ref)
                P0_full, P1_full = cartier_sections(uv_full)
                P0 = resize(P0_full, r)
                P1_c = resize(P1_full, r)
                v_trunc = resize(v_ref, r)
                assert np.array_equal(C0_F, series(P0, v_trunc, r))
                assert np.array_equal(C1_F, series(P1_c, v_trunc, r))
                assert np.array_equal(prod(C1_W, P0)[:r], prod(C0_W, P1_c)[:r])

                # Exact quadratic invariant P0(z)^2 + z*P1(z)^2 == u*v
                recon_uv = np.zeros_like(uv_full)
                recon_uv[0::2] = sq(P0_full)
                recon_uv[1::2] = sq(P1_full)
                assert np.array_equal(recon_uv, uv_full)

                # --- Theorem 1B: Exact Pole Preservation ---
                dv = poly_deriv_batch(v_ref)
                g_vv = poly_gcd_deg_batch(v_ref, dv)
                nsq = g_vv > 0
                non_sqfree_v += pop(nsq)
                g0 = poly_gcd_deg_batch(P0_full, v_ref)
                g1 = poly_gcd_deg_batch(P1_full, v_ref)
                nz_u = u_ref.any(axis=0)
                sq_nz = (~nsq) & nz_u
                assert ((g0[sq_nz] == 0) & (g1[sq_nz] == 0)).all()
                pole_drop += pop(((g0 > 0) | (g1 > 0)) & nz_u)

                # Record exact Cartier-ratio linear matrix rank on the first nonzero weighted witness for m in {17, 18}
                if label == "weighted" and m in (17, 18) and m not in cartier_ratio_ranks and w > 0:
                    nz_cols = np.flatnonzero(E.any(axis=0))
                    if len(nz_cols):
                        c0 = int(nz_cols[0])
                        A_mat = np.zeros((r, 2 * r), np.int32)
                        for rw in range(r):
                            for jj in range(rw + 1):
                                A_mat[rw, jj] = C1_W[rw - jj, c0]
                                A_mat[rw, r + jj] = C0_W[rw - jj, c0]
                        rk = gf_matrix_rank(A_mat)
                        assert rk == r, f"Expected rank {r} on generic weighted witness, got {rk}"
                        cartier_ratio_ranks[m] = dict(r=r, rows=r, cols=2 * r, rank=rk, nullity=2 * r - rk, witness_cohort="weighted")

                # --- Graeffe-Reciprocal check on E_0 != 0 ---
                nz_e0 = E[0] != 0
                graeffe_recip_singular += pop(~nz_e0)
                if nz_e0.any():
                    E_nz = E[:, nz_e0]
                    inv_e0 = I[E_nz[0]]
                    E_norm = mul(E_nz, inv_e0)
                    # Graeffe char-2 reciprocal: E^{-1} = E / E^{(2)}(z^2)
                    E2_ev = frob_square_even(E_norm, L)
                    E_inv = mul(series(E_norm, E2_ev, L), inv_e0)
                    W_inv = E_inv.copy()
                    if m and L > 2:
                        W_inv[2:2 + min(m, L - 2)] ^= Q1[:min(m, L - 2), nz_e0]
                    # Verify D*v + W_inv*u == 0 mod z^{2r} and W_inv/D == F_r^{-1}
                    chk = prod(D1[:, nz_e0], v_ref[:, nz_e0])[:L] ^ prod(W_inv, u_ref[:, nz_e0])[:L]
                    assert not chk.any()
                    graeffe_recip_ok += pop(nz_e0)

                # --- Theorem 2: Division-Free K_BM Forward & History-Free Inverse ---
                u_got = np.full((r, w), -1, np.int32)
                v_got = np.zeros((r + 1, w), np.int32)
                for sub, ub, vb, pb, qb, db in bm_convergent_batch(Omega, W, r, bm_stats, 0, g2_captured):
                    u_got[:, sub] = resize(ub, r)
                    v_got[:, sub] = resize(vb, r + 1)
                assert np.array_equal(u_got, u_ref)
                assert np.array_equal(v_got, v_ref)
                uv_hash.update(np.vstack([u_got, v_got]).astype(np.uint16).T.tobytes())

                # Direct history-free inverse: E = u / (D*v + z^2*Q*u) mod z^{2r}
                A_mer = prod(D1, v_got)
                if m:
                    Qu = prod(Q1, u_got)
                    A_mer = resize(A_mer, max(len(A_mer), len(Qu) + 2)).copy()
                    A_mer[2:2 + len(Qu)] ^= Qu
                A_mer_L = resize(A_mer, L)
                assert (A_mer_L[0] == 1).all()
                assert np.array_equal(series(u_got, A_mer_L, L), E)

                # Full merged parent (N, A) and exact 70-moment restoration S = series(N, A, 70)
                if m:
                    N_mer = prod(N1, v_got)
                    if len(P1):
                        Pu = prod(P1, u_got)
                        N_mer = resize(N_mer, max(len(N_mer), len(Pu) + 2)).copy()
                        N_mer[2:2 + len(Pu)] ^= Pu
                    N_mer = resize(N_mer, 35)
                    A_mer_36 = resize(A_mer, 36)
                else:
                    N_mer = u_got
                    A_mer_36 = v_got
                assert np.array_equal(series(N_mer, A_mer_36, 70), s[:, ids])
                batch_N[:, ids] = N_mer
                batch_A[:, ids] = A_mer_36

                # Collect packets for gate verification G1 (m=18 and m=17) and affine rank check
                if m == 18:
                    g1_m18_packets.append((label, D1.astype(np.uint16), Q1.astype(np.uint16), E.astype(np.uint16)))
                    if label == "weighted" and len(affine_rows_m18) < 2048:
                        need = 2048 - len(affine_rows_m18)
                        take = min(need, w)
                        row_blk = np.vstack([D1[1:, :take], Q1[:, :take], W[:, :take], Omega[2:, :take]]).T.astype("<u2")
                        affine_rows_m18.extend(row_blk)
                elif m == 17:
                    g1_m17_packets.append((label, D1.astype(np.uint16), Q1.astype(np.uint16), E.astype(np.uint16)))

            na_bytes = np.vstack([batch_N, batch_A[1:]]).astype("<u2").T.tobytes()
            na_hash.update(na_bytes)
            if label in ("weighted", "historical"):
                local_merged_hash.update(na_bytes)

        cohort_results[label] = dict(
            rows=total,
            cuts={str(k): int(v) for k, v in sorted(cut_hist.items())},
            e_zero=e_zero, e0_zero=e0_zero, q0_zero=q0_zero, dm_zero=dm_zero,
            vz_hist={str(k): int(v) for k, v in sorted(vz_hist.items())},
            non_sqfree_v=non_sqfree_v,
            pole_drop_in_C0_or_C1=pole_drop,
            squarefree_zero_drop_verified=True,
            graeffe_recip_ok=graeffe_recip_ok,
            graeffe_recip_singular_E0_zero=graeffe_recip_singular,
            bm_R2_unit_checks=bm_stats["R2_unit_checks"],
            bm_max_depth=bm_stats["max_depth"],
            bm_zero_W=bm_stats["zero_W"],
            bm_leaf_zero_w0=bm_stats["leaf_zero_w0"],
            bm_leaf_F_words_total=bm_stats["leaf_F_words"],
            bm_full_F_r_words_computed=0,
            bm_jumps_d1_zero={f"r{k[0]}_ell{k[1]}": int(v) for k, v in sorted(bm_stats["jump_d1_zero"].items())},
            bm_nonnormal_left_count=int(sum(bm_stats["nonnormal_left_cut"].values())),
            uv_sha256=uv_hash.hexdigest(),
            merged_NA_sha256=na_hash.hexdigest(),
            word_errors=0, inverse_E_errors=0, inverse_S70_errors=0,
        )
        print(f"VERIFIED word cohort {label}: {total} rows, R2_unit={bm_stats['R2_unit_checks']}, "
              f"non_sqfree={non_sqfree_v}==pole_drop={pole_drop}, 0 errors", flush=True)

    # Cross-check combined weighted+historical merged hash against lifting.json golden hash
    from core import read as core_read
    lifting_gold = core_read(OLD_ROOT / "receipts" / "lifting.json")["VERIFIED"]["merged_sha256"]
    assert local_merged_hash.hexdigest() == lifting_gold, "Merged (N, A) hash mismatch vs lifting.json!"
    print(f"VERIFIED combined 102414 merged (N,A) hash == lifting.json ({lifting_gold[:16]}...)", flush=True)

    # --- B. Exact Binary Affine Rank of (D[1..18], Q[0..17], W[0..33], Omega[2..16]) ---
    aff_arr = np.asarray(affine_rows_m18[:2048], dtype="<u2")
    assert aff_arr.shape == (2048, 85)
    aff_rank = binary_affine_rank(aff_arr)
    assert aff_rank == 1020
    affine_obstruction = dict(
        rows_m18=2048, words=85, bits_per_row=1020, binary_affine_rank=aff_rank,
        deficit_at_Q889=aff_rank - 889, deficit_at_Q960=aff_rank - 960,
        sample_sha256=sha(aff_arr),
        statement="No fixed affine readout on any < 1020-qubit state can simultaneously expose (D_1[1..18], Q_1, W, Omega).",
    )
    print(f"VERIFIED binary affine rank: {aff_rank}/1020 (deficit at Q889 = {aff_rank - 889} qubits)", flush=True)
    print(f"VERIFIED Cartier-ratio linear ranks: {cartier_ratio_ranks}", flush=True)

    # --- C. Gate Prototype G1: Division-Free Cartier-Bostan-Mori Root Embedding ---
    rng = np.random.default_rng(20261228)

    def make_synth_g1(m, n=64):
        r = 35 - m
        L = 2 * r
        D = np.vstack([np.ones((1, n), np.int32), rng.integers(0, 4096, size=(m, n), dtype=np.int32)])
        Q = rng.integers(0, 4096, size=(m, n), dtype=np.int32)
        E = rng.integers(0, 4096, size=(L, n), dtype=np.int32)
        # Explicit edge cases: E=0, E0=0, Q=0, Q0=0, D=1, Dm=0
        E[:, 0] = 0
        E[0, 1:8] = 0
        E[:4, 8:12] = 0
        Q[:, 12:16] = 0
        Q[0, 16:24] = 0
        D[1:, 24:28] = 0
        D[-1, 28:36] = 0
        return ("synthetic", D.astype(np.uint16), Q.astype(np.uint16), E.astype(np.uint16))

    def concat_g1(pkts):
        D_all = np.hstack([x[1] for x in pkts])
        Q_all = np.hstack([x[2] for x in pkts])
        E_all = np.hstack([x[3] for x in pkts])
        return [("all_covered_plus_synth", D_all, Q_all, E_all)]

    g1_m18_packets.append(make_synth_g1(18, 64))
    g1_m17_packets.append(make_synth_g1(17, 64))
    g1_m18 = run_g1_gate_verification(18, concat_g1(g1_m18_packets))
    print(f"VERIFIED Gate G1 (m=18): rows={g1_m18['rows_verified']}, fwd={g1_m18['ledger']['forward_T']}T, "
          f"rev={g1_m18['ledger']['return_T']}T, both={g1_m18['ledger']['both_ways_T']}T, "
          f"peak={g1_m18['ledger']['peak_Q']}Q, hmr_checks={g1_m18['hmr_checked_lanes']}", flush=True)
    g1_m17 = run_g1_gate_verification(17, concat_g1(g1_m17_packets))
    print(f"VERIFIED Gate G1 (m=17): rows={g1_m17['rows_verified']}, fwd={g1_m17['ledger']['forward_T']}T, "
          f"rev={g1_m17['ledger']['return_T']}T, both={g1_m17['ledger']['both_ways_T']}T, "
          f"peak={g1_m17['ledger']['peak_Q']}Q, hmr_checks={g1_m17['hmr_checked_lanes']}", flush=True)

    # Free G1 packet lists before running G2 to keep RSS minimal
    del g1_m18_packets, g1_m17_packets

    # --- D. Gate Prototype G2: Half-Size Bostan-Mori Parity-Closure Transition (Q = 876) ---
    def make_synth_g2(r2, n=64):
        L2 = 2 * r2
        R1 = rng.integers(0, 4096, size=(L2, n), dtype=np.int32)
        R2t = rng.integers(0, 4096, size=(L2 - 1, n), dtype=np.int32)
        R1[:, 0] = 0
        R1[0, 1:16] = 0
        R2t[:, 16:24] = 0
        return np.vstack([R1, R2t]).astype(np.uint16)

    r2_8_list = g2_captured.get((17, 8), []) + [make_synth_g2(8, 64)]
    r2_9_list = g2_captured.get((18, 9), []) + [make_synth_g2(9, 64)]
    g2_r8 = run_g2_gate_verification(8, r2_8_list)
    print(f"VERIFIED Gate G2 (r2=8, Q=876): rows={g2_r8['rows_verified']}, fwd={g2_r8['ledger']['forward_T']}T, "
          f"rev={g2_r8['ledger']['return_T']}T, both={g2_r8['ledger']['both_ways_T']}T, "
          f"peak={g2_r8['ledger']['peak_Q']}Q, hmr_checks={g2_r8['hmr_checked_lanes']}", flush=True)
    g2_r9 = run_g2_gate_verification(9, r2_9_list)
    print(f"VERIFIED Gate G2 (r2=9, Q=876): rows={g2_r9['rows_verified']}, fwd={g2_r9['ledger']['forward_T']}T, "
          f"rev={g2_r9['ledger']['return_T']}T, both={g2_r9['ledger']['both_ways_T']}T, "
          f"peak={g2_r9['ledger']['peak_Q']}Q, hmr_checks={g2_r9['hmr_checked_lanes']}", flush=True)

    g2_captured_hist = {f"r{k[0]}_r2_{k[1]}": int(sum(x.shape[1] for x in v)) for k, v in sorted(g2_captured.items())}
    del g2_captured, r2_8_list, r2_9_list

    # --- E. Exact Width-vs-Budget DP Pricing across Q = 889..1150 ---
    pricing = full_width_pricing(g1_m18["ledger"])
    print("PROJECTED pricing summary:",
          "best_stored_BM=", pricing["best_stored_BM_across_Q889_1150"],
          "g1_Q1056=", pricing["g1_alone_vs_tail_and_R_300_at_Q1056"], flush=True)

    # --- F. Write Deterministic receipt.json and handoff.json ---
    total_hmr_all = (g1_m18["hmr_checked_lanes"] + g1_m17["hmr_checked_lanes"]
                     + g2_r8["hmr_checked_lanes"] + g2_r9["hmr_checked_lanes"])
    sources = {
        "shared.py": digest(ROUND / "shared.py"),
        "core.py": digest(OLD_ROOT / "chair" / "core.py"),
        "lifting.py": digest(OLD_ROOT / "chair" / "lifting.py"),
        "pivot.py": digest(OLD_ROOT / "chair" / "pivot.py"),
        "price.py": digest(OLD_ROOT / "chair" / "price.py"),
        "neon_blocks/check.py": digest(OLD_ROOT / "neon_blocks" / "check.py"),
        "neon_walk/check.py": digest(C1 / "neon_walk" / "check.py"),
    }

    receipt = dict(
        SPDX="Apache-2.0",
        track="neon_parity",
        VERIFIED=dict(
            scope=(
                "Word-level verification of char-2 Cartier eigen-denominator, Cartier ratio cancellation, "
                "exact pole preservation, Graeffe reciprocal singularity audit, and full division-free "
                "Bostan-Mori parity-closed half-size recursion K_BM (forward + history-free inverse E and S) "
                "across ALL 102,400 weighted + 14 historical + 631 directed cases (all 19 cuts m=0..18). "
                "Exact gate-level reversible verification (both ways, value, arbitrary linear phase, clean scratch, "
                "every HMR sign) of two hardest primitives: G1 root Cartier-BM embedding (m=18 peak 1056Q; m=17 peak 1068Q) "
                "and G2 half-size Bostan-Mori parity-closure transition (r2=8 and r2=9, peak 876Q)."
            ),
            check_sha256=digest(Path(__file__)),
            source_sha256=src_sha,
            directed_sha256=dir_sha,
            combined_local_merged_NA_sha256=local_merged_hash.hexdigest(),
            matches_lifting_golden_merged_sha256=True,
            read_only_dependencies=sources,
            cohorts=cohort_results,
            cartier_ratio_linear_ranks={str(k): v for k, v in sorted(cartier_ratio_ranks.items())},
            binary_affine_obstruction_DWQOmega=affine_obstruction,
            gate_G1_root_cartier_bm_m18=g1_m18,
            gate_G1_root_cartier_bm_m17=g1_m17,
            gate_G2_bm_parity_closure_r8=g2_r8,
            gate_G2_bm_parity_closure_r9=g2_r9,
            root_split_r2_histogram=g2_captured_hist,
            total_hmr_checked_lanes=total_hmr_all,
            all_gate_value_phase_scratch_errors=0,
            exclusions=[
                "G1 gate prototype fixes cut m=18 (102,376 local + 282 directed + 64 synthetic) and m=17 (38 local + 35 directed + 64 synthetic) separately; cuts m<=16 (314 directed) are word-verified only.",
                "G2 gate prototype covers normal root splits r2=8 (r=17, d1=9) and r2=9 (r=18, d1=9) plus synthetic edge cases; non-normal root splits (d1 < 9) are word-verified only.",
                "Full coherent recursion control, variable-jump routing, and full right-child gate compilation are not synthesized (word-verified only; priced in PROJECTED).",
            ],
        ),
        PROJECTED=dict(
            width_budget_and_dp=pricing,
            sharp_negative_family=(
                "Characteristic-2 single-section Cartier descent, stored-Omega division-free Bostan-Mori "
                "Half-GCD K_BM, and Graeffe reciprocal conversion F_r^{-1}=(E^{-1}+z^2 Q)/D."
            ),
            verdict=(
                "Negative for this precise parity/Cartier/Bostan-Mori/Graeffe family on Q=889..1150 under the "
                "fixed 300B/290B budgets. Not a universal exclusion of non-parity architectures."
            ),
            front_T=None,
            complete_Q=None,
            new_score_B=None,
            net_saving=None,
            build=False,
        ),
    )

    handoff = dict(
        track="neon_parity",
        input="(D=D1 with D(0)=1 implicit [m words], Q=Q1 [m words], E [2r words]; total 70 words = 840 qubits; r=35-m)",
        output="Word-level full solver K_BM: normalized (u=N2, v=D2) and merged (N, A) with history-free inverse; Gate G1: (D, Q, W=D*e1, Omega); Gate G2: (Cartier(W2), Omega2, R2_hi)",
        compatible_with=[
            "free_width_arch_02/shared.py normal z chart (zero high padding)",
            "free_width_arch_01/chair/lifting.py and align.py 70-word frame",
        ],
        forward_T=None,
        return_T=None,
        peak_Q=None,
        HMR=None,
        scope=(
            "Complete word-level K_BM (0 errors on 102,400 weighted + 14 historical + 631 directed; "
            "unimplemented coherent jump/recursion controls => full-solver quantum T/Q/HMR marked null). "
            "Gate-verified hardest primitives only: G1_m18 (fwd=11088T, rev=8568T, both=19656T, peak=1056Q, HMR_both=4428), "
            "G1_m17 (fwd=11928T, rev=9072T, both=21000T, peak=1068Q, HMR_both=4764), "
            "G2_r8 (fwd=2016T, rev=2016T, both=4032T, peak=876Q, HMR_both=1152), "
            "G2_r9 (fwd=2352T, rev=2352T, both=4704T, peak=876Q, HMR_both=1344)."
        ),
        verified=dict(
            word_cohorts=dict(weighted=102400, historical=14, directed=631, errors=0),
            cartier_theorem_1_and_1B_verified=True,
            bm_recursion_R2_unit_checks=sum(c["bm_R2_unit_checks"] for c in cohort_results.values()),
            binary_affine_rank_DWQOmega=1020,
            gate_G1_m18=g1_m18["ledger"],
            gate_G1_m17=g1_m17["ledger"],
            gate_G2_r8=g2_r8["ledger"],
            gate_G2_r9=g2_r9["ledger"],
            total_hmr_checked_lanes=total_hmr_all,
        ),
        projected=dict(
            g1_alone_Q1056_excess_over_300B_tail_and_R_T=pricing["g1_alone_vs_tail_and_R_300_at_Q1056"]["excess_T"],
            best_stored_BM_Q889_1150=pricing["best_stored_BM_across_Q889_1150"],
            unphysical_word_opt_BM_Q889=pricing["unphysical_word_opt_BM_at_Q889"],
        ),
        missing=[
            "Coherent cut/jump routing and variable-depth recursion control for K_BM",
            "Full gate-level right-child solver without storing Omega (blocked by 1020/1020 affine rank for simultaneous (D,Q,W,Omega))",
            "End-to-end front S<->(D,N), squarefree padding, and S3/K76 integration",
        ],
        net_saving=None,
        build=False,
    )

    # Fix exact scope numbers in handoff dynamically from verified ledgers so there can NEVER be a mismatch!
    handoff["scope"] = (
        f"Complete word-level K_BM (0 errors on 102,400 weighted + 14 historical + 631 directed; "
        f"unimplemented coherent jump/recursion controls => full-solver quantum T/Q/HMR marked null). "
        f"Gate-verified hardest primitives only: "
        f"G1_m18 (fwd={g1_m18['ledger']['forward_T']}T, rev={g1_m18['ledger']['return_T']}T, "
        f"both={g1_m18['ledger']['both_ways_T']}T, peak={g1_m18['ledger']['peak_Q']}Q, HMR_both={g1_m18['ledger']['HMR_both']}), "
        f"G1_m17 (fwd={g1_m17['ledger']['forward_T']}T, rev={g1_m17['ledger']['return_T']}T, "
        f"both={g1_m17['ledger']['both_ways_T']}T, peak={g1_m17['ledger']['peak_Q']}Q, HMR_both={g1_m17['ledger']['HMR_both']}), "
        f"G2_r8 (fwd={g2_r8['ledger']['forward_T']}T, rev={g2_r8['ledger']['return_T']}T, "
        f"both={g2_r8['ledger']['both_ways_T']}T, peak={g2_r8['ledger']['peak_Q']}Q, HMR_both={g2_r8['ledger']['HMR_both']}), "
        f"G2_r9 (fwd={g2_r9['ledger']['forward_T']}T, rev={g2_r9['ledger']['return_T']}T, "
        f"both={g2_r9['ledger']['both_ways_T']}T, peak={g2_r9['ledger']['peak_Q']}Q, HMR_both={g2_r9['ledger']['HMR_both']})."
    )

    rec_txt = json.dumps(receipt, sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    han_txt = json.dumps(handoff, sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    (HERE / "receipt.json").write_text(rec_txt, encoding="utf-8", newline="\n")
    (HERE / "handoff.json").write_text(han_txt, encoding="utf-8", newline="\n")
    print(f"WROTE receipt.json sha={digest(HERE / 'receipt.json')}", flush=True)
    print(f"WROTE handoff.json sha={digest(HERE / 'handoff.json')}", flush=True)


if __name__ == "__main__":
    main()
