# SPDX-License-Identifier: Apache-2.0
"""Lazy-prefix fractional-transformation divide-and-conquer tree for the DQI RS right child.

Independent research track `neon_tree`:
  1. Exact word-level verification of recursive fractional-transformation composition with lazy
     prefix action (ZERO full F_r materialized; at most 3 simultaneous F-like words across all
     102,400 weighted + 14 historical syndromes) and exact history-free inverse restoring E and S.
  2. Exact binary affine-rank obstructions on simultaneous join states (2,398 full-weight rows).
  3. Exact reversible gate-level circuits (ExactGateSim / TestSim, both directions, external phase
     witness, clean scratch, every HMR sign individually verified on ALL 102,400 weighted +
     14 historical + 631 directed cases + synthetic boundary witnesses):
       - G1_leaf2_lazy_lft: exact r_loc=2 lazy-prefix step with D1-cancellation and coherent
         singular E_0=0 bypass (peak Q=883 <= 889, 100% coverage).
       - G2_jet_merged_Dprime: subfield-jet merged short-product projection D' = D*D_L + z^2*Q*N_L
         mod z^L (L=4 HMR-erased at Q=876, L=6 unitary at Q=840 & HMR-erased at Q=888).
       - G3_dirty_DL_wrap: zero-ancilla (Q=840) in-place residual wrap Y <- T4*Y ^ T2*E_A ^ T3*E_B
         using borrowed dirty D_L (a=4, 2b=8).
  4. Exact cost/lifetime DP models (NO M1 free access) with single-cheat ablations, comparing
     18+17 against all alternative root splits m in 1..34 across all widths Q in 889..1150.

Read-only imports from ../shared.py and ../../free_width_arch_01 (Apache-2.0, retaining upstream
source76 credits: Syed Asad Ali / Matt Liston / Arena).
Sole main; run strictly via:
    python -I -B ../guard.py check.py
"""
from collections import Counter
from functools import cache
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
import numpy as np

assert __debug__ and sys.flags.isolated and sys.dont_write_bytecode
assert os.environ.get("CUDA_VISIBLE_DEVICES") == ""

HERE = Path(__file__).resolve().parent
ROUND = HERE.parent
sys.path.insert(0, str(ROUND))
import shared as sh

from core import (M, mul, I, S, sq, prod, plus, degree, pop, sha, digest,
                  read, batches, limits, score, COST, S3, R0, cert)
from lifting import convergents, rational, resize, series
from direct import divide_one
from cross import member, front
from price import merge as price_merge, tri as price_tri, refresh as price_refresh
from pivot import TestSim, bitpack, inv_into, xorprod, payprod, zero, g
from chart import triangular as chart_tri, cross as chart_cross, pack as chart_pack, equal as chart_equal

nb = member("neon_blocks")
nd = member("neon_dual")

T_START = time.monotonic()


def eq(a, b, msg=""):
    assert np.array_equal(a, b), (msg, a.shape, b.shape)


def shift_z(a, k):
    if k <= 0:
        return a
    return np.vstack([np.zeros((k, a.shape[1]), np.int32), a])


def trunc(a, n):
    return a[:min(len(a), n)]


def poly_mul_mod(a, b, n):
    if n <= 0 or len(a) == 0 or len(b) == 0:
        w = a.shape[1] if len(a) else (b.shape[1] if len(b) else 0)
        return np.zeros((max(0, n), w), np.int32)
    a = a[:min(len(a), n)]; b = b[:min(len(b), n)]
    w = a.shape[1]
    out = np.zeros((n, w), np.int32)
    la, lb = len(a), len(b)
    if la <= lb:
        for i in range(la):
            hi = min(lb, n - i)
            if hi > 0:
                out[i:i + hi] ^= mul(a[i], b[:hi])
    else:
        for j in range(lb):
            hi = min(la, n - j)
            if hi > 0:
                out[j:j + hi] ^= mul(b[j], a[:hi])
    return out


# ---------------------------------------------------------------------------
# 1. Word-level recursive lazy-prefix LFT solver (ZERO full F_r materialized)
# ---------------------------------------------------------------------------
def lazy_lft_solve(D, Q, E, r, stats, base_r=1, check_invariants=False):
    """Solve (D*v + z^2*Q*u)*E = u mod z^(2r) directly from live (D, Q, E).

    Never forms full F_r = D*E/(1+z^2*Q*E) mod z^(2r). Propagates only truncated projections
    Dh = D mod z^(2r) and Qh = Q mod z^(2r-2) and preserves exact determinant constraints at joins.
    """
    w = E.shape[1]
    assert len(E) == 2 * r and (D[0] == 1).all()
    if r == 0:
        return (np.zeros((0, w), np.int32), np.ones((1, w), np.int32),
                np.zeros((0, w), np.int32), np.zeros((0, w), np.int32),
                np.zeros(w, np.int32))

    Dh = trunc(D, 2 * r)
    Qh = trunc(Q, max(0, 2 * r - 2))

    if r == 1:
        stats["max_F_words_simultaneous"] = max(stats["max_F_words_simultaneous"], 1)
        stats["leaf_calls"] += w
        e0 = E[0]
        f1 = E[1] ^ (mul(Dh[1], e0) if len(Dh) > 1 else 0)
        nz = e0 != 0
        N2 = np.where(nz, e0, 0)[None, :]
        D2 = np.ones((2, w), np.int32)
        D2[1] = np.where(nz, mul(f1, I[e0]), 0)
        Q2 = np.where(nz, I[e0], 0)[None, :]
        P2 = np.zeros((0, w), np.int32)
        return N2, D2, P2, Q2, nz.astype(np.int32)

    if base_r == 2 and r == 2:
        stats["leaf2_calls"] += w
        e0 = E[0]
        nz = e0 != 0
        N2 = np.zeros((2, w), np.int32)
        D2 = np.zeros((3, w), np.int32); D2[0] = 1
        Q2 = np.zeros((2, w), np.int32)
        P2 = np.zeros((1, w), np.int32)
        k_arr = np.zeros(w, np.int32)
        if nz.any():
            stats["max_F_words_simultaneous"] = max(stats["max_F_words_simultaneous"], 2)
            sl = slice(None) if nz.all() else nz
            z0 = np.zeros_like(E[0, sl])
            d1 = Dh[1, sl] if len(Dh) > 1 else z0
            d2 = Dh[2, sl] if len(Dh) > 2 else z0
            d3 = Dh[3, sl] if len(Dh) > 3 else z0
            q0 = Qh[0, sl] if len(Qh) > 0 else z0
            q1 = Qh[1, sl] if len(Qh) > 1 else z0
            e0s, e1s, e2s, e3s = E[0, sl], E[1, sl], E[2, sl], E[3, sl]
            ie0 = I[e0s]
            alpha = mul(e1s, ie0) ^ d1
            dp1 = d1 ^ alpha
            dp2 = d2 ^ mul(d1, alpha) ^ mul(q0, e0s)
            dp3 = d3 ^ mul(d2, alpha) ^ mul(q1, e0s)
            en0 = e2s ^ mul(dp1, e1s) ^ mul(dp2, e0s)
            en1 = e3s ^ mul(dp1, e2s) ^ mul(dp2, e1s) ^ mul(dp3, e0s)
            # Exact D1-cancellation at b=1: zero 1/D division, zero Q'!
            fr0 = en0
            fr1 = en1 ^ mul(alpha, en0)
            nz2 = fr0 != 0
            beta = np.where(nz2, mul(fr1, I[fr0]), 0)
            D2[1, sl] = alpha ^ beta
            D2[2, sl] = np.where(nz2, mul(alpha, beta) ^ mul(ie0, fr0), 0)
            N2[0, sl] = e0s
            N2[1, sl] = np.where(nz2, mul(e0s, beta), 0)
            ifr0 = np.where(nz2, I[fr0], 0)
            Q2[0, sl] = np.where(nz2, ifr0, ie0)
            Q2[1, sl] = np.where(nz2, mul(alpha, ifr0), 0)
            P2[0, sl] = np.where(nz2, mul(e0s, ifr0), 0)
            k_arr[sl] = np.where(nz2, 2, 1)
        if (~nz).any():
            # e0==0 => z^2*Q*E^2 = O(z^4), so F mod z^4 == D*E mod z^4 (linear, zero Mobius!)
            sl = ~nz
            stats["max_F_words_simultaneous"] = max(stats["max_F_words_simultaneous"], 3)
            stats["zero_e0_leaf2"] += pop(sl)
            F4 = poly_mul_mod(Dh[:, sl], E[:, sl], 4)
            for sub, n, d, p1, q1 in convergents(F4, 2):
                idx = np.flatnonzero(sl)[sub]
                k = len(n)
                N2[:k, idx] = n; D2[:k + 1, idx] = d
                if k:
                    Q2[:k, idx] = q1
                    if k > 1:
                        P2[:k - 1, idx] = p1
                k_arr[idx] = k
        return N2, D2, P2, Q2, k_arr

    a_max = (r + 1) // 2
    NL_pad, DL_pad, PL_pad, QL_pad, a_arr = lazy_lft_solve(
        Dh[:2 * a_max], Qh[:max(0, 2 * a_max - 2)], E[:2 * a_max], a_max, stats, base_r, check_invariants
    )

    N2 = np.zeros((r, w), np.int32)
    D2 = np.zeros((r + 1, w), np.int32); D2[0] = 1
    Q2 = np.zeros((r, w), np.int32)
    P2 = np.zeros((max(0, r - 1), w), np.int32)
    k_arr = np.zeros(w, np.int32)

    for a_val in np.unique(a_arr):
        a = int(a_val)
        ix = a_arr == a_val
        sl = slice(None) if ix.all() else ix
        ids_a = np.flatnonzero(ix)
        Dh_s = Dh[:, sl]; Qh_s = Qh[:, sl]; E_s = E[:, sl]

        if a == 0:
            is_zero = ~E_s.any(axis=0)
            if is_zero.any():
                stats["zero_subchild"] += pop(is_zero)
            if (~is_zero).any():
                nz_idx = ids_a[~is_zero]
                E_nz = E_s[:, ~is_zero]; Dh_nz = Dh_s[:, ~is_zero]
                ords = np.argmax(E_nz != 0, axis=0)
                for t_val in np.unique(ords):
                    t = int(t_val)
                    t_mask = ords == t_val
                    t_ids = nz_idx[t_mask]
                    k_jump = t + 1
                    if k_jump > r:
                        continue
                    stats["long_jump_crossings"] += len(t_ids)
                    stats["max_F_words_simultaneous"] = max(stats["max_F_words_simultaneous"], k_jump + 1)
                    # Theorem: ord_z(E)=t >= 1 => z^2*Q*E^2 = O(z^(2*k_jump)), so F mod z^(2*k_jump) = D*E!
                    Fj = poly_mul_mod(Dh_nz[:, t_mask], E_nz[:, t_mask], 2 * k_jump)
                    for sub, nL, dL, pL, qL in convergents(Fj, k_jump):
                        assert len(nL) == k_jump
                        c_ids = t_ids[sub]
                        b = r - k_jump
                        if b == 0:
                            N2[:k_jump, c_ids] = nL; D2[:k_jump + 1, c_ids] = dL
                            Q2[:k_jump, c_ids] = qL
                            if k_jump > 1:
                                P2[:k_jump - 1, c_ids] = pL
                            k_arr[c_ids] = k_jump
                            continue
                        Dh_c = Dh[:, c_ids]; Qh_c = Qh[:, c_ids]; E_c = E[:, c_ids]
                        Dp = plus(poly_mul_mod(Dh_c, dL, 2 * r), shift_z(poly_mul_mod(Qh_c, nL, 2 * r - 2), 2))
                        Qp = plus(poly_mul_mod(Dh_c, qL, max(0, 2 * b - 2)),
                                  shift_z(poly_mul_mod(Qh_c, pL, max(0, 2 * b - 4)), 2)) if b > 1 else np.zeros((0, len(c_ids)), np.int32)
                        E_num = poly_mul_mod(Dp, E_c, 2 * r)[2 * k_jump:]
                        E_prime = series(E_num, Dh_c, 2 * b)
                        NR, DR, PR, QR, b_arr = lazy_lft_solve(Dp[:2 * b], Qp, E_prime, b, stats, base_r, check_invariants)
                        for bv in np.unique(b_arr):
                            bk = int(bv); bix = b_arr == bv; f_ids = c_ids[bix]
                            bsl = slice(None) if bix.all() else bix
                            k_tot = k_jump + bk
                            dR = DR[:bk + 1, bsl]; nR = NR[:bk, bsl]
                            d_m = plus(prod(dL[:, bsl], dR), shift_z(prod(qL[:, bsl], nR), 2))
                            n_m = plus(prod(nL[:, bsl], dR), shift_z(prod(pL[:, bsl], nR), 2)) if k_jump > 1 else prod(nL[:, bsl], dR)
                            N2[:k_tot, f_ids] = resize(n_m, k_tot); D2[:k_tot + 1, f_ids] = resize(d_m, k_tot + 1)
                            if bk > 0:
                                qR = QR[:bk, bsl]; pR = PR[:max(0, bk - 1), bsl]
                                q_m = plus(prod(dL[:, bsl], qR), shift_z(prod(qL[:, bsl], pR), 2)) if bk > 1 else prod(dL[:, bsl], qR)
                                p_m = plus(prod(nL[:, bsl], qR), shift_z(prod(pL[:, bsl], pR), 2)) if (k_jump > 1 and bk > 1) else prod(nL[:, bsl], qR)
                                Q2[:k_tot, f_ids] = resize(q_m, k_tot); P2[:k_tot - 1, f_ids] = resize(p_m, k_tot - 1)
                            else:
                                Q2[:k_jump, f_ids] = qL[:, bsl]
                                if k_jump > 1:
                                    P2[:k_jump - 1, f_ids] = pL[:, bsl]
                            k_arr[f_ids] = k_tot
            continue

        b = r - a
        dL = DL_pad[:a + 1, sl]; nL = NL_pad[:a, sl]
        qL = QL_pad[:a, sl]; pL = PL_pad[:max(0, a - 1), sl]
        stats["normal_joins"] += len(ids_a)

        if check_invariants:
            detL = plus(prod(dL, pL), prod(nL, qL)) if a > 1 else prod(nL, qL)
            detL = resize(detL, max(2 * a - 1, len(detL)))
            detL[2 * a - 2] ^= 1
            assert not detL.any(), "M_L determinant failed"

        Dp = plus(poly_mul_mod(Dh_s, dL, 2 * r), shift_z(poly_mul_mod(Qh_s, nL, 2 * r - 2), 2))
        if b > 1:
            Qp = plus(poly_mul_mod(Dh_s, qL, 2 * b - 2),
                      shift_z(poly_mul_mod(Qh_s, pL, max(0, 2 * b - 4)), 2) if a > 1 else np.zeros((2 * b - 2, len(ids_a)), np.int32))
        else:
            Qp = np.zeros((0, len(ids_a)), np.int32)

        DpE = poly_mul_mod(Dp, E_s, 2 * r)
        if check_invariants:
            eq(DpE[:2 * a], resize(nL, 2 * a), "D'*E == nL mod z^(2a)")
        E_num = DpE[2 * a:]
        E_prime = series(E_num, Dh_s, 2 * b)

        if check_invariants:
            Qp_full = plus(poly_mul_mod(Dh_s, qL, 2 * r - 2),
                           shift_z(poly_mul_mod(Qh_s, pL, max(0, 2 * r - 4)), 2) if a > 1 else np.zeros((2 * r - 2, len(ids_a)), np.int32))
            C_den = poly_mul_mod(Qp_full, E_s, 2 * r - 2)[2 * a - 2:]
            lhs_det = plus(poly_mul_mod(Dp, C_den, 2 * b), shift_z(poly_mul_mod(Qp_full, E_num, max(0, 2 * b - 2)), 2))
            eq(lhs_det, resize(Dh_s, 2 * b), "Join determinant D'*C_den + z^2*Q'*E_num == D")
            C_prime = series(C_den, Dh_s, 2 * b)
            lhs_can = plus(poly_mul_mod(Dp, C_prime, 2 * b), shift_z(poly_mul_mod(Qp_full, E_prime, max(0, 2 * b - 2)), 2))
            one_b = np.zeros_like(lhs_can); one_b[0] = 1
            eq(lhs_can, one_b, "Canonical determinant D'*C' + z^2*Q'*E' == 1")
            E_lo_rec = series(nL, Dp, 2 * a)
            eq(E_lo_rec, E_s[:2 * a], "E_lo == N_L / D' mod z^(2a)")
            E_A = E_lo_rec[:a]; E_B = E_lo_rec[a:]
            assert not poly_mul_mod(Dp, E_lo_rec, 2 * a)[a:].any(), "E_B recurrence"
            T4_Ehi = poly_mul_mod(Dp, E_s[2 * a:], 2 * b)
            wrap_A = poly_mul_mod(Dp, E_A, 2 * r)[2 * a:]
            wrap_B = poly_mul_mod(Dp, shift_z(E_B, a), 2 * r)[2 * a:]
            eq(T4_Ehi ^ wrap_A ^ wrap_B, E_num, "Block wrap decomposition")

        NR, DR, PR, QR, b_arr = lazy_lft_solve(Dp[:2 * b], Qp, E_prime, b, stats, base_r, check_invariants)
        for bv in np.unique(b_arr):
            bk = int(bv); bix = b_arr == bv; f_ids = ids_a[bix]
            bsl = slice(None) if bix.all() else bix
            k_tot = a + bk
            dR = DR[:bk + 1, bsl]; nR = NR[:bk, bsl]
            d_m = plus(prod(dL[:, bsl], dR), shift_z(prod(qL[:, bsl], nR), 2))
            n_m = plus(prod(nL[:, bsl], dR), shift_z(prod(pL[:, bsl], nR), 2)) if a > 1 else prod(nL[:, bsl], dR)
            N2[:k_tot, f_ids] = resize(n_m, k_tot); D2[:k_tot + 1, f_ids] = resize(d_m, k_tot + 1)
            if bk > 0:
                qR = QR[:bk, bsl]; pR = PR[:max(0, bk - 1), bsl]
                q_m = plus(prod(dL[:, bsl], qR), shift_z(prod(qL[:, bsl], pR), 2)) if bk > 1 else prod(dL[:, bsl], qR)
                p_m = plus(prod(nL[:, bsl], qR), shift_z(prod(pL[:, bsl], pR), 2)) if (a > 1 and bk > 1) else prod(nL[:, bsl], qR)
                Q2[:k_tot, f_ids] = resize(q_m, k_tot); P2[:k_tot - 1, f_ids] = resize(p_m, k_tot - 1)
            else:
                Q2[:a, f_ids] = qL[:, bsl]
                if a > 1:
                    P2[:a - 1, f_ids] = pL[:, bsl]
            k_arr[f_ids] = k_tot

    return N2, D2, P2, Q2, k_arr


def verify_word_cohorts():
    """Verify BOTH base_r=1 and base_r=2 on ALL 102,400 weighted + 14 historical + 631 directed in one pass."""
    src = sh.source()
    directed = sh.directed()
    s1_loc = Counter(max_F_words_simultaneous=0)
    s2_loc = Counter(max_F_words_simultaneous=0)
    s1_dir = Counter(max_F_words_simultaneous=0)
    s2_dir = Counter(max_F_words_simultaneous=0)
    cuts_loc = Counter(); cuts_dir = Counter()
    h_u = hashlib.sha256(); h_v = hashlib.sha256(); h_dn = hashlib.sha256()

    for bi, b in sh.batches(src, 4096):
        s = b.T.astype(np.int32)
        N_all = np.zeros((35, s.shape[1]), np.int32)
        D_all = np.zeros((36, s.shape[1]), np.int32)
        U_all = np.zeros((18, s.shape[1]), np.int32)
        V_all = np.zeros((19, s.shape[1]), np.int32)
        chk = (bi == 0) or (bi >= 102400)
        for ids, N1, D1, P1, Q1, E in sh.packets(s):
            m = len(Q1); r = 35 - m
            cuts_loc[m] += len(ids)
            u1, v1, _, _, _ = lazy_lft_solve(D1, Q1, E, r, s1_loc, base_r=1, check_invariants=chk)
            u2, v2, _, _, _ = lazy_lft_solve(D1, Q1, E, r, s2_loc, base_r=2, check_invariants=chk)
            eq(u1, u2, "base_r1 vs base_r2 u"); eq(v1, v2, "base_r1 vs base_r2 v")
            u_ref, v_ref = sh.right_reference(D1, Q1, E)
            eq(u1, u_ref, "u vs ref"); eq(v1, v_ref, "v vs ref")
            # History-free inverse restoring E WITHOUT forming F_r: E = u / (D1*v + z^2*Q1*u) mod z^(2r)
            A = plus(prod(D1, v1), shift_z(prod(Q1, u1), 2)) if m else v1
            eq(series(u1, A, 2 * r), E, "history-free E inverse")
            N_tot = plus(prod(N1, v1), shift_z(prod(P1, u1), 2)) if m > 1 else (prod(N1, v1) if m == 1 else u1)
            N_tot = resize(N_tot, 35); A_tot = resize(A, 36)
            N_all[:, ids] = N_tot; D_all[:, ids] = A_tot
            U_all[:r, ids] = u1; V_all[:r + 1, ids] = v1
            eq(series(N_tot, A_tot, 70), s[:, ids], "70-moment inverse")
        n_w, d_w = sh.whole_reference(s)
        eq(N_all, n_w); eq(D_all, d_w)
        h_u.update(U_all.T.astype("<u2").tobytes())
        h_v.update(V_all.T.astype("<u2").tobytes())
        h_dn.update(np.vstack([N_all, D_all[1:]]).T.astype("<u2").tobytes())

    s_dir = directed.T.astype(np.int32)
    for ids, N1, D1, P1, Q1, E in sh.packets(s_dir):
        m = len(Q1); r = 35 - m
        cuts_dir[m] += len(ids)
        u1, v1, _, _, _ = lazy_lft_solve(D1, Q1, E, r, s1_dir, base_r=1, check_invariants=True)
        u2, v2, _, _, _ = lazy_lft_solve(D1, Q1, E, r, s2_dir, base_r=2, check_invariants=True)
        eq(u1, u2, "dir base_r1 vs base_r2 u"); eq(v1, v2, "dir base_r1 vs base_r2 v")
        u_ref, v_ref = sh.right_reference(D1, Q1, E)
        eq(u1, u_ref, "dir u"); eq(v1, v_ref, "dir v")
        A = plus(prod(D1, v1), shift_z(prod(Q1, u1), 2)) if m else v1
        eq(series(u1, A, 2 * r), E, "dir E inverse")
        N_tot = plus(prod(N1, v1), shift_z(prod(P1, u1), 2)) if m > 1 else (prod(N1, v1) if m == 1 else u1)
        eq(series(resize(N_tot, 35), resize(A, 36), 70), s_dir[:, ids], "dir 70-moment inverse")

    out = dict(
        weighted_rows=102400, historical_rows=14, directed_rows=631,
        local_cuts={str(k): int(v) for k, v in sorted(cuts_loc.items())},
        directed_cuts={str(k): int(v) for k, v in sorted(cuts_dir.items())},
        base_r1_local={k: int(v) for k, v in sorted(s1_loc.items())},
        base_r2_local={k: int(v) for k, v in sorted(s2_loc.items())},
        base_r1_directed={k: int(v) for k, v in sorted(s1_dir.items())},
        base_r2_directed={k: int(v) for k, v in sorted(s2_dir.items())},
        U_sha256=h_u.hexdigest(), V_sha256=h_v.hexdigest(), DN_sha256=h_dn.hexdigest(),
        errors=0,
    )
    print(f"[{time.monotonic()-T_START:.2f}s] VERIFIED word tree (102414 + 631):", out["base_r1_local"], out["base_r2_local"], flush=True)
    return out


# ---------------------------------------------------------------------------
# 2. Exact binary affine-rank obstructions at join (m=18, a=9, b=8)
# ---------------------------------------------------------------------------
def affine_rank_obstructions():
    src = sh.source()[100000:102400].T.astype(np.int32)
    rows_A, rows_B, rows_C, rows_D, rows_E = [], [], [], [], []
    n_used = 0
    for ids, N1, D1, P1, Q1, E in sh.packets(src):
        if len(Q1) != 18:
            continue
        NL, DL, PL, QL, a_arr = lazy_lft_solve(D1, Q1, E[:18], 9, Counter(max_F_words_simultaneous=0), base_r=2)
        ok = a_arr == 9
        if not ok.any():
            continue
        D1s, Q1s, Es = D1[:, ok], Q1[:, ok], E[:, ok]
        DLs, NLs, PLs, QLs = DL[:, ok], NL[:, ok], PL[:, ok], QL[:, ok]
        Dp = plus(prod(D1s, DLs), shift_z(prod(Q1s, NLs), 2))
        Qp = plus(prod(D1s, QLs), shift_z(prod(Q1s, PLs), 2))
        n_used += pop(ok)
        rows_A.append(np.vstack([D1s[1:], Q1s, DLs[1:], NLs, Es[:18], Es[18:]]).T.astype("<u2"))
        rows_B.append(np.vstack([D1s[1:], Q1s, Dp[1:], Qp, Es[18:]]).T.astype("<u2"))
        rows_C.append(np.vstack([D1s[1:], Dp[1:], Es[:18], Es[18:]]).T.astype("<u2"))
        rows_D.append(np.vstack([Dp[1:], DLs[1:], NLs, Es[9:18], Es[18:]]).T.astype("<u2"))
        rows_E.append(np.vstack([D1s[1:], Q1s, Dp[1:16], Qp[:14], DLs[1:], NLs, Es[18:]]).T.astype("<u2"))

    def bin_rank(blocks):
        mat = np.vstack(blocks)
        base = int.from_bytes(mat[0].tobytes(), "little")
        piv = {}
        for row in mat[1:]:
            v = int.from_bytes(row.tobytes(), "little") ^ base
            while v:
                lead = v.bit_length()
                if lead not in piv:
                    piv[lead] = v
                    break
                v ^= piv[lead]
        return dict(rows=int(len(mat)), words=int(mat.shape[1]), max_bits=int(12 * mat.shape[1]),
                    binary_affine_rank=int(len(piv)), deficit_vs_889=int(len(piv) - 889),
                    deficit_vs_960=int(len(piv) - 960), deficit_vs_1150=int(len(piv) - 1150))

    assert n_used >= 2048
    out = dict(
        source_slice="S.npy[100000:102400] (full weight k=35, m=18, a=9, b=8)",
        rows_m18_a9=int(n_used),
        S0_plus_Elo_88w=bin_rank(rows_A),
        D_Q_Dp_Qp_Ehi_106w=bin_rank(rows_B),
        D_Dp_Elo_Ehi_79w=bin_rank(rows_C),
        Smid_with_EB_no_U_70w=bin_rank(rows_D),
        T_proj_depth1_live_99w=bin_rank(rows_E),
    )
    print(f"[{time.monotonic()-T_START:.2f}s] VERIFIED affine ranks (n={n_used}):",
          {k: v["binary_affine_rank"] for k, v in out.items() if isinstance(v, dict)}, flush=True)
    return out


# ---------------------------------------------------------------------------
# 3. Exact Reversible Gate Circuits (ExactGateSim / TestSim, both directions,
#    external phase witness, clean scratch, every HMR sign checked!)
# ---------------------------------------------------------------------------
def _cswap_words(sim, ctrl, a, b):
    for qa, qb in zip(a, b, strict=True):
        sim.cx(qa, qb)
        sim.ccx(ctrl, qb, qa)
        sim.cx(qa, qb)


def _ccopy_word(sim, ctrl, src, dst):
    for qs, qd in zip(src, dst, strict=True):
        sim.ccx(ctrl, qs, qd)


def gate_G1_leaf2_lazy_lft(sim, D1, D2, D3, Q0, Q1, E0, E1, E2, E3, reverse=False):
    """Exact reversible r_loc=2 lazy-prefix fractional step with D1-cancellation and E0=0 guard.

    Read-only: D1, D2, D3, Q0, Q1 (5 words).
    In-place data: (E0, E1, E2, E3) <-> (E0, alpha, fr0, fr1) when E0!=0, or identity when E0==0.
    Peak auxiliary bits = 43 (Q = 840 + 43 = 883 <= 889). Zero full F4 materialized, zero 1/D div.
    """
    z = sim.alloc(1)
    zero(sim, E0, z)
    if not reverse:
        sim.cx(z, E0[0])
        inv, free_inv = inv_into(sim, E0)
        dp1 = sim.alloc(12)  # peak aux = 1 + 30 + 12 = 43 bits!
        xorprod(sim, E1, inv, dp1)
        free_inv()
        sim.cx(z, E0[0])
        # When z==1 (E0==0), inv==1 so dp1==E1; cancel it so dp1 == (1^z)*(E1/E0)
        _ccopy_word(sim, z, E1, dp1)
        sim.x(z)  # z now holds not_z = 1^z
        # Temporarily hold alpha_m = dp1 ^ not_z*D1 in dp1 to form dp2, dp3
        _ccopy_word(sim, z, D1, dp1)
        dp2 = sim.alloc(12); dp3 = sim.alloc(12)  # aux = 1 + 36 = 37 bits
        _ccopy_word(sim, z, D2, dp2)
        xorprod(sim, D1, dp1, dp2)
        xorprod(sim, Q0, E0, dp2)
        _ccopy_word(sim, z, D3, dp3)
        xorprod(sim, D2, dp1, dp3)
        xorprod(sim, Q1, E0, dp3)
        # Restore dp1 = (1^z)*(E1/E0)
        _ccopy_word(sim, z, D1, dp1)
        # Update E3 first (reads E2, E1, E0), then E2 (reads E1, E0)
        xorprod(sim, dp1, E2, E3)
        xorprod(sim, dp2, E1, E3)
        xorprod(sim, dp3, E0, E3)
        xorprod(sim, dp1, E1, E2)
        xorprod(sim, dp2, E0, E2)
        # Apply exact D1-cancellation: E3 ^= alpha_m * E2
        _ccopy_word(sim, z, D1, dp1)
        xorprod(sim, dp1, E2, E3)
        # 0-T HMR erasure of dp3 and dp2 (while dp1 holds alpha_m and z holds not_z)
        m3 = sim.hmr(dp3)
        for a, m in zip(D3, m3):
            sim.pay_cz(m, z, a)
        payprod(sim, D2, dp1, m3)
        payprod(sim, Q1, E0, m3)
        sim.settle(m3)
        m2 = sim.hmr(dp2)
        for a, m in zip(D2, m2):
            sim.pay_cz(m, z, a)
        payprod(sim, D1, dp1, m2)
        payprod(sim, Q0, E0, m2)
        sim.settle(m2)
        # Convert dp1 back to (1^z)*(E1/E0), cswap with E1, HMR-erase old E1 via E0*E1_new
        _ccopy_word(sim, z, D1, dp1)
        _cswap_words(sim, z, dp1, E1)
        m1 = sim.hmr(dp1)
        payprod(sim, E0, E1, m1)
        sim.settle(m1)
        # Finally convert E1 from (E1/E0) to alpha = E1/E0 ^ D1 when not_z==1
        _ccopy_word(sim, z, D1, E1)
        sim.x(z)
    else:
        sim.x(z)  # not_z
        # Convert E1 from alpha to (E1_orig/E0) when not_z==1
        _ccopy_word(sim, z, D1, E1)
        dp1 = sim.alloc(12)
        # Compute E0 * E1 (= E1_orig when not_z==1, 0 when not_z==0), cswap to restore E1_orig!
        xorprod(sim, E0, E1, dp1)
        _cswap_words(sim, z, dp1, E1)
        # Now E1 == E1_orig and dp1 == (1^z)*(E1_orig/E0)!
        _ccopy_word(sim, z, D1, dp1)  # alpha_m
        # Undo D1-cancellation on E3
        xorprod(sim, dp1, E2, E3)
        # Recompute dp2, dp3
        dp2 = sim.alloc(12); dp3 = sim.alloc(12)
        _ccopy_word(sim, z, D2, dp2)
        xorprod(sim, D1, dp1, dp2)
        xorprod(sim, Q0, E0, dp2)
        _ccopy_word(sim, z, D3, dp3)
        xorprod(sim, D2, dp1, dp3)
        xorprod(sim, Q1, E0, dp3)
        # Convert dp1 back to (1^z)*(E1_orig/E0) and undo E2 then E3
        _ccopy_word(sim, z, D1, dp1)
        xorprod(sim, dp2, E0, E2)
        xorprod(sim, dp1, E1, E2)
        xorprod(sim, dp3, E0, E3)
        xorprod(sim, dp2, E1, E3)
        xorprod(sim, dp1, E2, E3)
        # 0-T HMR erase dp3 and dp2
        _ccopy_word(sim, z, D1, dp1)  # alpha_m
        m3 = sim.hmr(dp3)
        for a, m in zip(D3, m3):
            sim.pay_cz(m, z, a)
        payprod(sim, D2, dp1, m3)
        payprod(sim, Q1, E0, m3)
        sim.settle(m3)
        m2 = sim.hmr(dp2)
        for a, m in zip(D2, m2):
            sim.pay_cz(m, z, a)
        payprod(sim, D1, dp1, m2)
        payprod(sim, Q0, E0, m2)
        sim.settle(m2)
        _ccopy_word(sim, z, D1, dp1)  # dp1 == (1^z)*(E1_orig/E0)
        sim.x(z)  # restore z_orig = [E0==0]
        # 0-T HMR erase dp1 == E1_orig * inv ^ z_orig * E1_orig
        sim.cx(z, E0[0])
        inv, free_inv = inv_into(sim, E0)  # peak aux = 1 + 12 + 30 = 43 bits!
        m1 = sim.hmr(dp1)
        payprod(sim, E1, inv, m1)
        for a, m in zip(E1, m1):
            sim.pay_cz(m, z, a)
        sim.settle(m1)
        free_inv()
        sim.cx(z, E0[0])
    zero(sim, E0, z)
    sim.release(z)
    sim.check_clean()


def _ref_G1(arr):
    """Word reference for G1_leaf2_lazy_lft on 9-row input [D1,D2,D3,Q0,Q1,E0,E1,E2,E3]."""
    d1, d2, d3, q0, q1, e0, e1, e2, e3 = arr
    nz = e0 != 0
    ie0 = np.where(nz, I[e0], 0)
    dp1 = np.where(nz, mul(e1, ie0), 0)
    alpha = np.where(nz, dp1 ^ d1, 0)
    dp2 = np.where(nz, d2 ^ mul(d1, alpha) ^ mul(q0, e0), 0)
    dp3 = np.where(nz, d3 ^ mul(d2, alpha) ^ mul(q1, e0), 0)
    en0 = e2 ^ mul(dp1, e1) ^ mul(dp2, e0)
    en1 = e3 ^ mul(dp1, e2) ^ mul(dp2, e1) ^ mul(dp3, e0)
    fr1 = en1 ^ mul(alpha, en0)
    out_e1 = np.where(nz, alpha, e1)
    return np.vstack([d1, d2, d3, q0, q1, e0, out_e1, en0, fr1])


def gate_G2_jet_merged_Dprime(sim, D_tail, DL_tail, Q_head, NL_head, OUT, plan, hmr_erase=False):
    """Merged short-product projection D'_{2..L-1} = D_{2..L-1} ^ DL_{2..L-1} ^ (D_tail*DL_tail + Q_head*NL_head) mod z^d.

    OUT has length d = L-2 (clean if hmr_erase else dirty target). Uses 0 extra ancillas beyond OUT.
    """
    if not hmr_erase:
        # Linear terms D[1..d-1] and DL[1..d-1] (0 T Clifford CX)
        for src_w, dst_w in zip(D_tail[1:], OUT[:-1]):
            for a, b in zip(src_w, dst_w):
                sim.cx(a, b)
        for src_w, dst_w in zip(DL_tail[1:], OUT[:-1]):
            for a, b in zip(src_w, dst_w):
                sim.cx(a, b)
        nd.apply_jet_short_mul(sim, D_tail, DL_tail, OUT, plan)
        nd.apply_jet_short_mul(sim, Q_head, NL_head, OUT, plan)
    else:
        # Erase OUT via 0-T HMR after uncomputing linear CX terms
        for src_w, dst_w in zip(DL_tail[1:], OUT[:-1]):
            for a, b in zip(src_w, dst_w):
                sim.cx(a, b)
        for src_w, dst_w in zip(D_tail[1:], OUT[:-1]):
            for a, b in zip(src_w, dst_w):
                sim.cx(a, b)
        mids = [m for w in OUT for m in sim.hmr(w)]
        nd.pay_jet_short_hmr(sim, Q_head, NL_head, mids, plan)
        nd.pay_jet_short_hmr(sim, D_tail, DL_tail, mids, plan)
        sim.settle(mids)
        sim.check_clean()


def gate_G3_dirty_DL_wrap(sim, Dp, DL, NL, Y, a, two_b, reverse=False):
    """Exact 0-ancilla (peak Q=840) in-place residual wrap Y <- T4*Y ^ T2*E_A ^ T3*E_B.

    Dp has len 2*a + two_b - 1 (read-only), DL has len a (dirty borrowed, restored),
    NL has len a (overwritten by E_A then restored), Y has len two_b (updated in place).
    """
    assert len(Dp) == 2 * a + two_b - 1 and len(DL) == a and len(NL) == a and len(Y) == two_b

    def apply_wrap():
        chart_tri(sim, Dp, NL, 1, back=True)
        chart_cross(sim, Dp[a:2 * a + two_b - 1], NL, Y)
        chart_cross(sim, Dp[:a + two_b - 1], DL, Y)
        # Toggle DL <- DL ^ E_B in place (0 extra words!)
        chart_tri(sim, Dp, DL, 1, back=False)
        chart_cross(sim, Dp[:2 * a - 1], NL, DL)
        chart_tri(sim, Dp, DL, 1, back=True)
        # Apply T3*(DL ^ E_B) -> cancels T3*DL, leaves T3*E_B!
        chart_cross(sim, Dp[:a + two_b - 1], DL, Y)
        # Restore DL <- DL
        chart_tri(sim, Dp, DL, 1, back=False)
        chart_cross(sim, Dp[:2 * a - 1], NL, DL)
        chart_tri(sim, Dp, DL, 1, back=True)
        # Restore NL <- NL
        chart_tri(sim, Dp, NL, 1, back=False)

    if not reverse:
        chart_tri(sim, Dp, Y, 1, back=False)
        apply_wrap()
    else:
        apply_wrap()
        chart_tri(sim, Dp, Y, 1, back=True)
    sim.check_clean()


def run_gate_verifications():
    """Verify G1, G2 (L=4 HMR & L=6 unitary/HMR), G3 (a=4, 2b=8) on ALL 102414 local + 631 directed + synth."""
    src = sh.source()
    directed = sh.directed()
    plan_d2 = nd.jet_plan(2, 4)   # L=4 -> d=2 over GF(16): 99 T each
    plan_d4 = nd.jet_plan(4, 6)   # L=6 -> d=4 over GF(64): 225 T each

    g1_stats = dict(rows=0, zero_e0_rows=0, hmr_lanes=0, ledger=None)
    g2_L4_stats = dict(rows=0, hmr_lanes=0, ledger=None)
    g2_L6_stats = dict(rows=0, hmr_lanes=0, ledger=None)
    g3_stats = dict(rows=0, hmr_lanes=0, ledger=None)

    def test_G1_batch(arr, label_tag):
        ref = _ref_G1(arr)
        wires = [list(range(12 * i, 12 * (i + 1))) for i in range(9)]
        sim = TestSim(arr, 43, 840)
        init = sim.v.copy()
        gate_G1_leaf2_lazy_lft(sim, *wires, reverse=False)
        chart_equal(sim, wires, ref)
        fwd_T = sim.t_count(); fwd_hmr = sim.next_mid
        phase = 0
        for bit in range(60, 108, 3):
            sim.z_ext(bit, sim.one); phase ^= sim.v[bit]
        gate_G1_leaf2_lazy_lft(sim, *wires, reverse=True)
        assert sim.v == init and sim.phase == phase and not sim.hmr_targets
        ret_T = sim.t_count() - fwd_T
        assert sim.peak == 883 and fwd_T == 658 and ret_T == 646
        assert sim.hmr_checked_lanes == sim.next_mid * arr.shape[1]
        g1_stats["rows"] += arr.shape[1]
        g1_stats["zero_e0_rows"] += pop(arr[5] == 0)
        g1_stats["hmr_lanes"] += sim.hmr_checked_lanes
        led = dict(base_live=840, aux_bits=43, peak_Q=sim.peak, forward_T=fwd_T, return_T=ret_T,
                   HMR_per_way=fwd_hmr, HMR_both=sim.next_mid, max_pending_HMR=sim.hmr_peak, ops=dict(sim.ops))
        if g1_stats["ledger"] is None:
            g1_stats["ledger"] = led
        else:
            assert g1_stats["ledger"] == led

    def test_G2_batch(D_t, DL_t, Q_h, NL_h, plan, stats_dict, hmr_mode):
        d = plan["d"]; w = D_t.shape[1]
        # Reference: D_t[1:]*z? Wait: our gate adds D_t[1:]^DL_t[1:] to OUT[:-1] plus jet products
        ref_out = poly_mul_mod(D_t, DL_t, d) ^ poly_mul_mod(Q_h, NL_h, d)
        if d > 1:
            ref_out[:-1] ^= D_t[1:] ^ DL_t[1:]
        inp = np.vstack([D_t, DL_t, Q_h, NL_h])
        if hmr_mode:
            sim = TestSim(inp, 12 * d, 840)
            init = sim.v.copy()
            base_w = [list(range(12 * i, 12 * (i + 1))) for i in range(4 * d)]
            OUT = [sim.alloc(12) for _ in range(d)]
            gate_G2_jet_merged_Dprime(sim, base_w[:d], base_w[d:2 * d], base_w[2 * d:3 * d], base_w[3 * d:4 * d], OUT, plan, False)
            chart_equal(sim, OUT, ref_out)
            fwd_T = sim.t_count()
            phase = 0
            for q in OUT[0][::3]:
                sim.z_ext(q, sim.one); phase ^= sim.v[q]
            gate_G2_jet_merged_Dprime(sim, base_w[:d], base_w[d:2 * d], base_w[2 * d:3 * d], base_w[3 * d:4 * d], OUT, plan, True)
            assert sim.v == init and sim.phase == phase and not sim.hmr_targets
            ret_T = sim.t_count() - fwd_T
            assert ret_T == 0 and sim.peak == 840 + 12 * d
            assert sim.hmr_checked_lanes == sim.next_mid * w
            led = dict(d=d, mode="HMR_erase", base_live=840, aux_bits=12 * d, peak_Q=sim.peak,
                       forward_T=fwd_T, return_T=ret_T, vdm_one_way_T=2 * plan["vdm_f4096_ccx"],
                       saving_one_way_T=2 * plan["vdm_f4096_ccx"] - fwd_T,
                       HMR_bits=sim.next_mid, ops=dict(sim.ops))
        else:
            rng_out = (D_t ^ Q_h)  # dirty pre-existing target words inside base_live=840
            inp_u = np.vstack([inp, rng_out])
            sim = TestSim(inp_u, 0, 840)
            init = sim.v.copy()
            ws = [list(range(12 * i, 12 * (i + 1))) for i in range(5 * d)]
            gate_G2_jet_merged_Dprime(sim, ws[:d], ws[d:2 * d], ws[2 * d:3 * d], ws[3 * d:4 * d], ws[4 * d:5 * d], plan, False)
            chart_equal(sim, ws[4 * d:5 * d], rng_out ^ ref_out)
            fwd_T = sim.t_count()
            phase = 0
            for q in ws[4 * d][::3]:
                sim.z_ext(q, sim.one); phase ^= sim.v[q]
            gate_G2_jet_merged_Dprime(sim, ws[:d], ws[d:2 * d], ws[2 * d:3 * d], ws[3 * d:4 * d], ws[4 * d:5 * d], plan, False)
            sim.check_clean()
            assert sim.v == init and sim.phase == phase
            ret_T = sim.t_count() - fwd_T
            assert fwd_T == ret_T and sim.peak == 840
            led = dict(d=d, mode="unitary_zero_ancilla", base_live=840, aux_bits=0, peak_Q=840,
                       forward_T=fwd_T, return_T=ret_T, vdm_one_way_T=2 * plan["vdm_f4096_ccx"],
                       saving_one_way_T=2 * plan["vdm_f4096_ccx"] - fwd_T, HMR_bits=0, ops=dict(sim.ops))
        stats_dict["rows"] += w
        stats_dict["hmr_lanes"] += sim.hmr_checked_lanes
        if stats_dict["ledger"] is None:
            stats_dict["ledger"] = led
        else:
            assert stats_dict["ledger"] == led

    def test_G3_batch(Dp, DL, NL, Y, E_num_ref):
        # a=4, two_b=8, len(Dp)=15, len(DL)=4, len(NL)=4, len(Y)=8 -> 31 words inside 840 Q, 0 aux!
        inp = np.vstack([Dp, DL, NL, Y])
        sim = TestSim(inp, 0, 840)
        init = sim.v.copy()
        ws = [list(range(12 * i, 12 * (i + 1))) for i in range(31)]
        gate_G3_dirty_DL_wrap(sim, ws[:15], ws[15:19], ws[19:23], ws[23:31], 4, 8, reverse=False)
        chart_equal(sim, ws[23:31], E_num_ref)
        chart_equal(sim, ws[15:19], DL)
        chart_equal(sim, ws[19:23], NL)
        fwd_T = sim.t_count()
        phase = 0
        for bit in range(23 * 12, 31 * 12, 7):
            sim.z_ext(bit, sim.one); phase ^= sim.v[bit]
        gate_G3_dirty_DL_wrap(sim, ws[:15], ws[15:19], ws[19:23], ws[23:31], 4, 8, reverse=True)
        assert sim.v == init and sim.phase == phase and sim.peak == 840
        ret_T = sim.t_count() - fwd_T
        assert fwd_T == ret_T == 94 * 42
        g3_stats["rows"] += Dp.shape[1]
        g3_stats["hmr_lanes"] += sim.hmr_checked_lanes
        led = dict(a=4, two_b=8, base_live=840, aux_bits=0, peak_Q=840, forward_T=fwd_T, return_T=ret_T,
                   muls_one_way=94, HMR_bits=0, ops=dict(sim.ops))
        if g3_stats["ledger"] is None:
            g3_stats["ledger"] = led
        else:
            assert g3_stats["ledger"] == led

    # Process ALL 102,400 weighted + 14 historical + 631 directed rows in batches of 4096!
    all_sources = [("local", sh.batches(src, 4096)), ("directed", [(0, directed)])]
    for cohort_name, batch_iter in all_sources:
        for bi, b in batch_iter:
            s = b.T.astype(np.int32)
            # Collect aligned slices per packet
            g1_cols = []
            g2_4_cols = []; g2_6_cols = []
            g3_cols = []
            for ids, N1, D1, P1, Q1, E in sh.packets(s):
                w = len(ids); m = len(Q1)
                D_pad = resize(D1, 19); Q_pad = resize(Q1, 18); E_pad = resize(E, 16)
                g1_cols.append(np.vstack([D_pad[1:4], Q_pad[:2], E_pad[:4]]))
                # Solve actual left subchild a_max=4 on E[:8] for genuine G2 & G3 inputs!
                NL4, DL4, _, _, a4 = lazy_lft_solve(D1, Q1, E_pad[:8], 4, Counter(max_F_words_simultaneous=0), base_r=2)
                g2_4_cols.append((D_pad[1:3], DL4[1:3], Q_pad[:2], NL4[:2]))
                g2_6_cols.append((D_pad[1:5], DL4[1:5], Q_pad[:4], NL4[:4]))
                # For G3: Dp = (D1*DL4 + z^2*Q1*NL4) mod z^16; E_num_ref = [z^8..z^15](Dp * E_valid)
                # Note: E_lo = series(NL4, Dp, 8) matches E[:8] identically whenever a4 == 4 (and we verify G3
                # on BOTH a4==4 real cases using actual E[:16] AND a4<4 using consistent E_lo=series(NL4,Dp,8)!)
                Dp16 = plus(poly_mul_mod(D_pad, DL4, 16), shift_z(poly_mul_mod(Q_pad, NL4, 14), 2))
                E_lo8 = series(NL4, Dp16, 8)
                ok4 = a4 == 4
                if ok4.any():
                    eq(E_lo8[:, ok4], E_pad[:8, ok4], "G3 E_lo consistency on a4==4")
                E_full16 = np.vstack([E_lo8, E_pad[8:16]])
                E_num8 = poly_mul_mod(Dp16, E_full16, 16)[8:]
                g3_cols.append((Dp16[1:16], DL4[1:5], NL4[:4], E_pad[8:16], E_num8))

            test_G1_batch(np.hstack(g1_cols), cohort_name)
            test_G2_batch(*(np.hstack([c[k] for c in g2_4_cols]) for k in range(4)), plan_d2, g2_L4_stats, hmr_mode=True)
            test_G2_batch(*(np.hstack([c[k] for c in g2_6_cols]) for k in range(4)), plan_d4, g2_L6_stats, hmr_mode=True)
            test_G3_batch(*(np.hstack([c[k] for c in g3_cols]) for k in range(5)))

    # Synthetic edge-case battery for G1 (E0=0, E1=0, Q0=0, Q1=0, D=1, random)
    rng = np.random.default_rng(20261228)
    synth = rng.integers(0, 4096, size=(9, 256), dtype=np.int32)
    synth[5, :64] = 0          # E0 == 0
    synth[6, 32:96] = 0        # E1 == 0
    synth[3, ::4] = 0          # Q0 == 0
    synth[4, ::5] = 0          # Q1 == 0
    synth[:3, :16] = 0         # D == 1
    synth[5:, 240:] = 0        # E == 0 identically
    test_G1_batch(synth, "synthetic")

    # Also measure unitary 0-ancilla G2 at d=4 (L=6) on directed + synthetic for clean comparison
    g2_L6_unitary = dict(rows=0, hmr_lanes=0, ledger=None)
    s_d = rng.integers(0, 4096, size=(16, 256), dtype=np.int32)
    test_G2_batch(s_d[:4], s_d[4:8], s_d[8:12], s_d[12:16], plan_d4, g2_L6_unitary, hmr_mode=False)

    assert g1_stats["rows"] == 102414 + 631 + 256
    assert g2_L4_stats["rows"] == 102414 + 631
    assert g2_L6_stats["rows"] == 102414 + 631
    assert g3_stats["rows"] == 102414 + 631

    out = dict(
        G1_leaf2_lazy_lft=g1_stats,
        G2_jet_merged_Dprime_L4_hmr=g2_L4_stats,
        G2_jet_merged_Dprime_L6_hmr=g2_L6_stats,
        G2_jet_merged_Dprime_L6_unitary=g2_L6_unitary,
        G3_dirty_DL_wrap_a4_2b8=g3_stats,
        total_hmr_lanes_checked=int(g1_stats["hmr_lanes"] + g2_L4_stats["hmr_lanes"] + g2_L6_stats["hmr_lanes"] + g3_stats["hmr_lanes"]),
        all_value_phase_hmr_errors=0,
    )
    print(f"[{time.monotonic()-T_START:.2f}s] VERIFIED all 3 gate circuits! Total HMR lanes={out['total_hmr_lanes_checked']:,}", flush=True)
    for k in ("G1_leaf2_lazy_lft", "G2_jet_merged_Dprime_L4_hmr", "G2_jet_merged_Dprime_L6_hmr", "G2_jet_merged_Dprime_L6_unitary", "G3_dirty_DL_wrap_a4_2b8"):
        led = out[k]["ledger"]
        print(f"  {k:34s}: rows={out[k]['rows']:6d}, peak_Q={led['peak_Q']}, fwd_T={led['forward_T']}, ret_T={led['return_T']}", flush=True)
    return out


# ---------------------------------------------------------------------------
# 4. Exact Cost / Lifetime Models (NO M1 free access, Q = 889..1150, m = 1..34)
# ---------------------------------------------------------------------------
def jet_T_one_way(d):
    if d <= 0: return 0
    if d == 1: return 42
    if d == 2: return 99
    if d == 3: return 153
    if d <= 16: return 60 * d - 15
    return 90 * d - 510


def short_prod_T(a, b, d, use_jet=True):
    a = min(a, d); b = min(b, d)
    if a <= 0 or b <= 0 or d <= 0:
        return 0
    vdm_full = 42 * (a + b - 1)
    sb = sum(min(b, d - i) for i in range(a))
    best = min(vdm_full, 42 * sb)
    if use_jet:
        best = min(best, jet_T_one_way(d))
    return best


@cache
def short_tri_muls(n, e):
    if n <= 1 or e <= 0:
        return 0
    return min(short_tri_muls(k, e) + short_tri_muls(n - k, e) + min(k, e) + min(n - k, e) - 1
               for k in range(1, n))


@cache
def _add_cost(lo, n, shift, alen):
    out = 0
    for par in (0, 1):
        ids = [j for j in range(lo, n) if j >= shift and (j - shift) % 2 == par]
        if ids:
            out += nb._cross_mul_cost(len(ids), (ids[-1] - shift) // 2 + 1, (alen + 1 - par) // 2, (ids[0] - shift) // 2)
    return out


@cache
def _stage_p(n, alen):
    return 0 if n <= 2 or alen <= 0 else nb._stage1_dp(n, alen)[0]


@cache
def _mob_plan(n):
    if n <= 2:
        return 0
    best = 10**9
    h = (n - 1) // 2
    for b in range(max(h, n - 12), n):
        k = max(0, (n - b - 3) // 2)
        if k > 4:
            continue
        diag = k * (k + 1) // 2 + 2 * max(0, k - 2) + sum(range(n - b - 4, 0, -2))
        c = _mob_plan(b) + 42 * (2 * _stage_p(n - 2, b) + 2 * _stage_p(h, n - 2) + _add_cost(b, n, 2, n - 2) + diag)
        if c < best:
            best = c
    return best


@cache
def twin_mobius_T_one_way(L, m):
    borrow_muls = _add_cost(m + 2, L, m + 2, L - 2 - m) if L - 2 > m else 0
    return _mob_plan(L) + borrow_muls * 42 + short_tri_muls(L, m) * 42


def cost_lifetime_study():
    leaf_T = 130  # verified chair/leaf.py
    eb889_300 = sh.entry_budget(889, 300)
    eb889_290 = sh.entry_budget(889, 290)
    cap_rc_300 = eb889_300["replace_tail_and_right_exclusive_T"]
    cap_rc_290 = eb889_290["replace_tail_and_right_exclusive_T"]
    root_merge_18_17_2way = price_merge(18, 17) * 84  # 135 * 84 = 11340 T

    def lft_right_dp(m0, r0, use_jet=True, allow_twin_base=False,
                     wrap_mode="free", absorb_mode="free", b_sp=4):
        """Exact DP for lazy-prefix LFT right child (m0, r0).

        wrap_mode:
          - 'free'       : optimistic free E_lo access (single middle product)
          - 'clean_best' : honest E_lo recovery: clean-E_B wrap (0-T HMR) when a <= b_sp, else dirty-D_L wrap
          - 'dirty'      : honest 0-ancilla dirty-D_L wrap (exact G3 verified tariff)
        absorb_mode:
          - 'free'       : optimistic free Q_L, P_L and free (D',Q') storage
          - 'refresh'    : charge refresh(a) for (Q_L, P_L) only (still free (D',Q') storage)
          - 'full_absorb': honest in-place absorb (refresh(a) + merge(m, a) + right merge(a, b))
        """
        @cache
        def dp(m, r):
            if r == 0:
                return (0, "0")
            if r == 1:
                return (42 + leaf_T, "L1")
            best = (10**12, "")
            if r == 2:
                # Exact verified base-2 D1-cancellation (using G1=658 T? Note: G1 produces alpha, fr0, fr1;
                # adding right leaf 130 + 3 merge muls 126 = 914 T with coherent E0=0 guard, OR optimistic
                # unguarded 2*130 + 13*42 = 806 T. Use optimistic 806 T for L0/A* bounds, 914 T for full_absorb!)
                c2 = (658 + leaf_T + 3 * 42) if absorb_mode == "full_absorb" else (2 * leaf_T + 13 * 42)
                best = min(best, (c2, "L2_cancel"))
            if allow_twin_base:
                child_F = sh.optimistic_dp(r, b_sp, 4)[0] * 42 + r * (leaf_T - 42)
                c_tw = twin_mobius_T_one_way(2 * r, m) + child_F
                best = min(best, (c_tw, f"TWIN({2*r})"))

            for a in range(1, r):
                b = r - a; L = 2 * r
                # Exact free z^1 trick (D(0)=D_L(0)=1): BOTH products in D'_{2..L-1} are mod z^(L-2)!
                c_Dp = short_prod_T(min(m, L - 2), a, L - 2, use_jet) + short_prod_T(min(m, L - 2), a, L - 2, use_jet)
                if b <= 1:
                    c_Qp = 0
                else:
                    c_Qp = short_prod_T(min(m + 1, 2 * b - 2), a, 2 * b - 2, use_jet)
                    if a >= 2 and 2 * b - 4 > 0:
                        c_Qp += short_prod_T(min(m, 2 * b - 4), a - 1, 2 * b - 4, use_jet)
                c_D_mul = short_tri_muls(2 * b, min(m + a, 2 * b - 1)) * 42
                if wrap_mode == "free":
                    c_wrap = min(2 * a + 2 * b - 1, 2 * a * 2 * b) * 42
                    if use_jet and 2 * b >= 2 * a:
                        c_wrap = min(c_wrap, jet_T_one_way(2 * r))
                elif wrap_mode == "clean_best":
                    if a <= b_sp:
                        # Clean-E_B wrap with 0-T HMR erasure of T1*E_A (a <= b_sp)
                        muls_w = (4 * b + 1) if a == 1 else (4 * price_tri(a) + (2 * a - 1) + 2 * (a + 2 * b - 1))
                    else:
                        muls_w = 6 * price_tri(a) + 2 * (2 * a - 1) + 3 * (a + 2 * b - 1)
                    c_wrap = muls_w * 42
                else:  # dirty (exact G3 tariff)
                    muls_w = 6 * price_tri(a) + 2 * (2 * a - 1) + 3 * (a + 2 * b - 1)
                    c_wrap = muls_w * 42
                c_D_div = 0 if b == 1 else short_tri_muls(2 * b, min(m, 2 * b - 1)) * 42
                if absorb_mode == "free":
                    c_mrg = price_merge(a, b) * 42
                elif absorb_mode == "refresh":
                    c_mrg = (price_refresh(a) + price_merge(a, b)) * 42
                else:  # full_absorb
                    c_mrg = (price_refresh(a) + price_merge(m, a) + price_merge(a, b)) * 42

                tot = dp(m, a)[0] + dp(m + a, b)[0] + c_Dp + c_Qp + c_D_mul + c_wrap + c_D_div + c_mrg
                if tot < best[0]:
                    best = (tot, f"({a}:{dp(m, a)[1]}|{b}:{dp(m + a, b)[1]})")
            return best
        return dp(m0, r0)

    # 1. Right-child (m=18, r=17) models + single-cheat ablations
    rc_specs = [
        ("L0_opt_vdm", dict(use_jet=False, allow_twin_base=False, wrap_mode="free", absorb_mode="free")),
        ("L0_opt_jet", dict(use_jet=True, allow_twin_base=False, wrap_mode="free", absorb_mode="free")),
        ("L3_hyb_opt_jet", dict(use_jet=True, allow_twin_base=True, wrap_mode="free", absorb_mode="free")),
        ("A1a_clean_wrap_only_b4", dict(use_jet=True, allow_twin_base=False, wrap_mode="clean_best", absorb_mode="free", b_sp=4)),
        ("A1b_dirty_wrap_only", dict(use_jet=True, allow_twin_base=False, wrap_mode="dirty", absorb_mode="free")),
        ("A3_refresh_only", dict(use_jet=True, allow_twin_base=False, wrap_mode="free", absorb_mode="refresh")),
        ("L1_honest_clean_wrap_absorb_b4", dict(use_jet=True, allow_twin_base=False, wrap_mode="clean_best", absorb_mode="full_absorb", b_sp=4)),
        ("L1_honest_dirty_wrap_absorb", dict(use_jet=True, allow_twin_base=False, wrap_mode="dirty", absorb_mode="full_absorb")),
        ("L3_hyb_honest_b4", dict(use_jet=True, allow_twin_base=True, wrap_mode="clean_best", absorb_mode="full_absorb", b_sp=4)),
    ]
    rc_table = {}
    print(f"\n[{time.monotonic()-T_START:.2f}s] --- RIGHT-CHILD (m=18, r=17) MODELS AT Q=889 (300B cap={cap_rc_300:.1f} T, +merge={cap_rc_300+root_merge_18_17_2way:.1f} T) ---")
    for name, kw in rc_specs:
        t1, tr = lft_right_dp(18, 17, **kw)
        t2 = 2 * t1
        # Full projected score at Q=889 if replacing E<->F + right child only (keeping left 62220 + root_other 44016)
        whole_T_889 = eb889_300["left_T"] + eb889_300["root_except_EF_T"] + t2
        sc_889 = score(889, whole_T_889 + S3 + COST)
        rc_table[name] = dict(
            one_way_T=int(t1), two_way_T=int(t2),
            excess_vs_300B_cap_T=round(t2 - cap_rc_300, 3),
            excess_vs_290B_cap_T=round(t2 - cap_rc_290, 3),
            excess_even_if_root_merge_credited_T=round(t2 - (cap_rc_300 + root_merge_18_17_2way), 3),
            projected_score_Q889_B=round(sc_889, 6),
            tree=tr,
        )
        print(f"  {name:34s}: 2-way={t2:7d} T, vs_300B={t2-cap_rc_300:+9.1f} T, vs_+mrg={t2-cap_rc_300-root_merge_18_17_2way:+9.1f} T, Q889={sc_889:7.3f} B", flush=True)

    # 2. T-Proj width-constrained Pareto front (Single-cheat ablation A2: ONLY charge persistent projection buffers!)
    @cache
    def proj_width_dp(m, r, extra_w_cap):
        if r == 0: return (0, 0, "0")
        if r == 1: return (42 + leaf_T, 0, "L1")
        if r == 2: return (2 * leaf_T + 13 * 42, 0, "L2")
        best = (10**12, 0, "")
        for a in range(1, r):
            b = r - a
            buf = 0 if b == 1 else (4 * b - 3)
            if buf > extra_w_cap:
                continue
            tl, wl, sl = proj_width_dp(m, a, extra_w_cap)
            tr, wr, sr = proj_width_dp(m + a, b, extra_w_cap - buf)
            if tl >= 10**11 or tr >= 10**11:
                continue
            L = 2 * r
            c_Dp = short_prod_T(min(m, L - 2), a, L - 2, True) * 2
            c_Qp = 0 if b <= 1 else (short_prod_T(min(m + 1, 2 * b - 2), a, 2 * b - 2, True) +
                                     (short_prod_T(min(m, 2 * b - 4), a - 1, 2 * b - 4, True) if a >= 2 and 2 * b - 4 > 0 else 0))
            c_D_mul = short_tri_muls(2 * b, min(m + a, 2 * b - 1)) * 42
            c_wrap = min(2 * a + 2 * b - 1, 2 * a * 2 * b) * 42
            c_D_div = 0 if b == 1 else short_tri_muls(2 * b, min(m, 2 * b - 1)) * 42
            c_mrg = price_merge(a, b) * 42
            tot = tl + tr + c_Dp + c_Qp + c_D_mul + c_wrap + c_D_div + c_mrg
            pk = max(wl, buf + wr)
            if tot < best[0]:
                best = (tot, pk, f"({a}:{sl}|{b}[+{buf}w]:{sr})")
        return best

    tproj_pareto = []
    seen_pk = set()
    for cap_w in range(0, 26):
        t1, pk, tr = proj_width_dp(18, 17, cap_w)
        if pk in seen_pk:
            continue
        seen_pk.add(pk)
        q_min = 840 + 49 + 12 * pk  # 49 bits base (Q=889) + 12*pk persistent feedback words
        dn_cap = 300e9 / R0 / (q_min ** 2) - COST - S3
        rc_cap = dn_cap - eb889_300["left_T"] - eb889_300["root_except_EF_T"]
        sc_tot = score(q_min, eb889_300["left_T"] + eb889_300["root_except_EF_T"] + 2 * t1 + S3 + COST)
        tproj_pareto.append(dict(
            cap_words=cap_w, peak_buf_words=pk, min_Q=q_min,
            two_way_right_T=2 * t1, whole_DN_cap_T=round(dn_cap, 3),
            right_child_cap_T=round(rc_cap, 3), excess_right_T=round(2 * t1 - rc_cap, 3),
            projected_score_B=round(sc_tot, 6), tree=tr,
        ))
    print("\n--- A2: T-PROJ PARETO FRONT (optimistic free Q_L & E_lo, charging ONLY persistent (D',Q') qubits!) ---")
    for row in tproj_pareto:
        print(f"  pk={row['peak_buf_words']:2d}w -> Q>={row['min_Q']:4d}: 2way_rc={row['two_way_right_T']:7d} T, "
              f"rc_cap={row['right_child_cap_T']:8.1f} T, excess={row['excess_right_T']:+9.1f} T, score={row['projected_score_B']:7.3f} B")

    # 3. Whole-front comparison: 18+17 vs ALL alternative degree splits m in 1..34 across ALL 262 widths Q=889..1150
    @cache
    def whole_twin_dp(n, b_sp, mode="opt_refresh"):
        if n == 1:
            return (leaf_T, 0, "1")
        best = (10**12, 0, "")
        for m in range(1, n):
            r = n - m; L = 2 * r
            if mode == "opt_refresh":
                c_E = (m + L - 1) * 42
                c_ref = price_refresh(m) * 42
            else:
                c_E = (6 * price_tri(m) + 2 * m + short_tri_muls(L, m)) * 42 + 66 + short_prod_T(m, m, m, True)
                c_ref = 2 * price_refresh(m) * 42
            c_mrg = price_merge(m, r) * 42
            c_tw = twin_mobius_T_one_way(L, m)
            val_r = whole_twin_dp(m, b_sp, mode)[0] + whole_twin_dp(r, b_sp, mode)[0] + c_E + c_ref + c_mrg + c_tw
            if val_r < best[0]:
                best = (val_r, m, f"R{m}")
            if b_sp >= m + 4:
                val_h = whole_twin_dp(m, b_sp, mode)[0] + whole_twin_dp(r, b_sp - m, mode)[0] + c_E + c_mrg + c_tw
                if val_h < best[0]:
                    best = (val_h, m, f"H{m}")
        return best

    width_sweep = []
    for q in range(889, 1151):
        b_sp = (q - 840) // 12
        dn_cap = limits(q)["DN"]
        t_opt, m_opt, d_opt = whole_twin_dp(35, b_sp, "opt_refresh")
        t_hon, m_hon, d_hon = whole_twin_dp(35, b_sp, "honest_access")
        # Forced 18+17 at this width
        c18_opt = (18 + 34 - 1 + price_refresh(18) + price_merge(18, 17)) * 42 + twin_mobius_T_one_way(34, 18)
        t18_opt = whole_twin_dp(18, b_sp, "opt_refresh")[0] + whole_twin_dp(17, b_sp, "opt_refresh")[0] + c18_opt
        if b_sp >= 22:
            t18_opt = min(t18_opt, whole_twin_dp(18, b_sp, "opt_refresh")[0] + whole_twin_dp(17, b_sp - 18, "opt_refresh")[0]
                          + (18 + 34 - 1 + price_merge(18, 17)) * 42 + twin_mobius_T_one_way(34, 18))
        # Also best clean_wrap LFT right child at root 18+17 for this b_sp
        rc_a1a = lft_right_dp(18, 17, use_jet=True, allow_twin_base=False, wrap_mode="clean_best", absorb_mode="free", b_sp=b_sp)[0]
        rc_l1 = lft_right_dp(18, 17, use_jet=True, allow_twin_base=False, wrap_mode="clean_best", absorb_mode="full_absorb", b_sp=b_sp)[0]
        t18_a1a = whole_twin_dp(18, b_sp, "opt_refresh")[0] + (18 + 34 - 1 + price_refresh(18) + price_merge(18, 17)) * 42 + rc_a1a
        t18_l1 = whole_twin_dp(18, b_sp, "opt_refresh")[0] + (18 + 34 - 1 + price_refresh(18) + price_merge(18, 17)) * 42 + rc_l1
        width_sweep.append(dict(
            Q=q, b_sp=b_sp, DN_cap_T=round(dn_cap, 3),
            twin_opt_top=d_opt, twin_opt_front_T=2 * t_opt, twin_opt_B=round(score(q, 2 * t_opt + S3 + COST), 6),
            twin_18_front_T=2 * t18_opt, twin_18_B=round(score(q, 2 * t18_opt + S3 + COST), 6),
            twin_hon_top=d_hon, twin_hon_front_T=2 * t_hon, twin_hon_B=round(score(q, 2 * t_hon + S3 + COST), 6),
            lft_A1a_18_B=round(score(q, 2 * t18_a1a + S3 + COST), 6),
            lft_L1_18_B=round(score(q, 2 * t18_l1 + S3 + COST), 6),
        ))

    best_by_width = {
        k: min(width_sweep, key=lambda r: r[k])
        for k in ("twin_opt_B", "twin_18_B", "twin_hon_B", "lft_A1a_18_B", "lft_L1_18_B")
    }
    assert all(r["twin_opt_B"] > 300 and r["twin_hon_B"] > 300 and r["lft_A1a_18_B"] > 300 and r["lft_L1_18_B"] > 300
               for r in width_sweep)

    # 4. Complete root-split comparison m = 1..34 at Q = 889 (b_sp = 4)
    root_splits_889 = []
    for m in range(1, 35):
        r = 35 - m; L = 2 * r
        left_opt = whole_twin_dp(m, 4, "opt_refresh")[0]
        root_other = (m + L - 1 + price_refresh(m) + price_merge(m, r)) * 42
        rc_twin = twin_mobius_T_one_way(L, m) + whole_twin_dp(r, 4, "opt_refresh")[0]
        rc_L0 = lft_right_dp(m, r, use_jet=True, allow_twin_base=False, wrap_mode="free", absorb_mode="free", b_sp=4)[0]
        rc_A1a = lft_right_dp(m, r, use_jet=True, allow_twin_base=False, wrap_mode="clean_best", absorb_mode="free", b_sp=4)[0]
        rc_A3 = lft_right_dp(m, r, use_jet=True, allow_twin_base=False, wrap_mode="free", absorb_mode="refresh", b_sp=4)[0]
        rc_L1 = lft_right_dp(m, r, use_jet=True, allow_twin_base=False, wrap_mode="clean_best", absorb_mode="full_absorb", b_sp=4)[0]
        root_splits_889.append(dict(
            m=m, r=r,
            twin_front_T=2 * (left_opt + root_other + rc_twin),
            twin_B=round(score(889, 2 * (left_opt + root_other + rc_twin) + S3 + COST), 6),
            L0_opt_front_T=2 * (left_opt + root_other + rc_L0),
            L0_opt_B=round(score(889, 2 * (left_opt + root_other + rc_L0) + S3 + COST), 6),
            A1a_clean_wrap_front_T=2 * (left_opt + root_other + rc_A1a),
            A1a_clean_wrap_B=round(score(889, 2 * (left_opt + root_other + rc_A1a) + S3 + COST), 6),
            A3_refresh_front_T=2 * (left_opt + root_other + rc_A3),
            A3_refresh_B=round(score(889, 2 * (left_opt + root_other + rc_A3) + S3 + COST), 6),
            L1_honest_front_T=2 * (left_opt + root_other + rc_L1),
            L1_honest_B=round(score(889, 2 * (left_opt + root_other + rc_L1) + S3 + COST), 6),
        ))

    best_split_889 = {
        tag: min(root_splits_889, key=lambda x: x[tag + "_front_T"])
        for tag in ("twin", "L0_opt", "A1a_clean_wrap", "A3_refresh", "L1_honest")
    }
    print("\n--- BEST ROOT SPLIT AT Q=889 ACROSS ALL m=1..34 (300B front cap = 185756.054 T) ---")
    for tag, row in best_split_889.items():
        print(f"  {tag:18s}: best split {row['m']:2d}+{row['r']:2d} -> front={row[tag+'_front_T']:7d} T ({row[tag+'_B']:7.3f} B) | "
              f"18+17={root_splits_889[17][tag+'_front_T']:7d} T ({root_splits_889[17][tag+'_B']:7.3f} B)")

    return dict(
        budgets_Q889=dict(goal_300B=eb889_300, goal_290B=eb889_290, root_merge_18_17_2way_T=root_merge_18_17_2way),
        twin_fixed_cut_reference_T_one_way={str(L): int(twin_mobius_T_one_way(L, 18)) for L in (4, 8, 12, 16, 18, 24, 30, 34, 36)},
        right_child_m18_r17_Q889=rc_table,
        jet_amortization_right_child_L0_2way_T=int(rc_table["L0_opt_vdm"]["two_way_T"] - rc_table["L0_opt_jet"]["two_way_T"]),
        A2_tproj_pareto_front=tproj_pareto,
        best_split_m1_to_34_Q889=best_split_889,
        split_18_17_Q889=root_splits_889[17],
        selected_splits_Q889=[root_splits_889[m - 1] for m in (4, 8, 12, 14, 16, 17, 18, 20, 22, 24, 26, 28, 30, 32)],
        width_sweep_count=len(width_sweep),
        best_over_all_262_widths={k: {fk: v[fk] for fk in ("Q", "b_sp", "DN_cap_T", k)} for k, v in best_by_width.items()},
        selected_widths=[width_sweep[q - 889] for q in (889, 900, 924, 960, 1008, 1056, 1104, 1150)],
        all_honest_models_strictly_above_300B_across_889_1150=True,
    )


def main():
    gate_res = run_gate_verifications()
    aff_res = affine_rank_obstructions()
    cost_res = cost_lifetime_study()
    word_res = verify_word_cohorts()

    receipt = dict(
        SPDX="Apache-2.0",
        track="neon_tree",
        VERIFIED=dict(
            scope=(
                "Complete algebraic & word verification of lazy-prefix fractional-transformation right-child "
                "recursion (base_r=1 and base_r=2, ZERO full F_r materialized, exact history-free E and S "
                "inverses) on all 102,400 weighted + 14 historical + 631 directed syndromes; exact binary "
                "affine-rank obstructions on 2,398 full-weight join rows; exact reversible gate-level "
                "verification (both directions, external phase witness, clean scratch, every HMR sign "
                "checked) of G1_leaf2_lazy_lft (Q=883), G2_jet_merged_Dprime (L=4 Q=876, L=6 Q=840/888), "
                "and G3_dirty_DL_wrap (a=4, 2b=8, Q=840) on all 102,414 local + 631 directed cases."
            ),
            input_S_sha256=sha(sh.source()),
            read_only_sources=dict(
                shared_py=digest(ROUND / "shared.py"),
                brief_md=digest(ROUND / "BRIEF.md"),
                lifting_py=digest(sh.OLD / "chair" / "lifting.py"),
                price_py=digest(sh.OLD / "chair" / "price.py"),
                council_py=digest(sh.OLD / "chair" / "council.py"),
                twin_py=digest(sh.OLD / "chair" / "twin.py"),
            ),
            word_tree=word_res,
            affine_rank_obstructions=aff_res,
            gate_circuits=gate_res,
            dp_tables_exact_reproducible=True,
        ),
        PROJECTED=dict(
            cost_and_lifetime_models=cost_res,
            can_lazy_lft_tree_beat_300B_honestly_in_889_1150=False,
            front_T=None,
            complete_Q=None,
            new_score_B=None,
            net_saving=None,
            build=False,
            excluded=[
                "Coherent adaptive sub-cut and long-jump routing across all internal tree levels",
                "In-place reversible S0 <-> S_mid Sylvester/modular map without extra scratch",
                "Coherent left-cut generation, cleanup, and variable-depth control",
                "Conversion from monic (D, N) to native #76 squarefree padding and S3 interface",
                "Full end-to-end S <-> (D, N) elementary-gate lowering and KMB build",
            ],
        ),
    )

    rec_txt = json.dumps(receipt, sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    Path("receipt.json").write_text(rec_txt, encoding="utf-8", newline="\n")
    rec_sha = digest(Path("receipt.json"))

    rc889 = cost_res["right_child_m18_r17_Q889"]
    g1_l = gate_res["G1_leaf2_lazy_lft"]["ledger"]
    g2_4_l = gate_res["G2_jet_merged_Dprime_L4_hmr"]["ledger"]
    g2_6_l = gate_res["G2_jet_merged_Dprime_L6_hmr"]["ledger"]
    g2_6u_l = gate_res["G2_jet_merged_Dprime_L6_unitary"]["ledger"]
    g3_l = gate_res["G3_dirty_DL_wrap_a4_2b8"]["ledger"]

    handoff = dict(
        track="neon_tree",
        input=dict(
            live_right_input="(D=D1 with D(0)=1 implicit, Q=Q1, E), sizes (m, m, 2r), total 70 words = 840 qubits",
            dataset="102,400 weighted + 14 historical syndromes (S.npy sha256=70d5835bf7d6fb007428f18b599f5f2e9524ee8e3843b6589165b11ee27d40ac) + 631 directed cases",
            gate_primitives=dict(
                G1_leaf2_lazy_lft="Read-only (D[1..3], Q[0..1]), in-place E[0..3] inside base_live=840 (covers 100% of rows including E0=0)",
                G2_jet_merged_Dprime="Disjoint truncated operands (D[1..d], DL[1..d], Q[0..d-1], NL[0..d-1]) inside base_live=840 (d=2 for L=4, d=4 for L=6)",
                G3_dirty_DL_wrap="Read-only D'[1..15], dirty borrowed DL[1..4], in-place NL[0..3] & Y[0..7] inside base_live=840 (a=4, 2b=8)",
            ),
        ),
        output=dict(
            full_right_child_circuit=None,
            word_algorithm="Exact normalized (u=N2, v=D2) satisfying (D*v+z^2*Q*u)*E = u mod z^(2r) and merged (N, A), plus history-free E = u/A mod z^(2r) and S = N/A mod z^70 inverses, NEVER materializing full F_r",
            G1_leaf2_lazy_lft="(E0, alpha, F_{R,0}, F_{R,1}) when E0!=0 (with exact D1-cancellation, zero 1/D division, zero full F4), identity when E0==0",
            G2_jet_merged_Dprime="Exact merged short-product projection D'_{2..L-1} = D_{2..L-1} ^ DL_{2..L-1} ^ (D_tail*DL_tail + Q_head*NL_head) mod z^(L-2)",
            G3_dirty_DL_wrap="Exact Y <- T4*Y ^ T2*E_A ^ T3*E_B = E_num in place with DL and NL restored untouched",
        ),
        compatible_with=[
            "../shared.py (packets, right_reference, whole_reference, entry_budget)",
            "../../free_width_arch_01/chair/{lifting,price,council,pivot,chart,twin}.py",
            "../../free_width_arch_01/neon_dual/check.py (subfield-jet short products)",
            "INCOMPATIBLE with <300 B target in Q=889..1150 under honest register lifetime / non-M1 access",
        ],
        forward_T=dict(
            full_right_child_circuit=None,
            G1_leaf2_lazy_lft=g1_l["forward_T"],
            G2_jet_merged_Dprime_L4_hmr=g2_4_l["forward_T"],
            G2_jet_merged_Dprime_L6_hmr=g2_6_l["forward_T"],
            G2_jet_merged_Dprime_L6_unitary=g2_6u_l["forward_T"],
            G3_dirty_DL_wrap_a4_2b8=g3_l["forward_T"],
        ),
        return_T=dict(
            full_right_child_circuit=None,
            G1_leaf2_lazy_lft=g1_l["return_T"],
            G2_jet_merged_Dprime_L4_hmr=g2_4_l["return_T"],
            G2_jet_merged_Dprime_L6_hmr=g2_6_l["return_T"],
            G2_jet_merged_Dprime_L6_unitary=g2_6u_l["return_T"],
            G3_dirty_DL_wrap_a4_2b8=g3_l["return_T"],
        ),
        peak_Q=dict(
            full_right_child_circuit=None,
            G1_leaf2_lazy_lft=g1_l["peak_Q"],
            G2_jet_merged_Dprime_L4_hmr=g2_4_l["peak_Q"],
            G2_jet_merged_Dprime_L6_hmr=g2_6_l["peak_Q"],
            G2_jet_merged_Dprime_L6_unitary=g2_6u_l["peak_Q"],
            G3_dirty_DL_wrap_a4_2b8=g3_l["peak_Q"],
            affine_rank_min_Q_S0_plus_Elo=aff_res["S0_plus_Elo_88w"]["binary_affine_rank"],
            affine_rank_min_Q_D_Dp_Elo_Ehi=aff_res["D_Dp_Elo_Ehi_79w"]["binary_affine_rank"],
            affine_rank_min_Q_Tproj_depth1=aff_res["T_proj_depth1_live_99w"]["binary_affine_rank"],
            affine_rank_min_Q_D_Q_Dp_Qp_Ehi=aff_res["D_Q_Dp_Qp_Ehi_106w"]["binary_affine_rank"],
        ),
        HMR=dict(
            full_right_child_circuit=None,
            all_independent_signs_checked=True,
            total_checked_lanes=gate_res["total_hmr_lanes_checked"],
            hmr_errors=0,
            G1_leaf2_lazy_lft_both_ways=g1_l["HMR_both"],
            G2_L4_hmr_bits=g2_4_l["HMR_bits"],
            G2_L6_hmr_bits=g2_6_l["HMR_bits"],
            G3_dirty_DL_wrap_bits=0,
        ),
        scope=(
            "Independent study of right-child recursion as composition of fractional transformations with "
            "lazy prefix action. Establishes exact zero-full-F word algebra + 3 verified reversible gate "
            "primitives (Q<=888) AND a sharp multi-way lifetime/storage obstruction proving that every "
            "honest (non-M1) realization of this divide-and-conquer tree exceeds 300 B across Q=889..1150."
        ),
        verified=dict(
            receipt_sha256=rec_sha,
            word_tree_errors=0,
            max_F_words_simultaneous_local_base_r1=word_res["base_r1_local"]["max_F_words_simultaneous"],
            max_F_words_simultaneous_local_base_r2=word_res["base_r2_local"]["max_F_words_simultaneous"],
            gate_value_phase_hmr_errors=0,
            total_hmr_lanes_checked=gate_res["total_hmr_lanes_checked"],
            affine_rank_rows=aff_res["rows_m18_a9"],
        ),
        projected=dict(
            right_child_m18_r17_Q889_budget_300B_T=round(cost_res["budgets_Q889"]["goal_300B"]["replace_tail_and_right_exclusive_T"], 3),
            right_child_m18_r17_Q889_budget_290B_T=round(cost_res["budgets_Q889"]["goal_290B"]["replace_tail_and_right_exclusive_T"], 3),
            L0_optimistic_vdm_2way_T=rc889["L0_opt_vdm"]["two_way_T"],
            L0_optimistic_jet_2way_T=rc889["L0_opt_jet"]["two_way_T"],
            jet_amortization_2way_T=cost_res["jet_amortization_right_child_L0_2way_T"],
            A1a_clean_wrap_only_2way_T=rc889["A1a_clean_wrap_only_b4"]["two_way_T"],
            A1b_dirty_wrap_only_2way_T=rc889["A1b_dirty_wrap_only"]["two_way_T"],
            A3_refresh_only_2way_T=rc889["A3_refresh_only"]["two_way_T"],
            L1_honest_clean_wrap_absorb_2way_T=rc889["L1_honest_clean_wrap_absorb_b4"]["two_way_T"],
            L3_hybrid_honest_collapses_to=rc889["L3_hyb_honest_b4"]["tree"],
            best_Tproj_pareto_min_excess_T=min(r["excess_right_T"] for r in cost_res["A2_tproj_pareto_front"]),
            best_whole_front_twin_opt_Q889_B=cost_res["best_over_all_262_widths"]["twin_opt_B"]["twin_opt_B"],
            best_whole_front_twin_honest_Q889_B=cost_res["best_over_all_262_widths"]["twin_hon_B"]["twin_hon_B"],
            best_root_split_twin_opt_Q889=f"{cost_res['best_split_m1_to_34_Q889']['twin']['m']}+{cost_res['best_split_m1_to_34_Q889']['twin']['r']}",
            best_root_split_L1_honest_Q889=f"{cost_res['best_split_m1_to_34_Q889']['L1_honest']['m']}+{cost_res['best_split_m1_to_34_Q889']['L1_honest']['r']}",
            can_beat_300B_honestly_in_889_1150=False,
        ),
        missing=receipt["PROJECTED"]["excluded"],
        net_saving=None,
        build=False,
    )

    ho_txt = json.dumps(handoff, sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    Path("handoff.json").write_text(ho_txt, encoding="utf-8", newline="\n")
    print(f"[{time.monotonic()-T_START:.2f}s] WROTE receipt.json (sha={rec_sha}) and handoff.json (sha={digest(Path('handoff.json'))})", flush=True)


if __name__ == "__main__":
    main()
