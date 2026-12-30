# SPDX-License-Identifier: Apache-2.0
"""Fast, exact 3,133,452-input diagnostic probe for Tracks (a), (b), (c) on Q = 36, m = 7 (20-bit U):
  (a) C = 4 clean wires in MAIN (BM_HEAD + BM + BM_TAIL):
      - Exact NW.plan(L, C) savings for C = 3 vs 4 vs 5 across BM_HEAD, BM, BM_TAIL
      - Exact 3.13M determinism, care set, & ANF of reg[22] = w21 from (v[0..6], w20 = reg[21])
      - Exact 3.13M collision audit of U[0] = slot from (U[1..19], v[0..6])
      - Exact 3.13M determinism of w20 from (v[0..6], w19) (check how many conflicts!)
  (b) BM_TAIL & Forward MAIN exact 3.13M screen (exact_lp_3m.py, both skip U and HYB K5 F6 U!)
  (c) DIV2 (< 230 T) exact 3.13M screen on skip D18 AND HYB K4/K5 D18/D19 + DIV1 j=1..4 bit-level audit!
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path

for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np

HERE = Path(__file__).resolve().parent
ARCH = HERE.parent
SKIP = ARCH / "council58" / "skip"
U19_DIR = ARCH / "q35_q36_u19"
HYB_DIR = ARCH / "q36_hybrid_div1"
ROUTER_OPT = ARCH / "router_opt"
Q36BE = ARCH / "q36_back_end"
for _p in (HERE, U19_DIR, HYB_DIR, ROUTER_OPT, Q36BE, SKIP, SKIP / "vendor"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from core import NW
from folded import correction
from exception import offset
from numeric import main as skip_main
from router_opt import observable_lin
from router import observable as skip_obs
from fast_models import load_or_build_cache, div2_18_fast
from exact_lp_3m import solve_lp_3m_exact
import bm_opt
import screen_phase1_3m as hyb_s


def _div1_hyb_f6_inline(Q, delta, K=5, rows=18, cut_mode="1ms", bias_uK=0):
    F1 = 6
    U = delta.astype(np.int64) << F1
    s = {1: (U < 0).astype(np.int64)}
    b_acc = np.zeros_like(Q)
    low = {1: 2, 2: 0, 3: 1, 4: 0, 5: -2, 6: -3}
    ovfs = []
    for j in range(1, K + 1):
        bj = 1 - s[j]; b_acc = (b_acc << 1) | bj; Bfull = (Q << j) | b_acc
        lsb_pos = 6 - 2 * j; p = low[j]; sh = p - lsb_pos
        T = ((Bfull >> sh) << (p + F1)) if sh >= 0 else (Bfull << (lsb_pos + F1))
        if j <= 2: T = T + ((1 + 2 * s[j]) << (2 * (2 - j) + F1)); cin = 0
        elif j <= 5: cin = (Bfull >> (sh - 1)) & 1 if sh >= 1 else 0
        else: cin = s[6]
        ext = 0
        if j == 5: ext = ((1 ^ s[4] ^ s[3]) << (F1 - 1)) + (1 << (F1 - 2))
        elif j == 6: ext = (1 ^ s[5] ^ s[4]) << (F1 - 3)
        U = U + ext - (1 - 2 * s[j]) * (T + (cin << (p + F1)))
        U, ov = hyb_s._check_wrap(U, 15 - j + F1)
        if ov: ovfs.append((j, ov))
        s[j + 1] = (U < 0).astype(np.int64)
    if K == 4:
        U = U + ((1 ^ s[4] ^ s[3]) << 5) + (7 << 2) + bias_uK
    elif K == 5:
        U = U + ((1 ^ s[5] ^ s[4]) << 3) + 7 + bias_uK
    D_int = (Q << (K + 1)) | (b_acc << 1) | 1
    for j in range(K + 1, rows + 1):
        t = 5 - K - j
        if t >= -6: T = D_int << (t + 6); cin = 0
        elif t == -7: T = D_int >> 1; cin = (1 - s[j]) if cut_mode == "1ms" else s[j]
        else: sh = (-6) - t; T = D_int >> sh; cin = (D_int >> (sh - 1)) & 1
        U = U - (1 - 2 * s[j]) * (T + cin)
        U, ov = hyb_s._check_wrap(U, 15 - j + 6)
        if ov: ovfs.append((j, ov))
        s[j + 1] = (U < 0).astype(np.int64)
    W = rows + 1
    D = (1 - s[1]) << (W - 1)
    for j in range(2, W + 1): D = D + (s[j] << (W - j))
    m = 1 << W; D = D & (m - 1); D = np.where(D >= (m >> 1), D - m, D)
    return s, D, ovfs


def _div2_d19_inline(Q, D19, mode="f1_dm1_s"):
    F2 = 0 if mode.startswith("f0") else 1
    V = D19.astype(np.int64) << F2
    z = {1: (V < 0).astype(np.int64)}
    d = 2 * Q + 1
    ovfs = []
    for j in range(1, 19):
        t = 10 - j
        if F2 == 0:
            if t >= 0: p = t; cin = 0; ext = 0
            elif t == -1: p = 0; cin = (1 - z[j]) if mode == "f0_1ms" else z[j]; ext = 0
            else: p = 0; cin = (d >> (-1 - t)) & 1; ext = 0
        else:
            if j <= 10: p = t; cin = 0; ext = 0
            elif j == 11: p = 0; cin = (1 - z[11]) if mode == "f1_dm1_1ms" else z[11]; ext = 0
            elif j == 12: p = 0; cin = (d >> 1) & 1; ext = 0
            else:
                p = -1
                cin = np.where(z[j] == 1, (d >> (j - 12)) & 1, (d >> (j - 13)) & 1) if mode == "f1_mux" else ((d >> (j - 12)) & 1)
                ext = (z[12] ^ (Q & 1)) if j == 13 else 0
        sh = p - t; T = (d >> sh) << (p + F2)
        V = V + ext - (1 - 2 * z[j]) * (T + (cin << (p + F2)))
        V, ov = hyb_s._check_wrap(V, (20 - j) + F2)
        if ov: ovfs.append((j, ov))
        z[j + 1] = (V < 0).astype(np.int64)
    P = -(z[1] << 18)
    for j in range(2, 20): P = P + ((1 - z[j]) << (19 - j))
    return P, ovfs


def phase_charge(margin: int, rotations: int = 33) -> float:
    if margin <= 0:
        return 999.0
    eps = math.pi * margin / (2**64) / rotations
    return rotations * (0.56 * math.log2(1.0 / eps) + 5.3) / 4.0


def anf_summary(n_vars: int, care_x: np.ndarray, care_y: np.ndarray):
    """Analyze exact Boolean function on care set (conflicts, care size, min ANF degree via Mobius on 0-fill)."""
    mp = {}
    conflicts = 0
    for xv, yv in zip(care_x.tolist(), care_y.tolist()):
        if xv in mp and mp[xv] != yv:
            conflicts += 1
        mp[xv] = yv
    if conflicts > 0:
        return dict(conflicts=conflicts, care=len(mp))
    # Check which variables are actually essential (can two care inputs differ ONLY in bit b and have different y?)
    essential = []
    for b in range(n_vars):
        mask = 1 << b
        ess = any((xv ^ mask) in mp and mp[xv ^ mask] != yv for xv, yv in mp.items())
        if ess:
            essential.append(b)
    # Check constant / affine / deg-2 / deg-3 / deg-4 solvability on care set via GF(2) Gaussian elim!
    pts = sorted(mp.keys())
    ys = [mp[p] for p in pts]
    min_deg = None
    for d in range(n_vars + 1):
        # Build monomials of degree <= d
        mons = [m for m in range(1 << n_vars) if m.bit_count() <= d]
        # Solve over GF(2) using bit-packed rows (one integer per point? Better: one integer per monomial!)
        n_pts = len(pts)
        # Pack column j as int of length n_pts
        basis = {}
        for m in mons:
            col = 0
            for idx, p in enumerate(pts):
                if (p & m) == m:
                    col |= (1 << idx)
            while col:
                lsb = (col & -col).bit_length() - 1
                if lsb in basis:
                    col ^= basis[lsb]
                else:
                    basis[lsb] = col
                    break
        t = 0
        for idx, yv in enumerate(ys):
            if yv:
                t |= (1 << idx)
        while t:
            lsb = (t & -t).bit_length() - 1
            if lsb in basis:
                t ^= basis[lsb]
            else:
                break
        if t == 0:
            min_deg = d
            break
    return dict(conflicts=0, care=len(mp), total=1 << n_vars, essential=essential, min_anf_deg=min_deg)


def main():
    t0 = time.time()
    print("================ TRACK (a): EXACT NW.plan(L, C) SAVINGS & WIRE-BORROW TRUTH TABLES ================", flush=True)
    # 1. Exact NW.plan costs for C = 2, 3, 4, 5!
    print("NW.plan(L, C) exact reverse adder costs:", flush=True)
    for L in (2, 3, 4, 5, 6, 7, 8, 9):
        row_s = []
        for C in (2, 3, 4, 5, 6):
            p, cost = NW.plan(L, C)
            row_s.append(f"C={C}:{cost:5.2f}" if p is not None else f"C={C}:  N/A")
        print(f"  L={L}: " + " | ".join(row_s), flush=True)

    # Calculate exact MAIN savings from C=3 -> C=4 and C=3 -> C=5!
    bm_L = [7] * 13
    head_L = [7, 6, 5, 4]  # t = 13, 14, 15, 16 (len(tgt) = 10, 9, 8, 7, src[0]=ONE, cin=None -> L = n-3)
    tail_L = [7, 6, 6, 4, 3, 2]  # j = 1..6 (j=7 has L=0)
    for name, Ls in [("BM (13 rows)", bm_L), ("BM_t0..11 (12 rows)", [7] * 12), ("BM_HEAD (4 rows)", head_L), ("BM_TAIL (j=1..6)", tail_L)]:
        c3 = sum(NW.plan(L, 3)[1] for L in Ls)
        c4 = sum(NW.plan(L, 4)[1] for L in Ls)
        c5 = sum(NW.plan(L, 5)[1] for L in Ls)
        print(f"  {name:20s}: C=3 -> {c3:6.2f} T | C=4 -> {c4:6.2f} T (delta {c4-c3:+6.2f} T) | C=5 -> {c5:6.2f} T (delta {c5-c3:+6.2f} T)", flush=True)

    # 2. Load 3.13M domain cache!
    C = load_or_build_cache()
    x, k_route, q_in, dr_in, target, tol = C["x"], C["k_route"], C["q_in"], C["dr_in"], C["target"], C["tol"]
    off_u = offset(x).astype(np.uint64) << 61
    v_val = q_in - 128
    h_skip = correction()
    cx = np.array([0, 1, 2], dtype=np.int64)[np.maximum(0, k_route - 7)]

    # Build skip's exact (D, P, U, y) across all 3,133,452 inputs!
    D_skip = C["D18_a15"] ^ cx
    _, P_skip = div2_18_fast(q_in, D_skip, "s", "mux")
    U_skip = 2 * P_skip + h_skip[(P_skip >> 7) + 2048]
    # Also U_tapped (with skip/r160 default taps!)
    y_skip, r_skip = bm_opt.adjusted(q_in, U_skip, k_route, taps=bm_opt.DEFAULT_TAPS)
    y_raw, _ = skip_main(q_in, U_skip)

    # Check bit indexing of w1..w25 vs reg[2..23]!
    # In bm.py / endpoint.py: reg[2..23] holds (~y)[1..22], wait:
    # Let's check exact y bits: y is 26-bit integer (bits 0..25), y[25] = 1, y[24..1] are w24..w1?
    # Wait: in endpoint.py: word = reg[2:] (22 bits = w1..w22) + [z, w, M[0]] (w23, w24, w25)!
    # Wait: y has 26 bits (bit 0 = y&1 is w1, ..., bit 20 = w21 = reg[22], bit 21 = w22 = reg[23], bits 22,23,24 = w23,w24,w25, bit 25 = 1)!
    # Let's verify against formulae.w22(q21, q20, q19, q18, q17, q16, w21)!
    from formulae import w22 as f_w22
    # Evaluate w22 from bit 20 (reg[22]) and check against bit 21 (reg[23])!
    # Check both y>>20 / y>>21 and y>>19 / y>>20 to be 1000% sure of bit alignment!
    for shift_w21 in (20, 21, 19):
        w21_cand = (y_skip >> shift_w21) & 1
        w22_cand = (y_skip >> (shift_w21 + 1)) & 1
        # Check determinism of w22_cand from (v[1..6], w21_cand)!
        key7 = ((v_val >> 1) << 1) | w21_cand
        info7 = anf_summary(7, key7, w22_cand)
        print(f"  [Check bit alignment] shift={shift_w21} (w22=bit {shift_w21+1} from v[1..6]+bit {shift_w21}): {info7}", flush=True)

    # Now check w21 (shift=20, i.e., reg[22]!) from (v[0..6], w20 = bit 19 = reg[21])!
    # Check BOTH on y_skip (tapped) AND y_raw (untapped) AND on ALL possible U in [-2^19, 2^19-1]!
    print("\n--- Exact Truth Table of reg[22] (w21) from (v[0..6], reg[21] = w20) ---", flush=True)
    for shift_lo, name in [(19, "w21 = y[20] from (v[0..6], w20 = y[19])"), (20, "w22 = y[21] from (v[0..6], w21 = y[20])"), (18, "w20 = y[19] from (v[0..6], w19 = y[18])")]:
        x_in = (v_val << 1) | ((y_skip >> shift_lo) & 1)
        y_out = (y_skip >> (shift_lo + 1)) & 1
        info = anf_summary(8, x_in, y_out)
        print(f"  {name:44s}: {info}", flush=True)

    # Check if w21 also depends on (v[0..6], w20, w19) or (v[0..6], reg[21], reg[20])!
    x_9 = (v_val << 2) | ((y_skip >> 18) & 3)
    y_20 = (y_skip >> 20) & 1
    print(f"  w21 = y[20] from (v[0..6], y[19], y[18])    : {anf_summary(9, x_9, y_20)}", flush=True)

    # WAIT: Check exact bit positions of reg[22], reg[21], reg[20] in BM!
    # Let's check exact relationship between y and reg[2..23] in bm.py using K.Sim on 500 inputs?
    # Even simpler: in numeric.py:
    #   h = ((2^27 + u) // (2d)), y_after_t0 = 2*h + (v>=0) -> 19 bits (since 2^27/511 ~ 262,768 > 2^18; 2*h is ~2^19)
    #   Then 7 steps of BM_TAIL shift y left by 7 -> y is 26 bits (y in [2^25, 2^26 - 1], so bit 25 is ALWAYS 1!).
    #   reg[2..23] has 22 wires = bits 0..21 of y (w1..w22 in 1-based naming: w1 = y[0], ..., w21 = y[20] = reg[22], w22 = y[21] = reg[23], w23 = y[22], w24 = y[23], w25 = y[24], and y[25] == 1!).
    # Wait: check y.min(), y.max()!
    print(f"  y_skip range: [{y_skip.min()}, {y_skip.max()}] (bit 25 always 1: {np.all((y_skip >> 25) == 1)})", flush=True)

    # Check if reg[22] = y[20] is deterministic from (v[0..6], y[19]) on ALL possible (v, U in [-2^19, 2^19-1])!
    # For each v in 0..127, check y_min and y_max over U in [-2^19, 2^19-1]!
    v_all = np.arange(128, dtype=np.int64)
    d_all = 2 * (v_all + 128) + 1
    y_lo = ((1 << 27) - (1 << 19)) * 128 // d_all
    y_hi = ((1 << 27) + (1 << 19) - 1) * 128 // d_all
    max_span_y = int(np.max(y_hi - y_lo))
    straddle_20 = int(np.count_nonzero((y_lo >> 20) != (y_hi >> 20)))
    straddle_19 = int(np.count_nonzero((y_lo >> 19) != (y_hi >> 19)))
    print(f"  Worst-case ALL-U y_hi - y_lo = {max_span_y} (< 2^19 = {1<<19}!) | v straddling 2^20: {straddle_20}/128 | straddling 2^19: {straddle_19}/128", flush=True)

    # Check U[0] = slot collisions on (U[1..19], v[0..6]) across ALL 3,133,452 inputs!
    print("\n--- Exact 3.13M Collision Audit of U[0] (slot) from (U[1..19], v[0..6]) ---", flush=True)
    u19_s = (U_skip >> 1) & ((1 << 19) - 1)
    u0_s = U_skip & 1
    # 1. Collisions on U[1..19] alone
    mask_u = np.zeros(1 << 19, dtype=np.uint8)
    np.bitwise_or.at(mask_u, u19_s, np.uint8(1) << u0_s.astype(np.uint8))
    col_u_only = int(np.count_nonzero(mask_u == 3))
    # 2. Collisions on (U[1..19], v[0..6])!
    key_uv = (u19_s << 7) | v_val
    ord_uv = np.argsort(key_uv)
    ks = key_uv[ord_uv]; us = u0_s[ord_uv]
    col_uv = int(np.count_nonzero((ks[1:] == ks[:-1]) & (us[1:] != us[:-1])))
    # 3. Collisions on (U[1..19], v[0..6], F[0..2])!
    key_uvf = (key_uv << 3) | np.minimum(k_route, 7)
    ord_uvf = np.argsort(key_uvf)
    ksf = key_uvf[ord_uvf]; usf = u0_s[ord_uvf]
    col_uvf = int(np.count_nonzero((ksf[1:] == ksf[:-1]) & (usf[1:] != usf[:-1])))
    print(f"  skip U[0] collisions: on U[1..19] alone = {col_u_only} | on (U[1..19], v) = {col_uv} | on (U[1..19], v, F) = {col_uvf}", flush=True)

    # =========================================================================
    # TRACK (b): BM_TAIL MICRO-ARCHITECTURE ON 3.13M (skip U AND HYB K5 F6 U!)
    # =========================================================================
    print("\n================ TRACK (b): EXACT 3.13M BM_TAIL ABLATION (skip U & HYB K5 F6 U) ================", flush=True)
    # Build HYB(K=5, F1=6, r18, 1ms, b0) + D2_f1_dm1_s -> U_hyb!
    _, D19_h5, ov1 = _div1_hyb_f6_inline(q_in, dr_in, K=5, rows=18, cut_mode="1ms", bias_uK=0)
    assert not ov1
    P_h5, ov2 = _div2_d19_inline(q_in, D19_h5 ^ cx, mode="f1_dm1_s")
    assert not ov2
    U_h5 = 2 * P_h5 + h_skip[(P_h5 >> 7) + 2048]

    def bm_custom(q, u, j3_mode="mux", j6_low=0, j7_mode="exact"):
        d = 2 * q + 1
        v = (1 << 27) + u
        h = v // (2 * d)
        v = v - (2 * h + 1) * d
        y = 2 * h + (v >= 0)
        for i in range(1, 8):
            s = (v < 0).astype(np.int64)
            if i == 2:
                ref = s
            a = (d >> (i - 1)) & 1
            b = (d >> max(0, i - 2)) & 1
            if i == 1:
                c = s; p = 0
            elif i == 2:
                c = 1 - s; p = 0
            elif i == 3:
                if j3_mode == "mux":
                    c = np.where(s == ref, b, a)
                elif j3_mode == "dm1":
                    c = a  # v[1] (0-T cin, -2.5 T!)
                elif j3_mode == "dm2":
                    c = b  # v[0] (0-T cin, -2.5 T!)
                elif j3_mode == "aff":
                    c = (d >> 1) & 1 ^ s ^ ref  # v[0] ^ s ^ ref
                else:
                    raise ValueError(j3_mode)
                p = 0
            elif i <= 5:
                c = a; p = 0
            elif i == 6:
                if j6_low == 1:
                    # Drop bit 0 of reg at j=6 -> p=1, T = d>>7 = 1, cin = d[6] = v[5] (-2.0 T!)
                    c = (d >> 6) & 1; p = 1
                else:
                    c = a; p = 0
            else:  # i == 7
                if j7_mode == "exact":
                    c = (d >> 7) & 1; p = 1
                elif j7_mode == "const0":
                    # Drop j=7 carry completely (y = 2*y + (v >= 0) without updating v by j=7)!
                    c = 0; p = 2  # dummy, handled below
                else:
                    raise ValueError(j7_mode)
            if i == 7 and j7_mode == "const0":
                # Keep v unchanged? Wait: v_7 = v_6 - (1-2s)*(2 + 2*v6). Dropping j=7 means y_0 = (v_6_hi >= 0) = 1^s7!
                # Actually in hardware j=7 flips reg[2] by MAJ(1, reg[1]_f, v6). Dropping CCX leaves reg[2] ^= reg[1]_f ^ v6 (or reg[1]_f)!
                y = y * 2 + (((v >> 2) >= 0).astype(np.int64))
                continue
            v -= (1 - 2 * s) * (((d >> (i + p)) + c) << p)
            m = 1 << (10 - i)
            v = v & (m - 1)
            v = np.where(v >= (m >> 1), v - m, v)
            y = y * 2 + (v >= 0)
        return y

    # Evaluate BM_TAIL variants on BOTH skip U and HYB K5 F6 U (full 3,133,452 inputs, both exact fixed U and relaxed U[0]!)
    for u_name, U_arr in [("skip_U (563.5T front)", U_skip), ("HYB_K5_F6_dm1 (~490T front)", U_h5)]:
        print(f"\n  [{u_name}]", flush=True)
        for lbl, j3m, j6l, j7m, dt in [
            ("exact BM_TAIL (base)",     "mux", 0, "exact",   0.0),
            ("j6 low=1 (-2.0 T)",        "mux", 1, "exact",  -2.0),
            ("j3=dm1 (v1, -2.5 T)",      "dm1", 0, "exact",  -2.5),
            ("j3=dm2 (v0, -2.5 T)",      "dm2", 0, "exact",  -2.5),
            ("j3=dm1 + j6 low=1 (-4.5T)","dm1", 1, "exact",  -4.5),
        ]:
            y0 = bm_custom(q_in, U_arr & ~1, j3_mode=j3m, j6_low=j6l, j7_mode=j7m)
            y1 = bm_custom(q_in, (U_arr & ~1) | 1, j3_mode=j3m, j6_low=j6l, j7_mode=j7m)
            w0 = observable_lin(y0, k_route)
            w1 = observable_lin(y1, k_route)
            # Fixed U0 margin (exact_lp_3m)
            m0, wx0, _, _, _, _ = solve_lp_3m_exact(w0, k_route, target, tol, off_units=off_u)
            # Relaxed best-of-2 U[0] margin!
            e0 = ((w0.astype(np.uint64) << 28) + off_u - target).view(np.int64)
            e1 = ((w1.astype(np.uint64) << 28) + off_u - target).view(np.int64)
            med = int(np.median(e0))
            pick = np.abs(e1 - med) < np.abs(e0 - med)
            for _ in range(3):
                wb = np.where(pick, w1, w0)
                mr, wxr, dr, br, _, _ = solve_lp_3m_exact(wb, k_route, target, tol, off_units=off_u)
                # update pick
                lut_b = ((np.arange(2048, dtype=np.int64)[:, None] >> np.arange(11)[None, :]) & 1)
                L0, L1, L2 = lut_b @ dr[0:11], lut_b @ dr[11:22], lut_b @ dr[22:33]
                z0 = e0 + br + L0[w0 & 0x7FF] + L1[(w0 >> 11) & 0x7FF] + L2[(w0 >> 22) & 0x7FF]
                z1 = e1 + br + L0[w1 & 0x7FF] + L1[(w1 >> 11) & 0x7FF] + L2[(w1 >> 22) & 0x7FF]
                np1 = np.abs(z1) < np.abs(z0)
                if np.array_equal(np1, pick):
                    break
                pick = np1
            print(
                f"    {lbl:28s} | fixU0={m0:+11,d} ({phase_charge(m0):6.2f}T) | "
                f"relU0={mr:+11,d} ({phase_charge(mr):6.2f}T, wx={wxr+1}) | arith={dt:+4.1f}T",
                flush=True,
            )

    # =========================================================================
    # TRACK (c): DIV2 (< 230 T!) ON skip D18 & HYB K4/K5 D18/D19 (FULL 3.13M!)
    # =========================================================================
    print("\n================ TRACK (c): EXACT 3.13M DIV2 PARETO SCREEN (FULL 19-BIT P_19 -> 20-BIT U) ================", flush=True)
    # Test DIV2 modes on:
    #   1. skip D18 (CR a15, a16)
    #   2. HYB K4 F5 r17 (D18) & r18 (D19)
    #   3. HYB K5 F5 r17 (D18) & r18 (D19)
    #   4. HYB K4 F6 r18 (D19) & HYB K5 F6 r18 (D19)
    d2_tests = [
        ("CR_a15 D18 + D2_mux_s (243T)",        C["D18_a15"], 18, "mux", "s"),
        ("CR_a15 D18 + D2_mux_1ms (243T)",      C["D18_a15"], 18, "mux", "1ms"),
        ("CR_a15 D18 + D2_m17_s (241T)",        C["D18_a15"], 18, "m17", "s"),
        ("CR_a15 D18 + D2_m17_1ms (241T)",      C["D18_a15"], 18, "m17", "1ms"),
        ("CR_a16 D18 + D2_m17_s (241T)",        C["D18_a16"], 18, "m17", "s"),
        ("CR_a16 D18 + D2_m17_1ms (241T)",      C["D18_a16"], 18, "m17", "1ms"),
        ("CR_a16 D18 + D2_dm1_s (228T)",        C["D18_a16"], 18, "dm1", "s"),
        ("CR_a16 D18 + D2_dm1_1ms (228T)",      C["D18_a16"], 18, "dm1", "1ms"),
    ]
    for lbl, D_raw, Wd, d2m, j10 in d2_tests:
        _, P19 = div2_18_fast(q_in, D_raw ^ cx, j10_mode=j10, mode=d2m)
        U = 2 * P19 + h_skip[(P19 >> 7) + 2048]
        y0, _ = skip_main(q_in, U & ~1)
        y1, _ = skip_main(q_in, (U & ~1) | 1)
        w0 = observable_lin(y0, k_route); w1 = observable_lin(y1, k_route)
        m0, wx0, _, _, _, _ = solve_lp_3m_exact(w0, k_route, target, tol, off_units=off_u)
        # Relaxed best-of-2
        e0 = ((w0.astype(np.uint64) << 28) + off_u - target).view(np.int64)
        e1 = ((w1.astype(np.uint64) << 28) + off_u - target).view(np.int64)
        med = int(np.median(e0))
        pick = np.abs(e1 - med) < np.abs(e0 - med)
        for _ in range(3):
            wb = np.where(pick, w1, w0)
            mr, wxr, dr, br, _, _ = solve_lp_3m_exact(wb, k_route, target, tol, off_units=off_u)
            lut_b = ((np.arange(2048, dtype=np.int64)[:, None] >> np.arange(11)[None, :]) & 1)
            L0, L1, L2 = lut_b @ dr[0:11], lut_b @ dr[11:22], lut_b @ dr[22:33]
            z0 = e0 + br + L0[w0 & 0x7FF] + L1[(w0 >> 11) & 0x7FF] + L2[(w0 >> 22) & 0x7FF]
            z1 = e1 + br + L0[w1 & 0x7FF] + L1[(w1 >> 11) & 0x7FF] + L2[(w1 >> 22) & 0x7FF]
            np1 = np.abs(z1) < np.abs(z0)
            if np.array_equal(np1, pick):
                break
            pick = np1
        print(
            f"  {lbl:34s} | fixU0={m0:+11,d} ({phase_charge(m0):6.2f}T) | "
            f"relU0={mr:+11,d} ({phase_charge(mr):6.2f}T, wx={wxr+1})",
            flush=True,
        )

    print(f"\nProbe complete in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
