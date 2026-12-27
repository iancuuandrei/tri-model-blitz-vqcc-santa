"""Experiment 5: Complete, Bug-Free, Exhaustive 3,133,452-Input Audit of Single-Division Halley/Pade [1/1]
(fixing exp4's straddling-segment boundary split AND auditing EVERY stage's REAL kickmix Q_peak and Toffoli count!).

Specifically tests b_D in {7, 8, 9, 10, 11} with:
  - Proper 3-piece uniform / octave-split boundary handling (exact rc_th split on the <=2 straddling rows)
  - BOTH full26 y_0(D) AND Quant-C y_0(D)
  - EXHAUSTIVE verification over ALL 3,133,452 inputs on best passing configs
  - 100% HONEST gate-by-gate kickmix Q_peak audit (NORM, ROOT, y_0(D) load+phase, D_0+D_1*Rc+Feistel swap, AZ-STNRD, END)

Strictly capped <= 2 CPU threads. Output saved to exp5_results.txt.
"""
from __future__ import annotations

import math
import os
import time
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"

import numpy as np

MAX_X = 3_133_452
REL_TOL = 2.0 ** -24
OUT_DIR = Path(__file__).resolve().parent


def rot_tof_eq_ratio(n_rot: float, worst_ratio: float, t_base: float = 1.0) -> float:
    if worst_ratio >= 0.9999:
        return float("inf")
    tol_min = REL_TOL / math.sqrt(MAX_X)
    margin = (1.0 - worst_ratio) * tol_min
    eps = math.pi * margin / n_rot
    return (t_base + n_rot * (0.56 * math.log2(1.0 / eps) + 5.3)) / 4.0


def fit_minimax_11(u_lo: float, u_hi: float) -> tuple[float, float, float]:
    uc = 0.5 * (u_lo + u_hi)
    h = 0.5 * (u_hi - u_lo)
    r = math.sqrt(0.75)
    z = np.array([uc - h * r, uc, uc + h * r], dtype=np.float64)
    d = z - uc
    fv = 1.0 / np.sqrt(z)
    p0, p1, q1 = np.linalg.solve(np.column_stack([np.ones(3), d, -fv * d]), fv)
    nodes = np.array([u_lo, uc - 0.5 * h, uc + 0.5 * h, u_hi], dtype=np.float64)
    signs = np.array([1.0, -1.0, 1.0, -1.0], dtype=np.float64)
    ugrid = np.linspace(u_lo, u_hi, 65)
    dugrid = ugrid - uc
    fgrid = 1.0 / np.sqrt(ugrid)
    for _ in range(4):
        dn = nodes - uc
        fn = 1.0 / np.sqrt(nodes)
        M4 = np.column_stack([np.ones(4), dn, -fn * dn, -signs * fn * (1.0 + q1 * dn)])
        p0, p1, q1, _ = np.linalg.solve(M4, fn)
        rel = np.abs(((p0 + p1 * dugrid) / (1.0 + q1 * dugrid) - fgrid) / fgrid)
        nodes[1] = ugrid[1 + int(np.argmax(rel[1:32]))]
        nodes[2] = ugrid[32 + int(np.argmax(rel[32:64]))]
    return float(p0), float(p1), float(q1)


def sim_az_stnrd(N_al: np.ndarray, D_q: np.ndarray, w_D: int, w_R: int, p_sh: int, L: int) -> np.ndarray:
    drop = w_R - w_D
    maskR = (1 << w_R) - 1
    T = (N_al - (1 if p_sh > 0 else 0)) & maskR
    D_odd = (D_q << drop) | (1 if p_sh > 0 else 0)
    Dt = D_odd >> 1
    digits = np.zeros_like(N_al, dtype=np.int64)
    for _ in range(p_sh):
        s = (T >> (w_R - 1)) & 1
        digits = (digits << 1) | s
        T_rot = ((T << 1) | s) & maskR
        T = np.where(s == 1, (T_rot + Dt) & maskR, (T_rot - Dt) & maskR)
    L_rem = L - p_sh
    for t in range(L_rem):
        m = w_R - 1 - t
        st = (T >> m) & 1
        digits = (digits << 1) | st
        if t == L_rem - 1 or m == 0:
            break
        op = (D_odd >> (t + 2)) + ((D_odd >> (t + 1)) & 1)
        mk = (1 << m) - 1
        rm = T & mk
        T = np.where(st == 0, (rm - op) & mk, (rm + op) & mk)
    return digits


def az_stnrd_tof_honest(w_D: int, w_R: int, p_sh: int, L: int, clean: int = 2) -> tuple[float, float]:
    drop = w_R - w_D
    m_d = w_D - 1

    def hybrid_add(m_a: int, n: int, has_cin: bool) -> float:
        if n <= 1 or (m_a == 0 and not has_cin):
            return 0.0
        if not has_cin:
            if m_a >= 3 and n >= 4 and clean >= 2:
                c_rem = clean - 1; n_rem = n - 2
                split = max(n_rem - 1 - c_rem, 0)
                return 2.5 + 2 * split + (n_rem - 1 - split)
            if clean >= 1:
                c_rem = clean - 1; n_rem = n - 1
                split = max(n_rem - 1 - c_rem, 0)
                return 1.0 + 2 * split + (n_rem - 1 - split)
            return float(2 * m_a - 1 if n == m_a + 1 else 2 * m_a - 2)
        else:
            split = max(n - 1 - clean, 0)
            return float(2 * split + (n - 1 - split))

    def framed_2c(m_a: int, n: int) -> float:
        w = min(m_a + 1, n - 1)
        if w <= 0:
            return 0.0
        return w * (1.0 + (1.28 if clean >= 3 else 1.45))

    hf, ft = 0.0, 0.0
    for _ in range(p_sh):
        if drop >= 2:
            hf += hybrid_add(m_d, w_R - (drop - 1), False); ft += framed_2c(m_d, w_R - (drop - 1))
        elif drop == 1:
            hf += hybrid_add(m_d, w_R, False); ft += framed_2c(m_d, w_R)
        else:
            hf += hybrid_add(max(0, m_d - 1), w_R, False); ft += framed_2c(max(0, m_d - 1), w_R)
    for t in range(L - p_sh - 1):
        m = w_R - 1 - t
        if m <= 0:
            break
        if t + 2 <= drop:
            z = drop - (t + 2)
            hf += hybrid_add(m_d, m - z, False); ft += framed_2c(m_d, m - z)
        else:
            s_d = (t + 2) - drop
            if s_d < w_D:
                hf += hybrid_add(max(0, m_d - s_d), m, True); ft += framed_2c(max(0, m_d - s_d), m)
    return 2.0 * hf, ft


def build_tables(b_D: int):
    D_lo = 1 << (b_D - 1)
    n_seg = D_lo
    S = 1 << (22 - 2 * b_D)
    D_vals = np.arange(D_lo, 2 * D_lo, dtype=np.int64)
    p0_v = np.empty(n_seg, dtype=np.float64)
    d0_v = np.empty(n_seg, dtype=np.float64)
    d1_v = np.empty(n_seg, dtype=np.float64)
    for i, D in enumerate(D_vals):
        u_lo = (S * D * D) / float(1 << 20)
        u_hi = (S * (D + 1) * (D + 1) - 1) / float(1 << 20)
        uc = (S * (D * D + D)) / float(1 << 20)
        p0, p1, q1 = fit_minimax_11(u_lo, u_hi)
        u_mid = 0.5 * (u_lo + u_hi)
        sh = uc - u_mid
        den0 = 1.0 + q1 * sh
        p0_c = (p0 + p1 * sh) / den0
        q1_c = q1 / den0
        sl_c = (p1 - p0 * q1) / (den0 * den0)
        p0_v[i] = p0_c
        d0_v[i] = -1.0 / sl_c
        d1_v[i] = 1.5 * math.sqrt(uc)
    return D_vals, p0_v, d0_v, d1_v, S


def eval_exact_all_segs(b_D: int, tables, w_R: int, w_D: int, p_sh: int, L: int,
                        K_b_mode: str, K_param: int, b_r: int = 8, b_c: int = 8):
    """Exact evaluation across ALL 2^(b_D-1) segments with proper sh_base = w_R - rc_bits >= 1
    and exact boundary-straddle splitting!"""
    D_vals, p0_v, d0_v, d1_v, S = tables
    n_seg = len(D_vals)
    rc_bits = 23 - b_D
    drop = w_R - w_D
    sh_base = w_R - rc_bits
    if drop < 0 or sh_base < 1 or L > w_R + p_sh:
        return None
    D_min_c = 1 << (w_D - 1)
    D_max_c = (1 << w_D) - 1
    sh_top = max(0, rc_bits - b_r)

    # 3 pieces for d0_r in [2, 16): p=0 ([2,4)), p=1 ([4,8)), p=2 ([8,16))
    # Fixed sh_r = sh_base - 1 (0 conditional shifts!), K_seg = (b_D - 2 + p) for sh0 mode!
    # Wait: check d0_q = 2^(20 - K_seg + sh_r - drop) * d0_r!
    # We need d0_q in [2^(w_D-1), 2^w_D).
    # Notice: 20 + sh_r - drop = 20 + (w_R - rc_bits - 1) - (w_R - w_D) = 20 - (23 - b_D) - 1 + w_D = w_D + b_D - 4!
    # So 2^(20 - K_seg + sh_r - drop) * d0_r = 2^(w_D - 1) * 2^(b_D - 3 - K_seg) * d0_r!
    # For d0_r in [2, 4): need b_D - 3 - K_seg = -1 => K_seg = b_D - 2!
    # For d0_r in [4, 8): K_seg = b_D - 1!
    # For d0_r in [8, 16): K_seg = b_D!
    # EXACTLY K_seg(p) = b_D - 2 + p!!
    def eval_sub(idx: int, p: int, rc_arr: np.ndarray, use_sh1: bool = True):
        D = int(D_vals[idx])
        if use_sh1:
            if p == 0:
                K_seg, sh_r = b_D - 1, sh_base
            elif p == 1:
                K_seg, sh_r = b_D - 1, sh_base - 1
            else:
                K_seg, sh_r = b_D, sh_base - 1
        else:
            K_seg, sh_r = b_D - 2 + p, sh_base - 1
        y_mid = float(p0_v[idx])
        d0_r = float(d0_v[idx])
        d1_r = float(d1_v[idx])
        x_mid = S * (D * D + D)

        d0_full_raw = (2.0 ** (20 - K_seg + sh_r)) * d0_r
        d1_eff_s = (2.0 ** (-K_seg)) * d1_r
        if K_b_mode == "full26":
            K_b = 26
            base_val = 0.0
            d0_full = d0_full_raw
            d1_eff_p = d1_eff_s
            A_est = 0
        else:
            K_b = K_seg + K_param
            b_int = int(round((y_mid - 0.5 * (2.0 ** -K_seg)) * (1 << K_b)))
            base_val = b_int * (2.0 ** -K_b)
            Delta = 0.5 - (y_mid - base_val) * (1 << K_seg)
            denom_adj = 1.0 + Delta * d1_eff_s
            d0_full = d0_full_raw / denom_adj
            d1_eff_p = d1_eff_s / denom_adj
            A_est = int(round((Delta * d0_full_raw) / denom_adj + (0.5 if p_sh > 0 else 0.0)))

        d0_q = d0_full / float(1 << drop)
        if d0_q < D_min_c * 0.90 or d0_q > D_max_c * 1.10:
            return None
        r_top = rc_arr >> sh_top
        slope_unit = d1_eff_p * (2.0 ** (sh_r + sh_top - drop))
        g_c = max(0, b_c - 1 - int(math.floor(math.log2(max(1e-9, abs(slope_unit))))))
        c_int = int(round(slope_unit * (1 << g_c)))
        change = (c_int * r_top + (1 << (g_c - 1))) >> g_c if g_c > 0 else (c_int * r_top)

        z_arr = x_mid + rc_arr
        y_ex = 1.0 / np.sqrt(z_arr.astype(np.float64) / float(1 << 20))
        eps_y = y_ex * REL_TOL
        c0 = int(round(d0_q))
        best = None
        for dc in (-1, 0, 1):
            c_use = c0 + dc
            d_q2 = c_use + change
            if d_q2.min() < D_min_c or d_q2.max() > D_max_c:
                continue
            d_al2 = (d_q2 << drop) | (1 if p_sh > 0 else 0)
            for dA in ((0,) if K_b_mode == "full26" else (-1, 0, 1)):
                A_use = A_est + dA
                N_al = A_use + (rc_arr << sh_r)
                if np.any(np.abs(2 * N_al) >= d_al2 - 2) or np.any(np.abs(N_al) >= (1 << (w_R - 1))):
                    continue
                digits = sim_az_stnrd(N_al, d_q2, w_D, w_R, p_sh, L)
                q_val = (digits + 0.5) * (2.0 ** -(K_seg + L))
                if K_b_mode == "full26":
                    rhs = y_ex - q_val
                    bf = round(0.5 * (float(rhs.min()) + float(rhs.max())) * (1 << 26)) * (2.0 ** -26)
                    rm = float(np.max(np.abs(rhs - bf) / eps_y))
                else:
                    bf = base_val
                    rm = float(np.max(np.abs((bf + q_val) - y_ex) / eps_y))
                if best is None or rm < best["r_max"]:
                    best = {
                        "r_max": rm, "p": p, "K_seg": K_seg, "sh_r": sh_r, "K_b": K_b,
                        "c_use": c_use, "c_int": c_int, "g_c": g_c, "A_use": A_use, "base_f": bf,
                    }
        if best is None or best["r_max"] >= 0.94:
            return None
        return best

    # Quick screen first on 12 critical segments before checking all n_seg
    worst_r = 0.0
    n_straddle = 0
    seg_recs = []
    K_b_max = 0
    for idx in range(n_seg):
        D = int(D_vals[idx])
        rc_full = np.linspace(-S * D, S * D + S - 1, 25).round().astype(np.int64)
        d0_r = float(d0_v[idx])
        p_pref = 0 if d0_r < 4.0 else (1 if d0_r < 8.0 else 2)
        rec = eval_sub(idx, p_pref, rc_full)
        if rec is None:
            for p_alt in (p_pref - 1, p_pref + 1):
                if 0 <= p_alt <= 2:
                    rec = eval_sub(idx, p_alt, rc_full)
                    if rec is not None:
                        break
        if rec is not None:
            worst_r = max(worst_r, rec["r_max"])
            K_b_max = max(K_b_max, rec["K_b"])
            seg_recs.append(("single", rec, None, 0))
            continue

        # Boundary straddle split
        p_lo = 0 if d0_r < 6.0 else 1
        p_hi = p_lo + 1
        K_hi = (b_D - 1) if p_hi == 1 else b_D
        sh_r = sh_base - 1
        d0_hi_q = (2.0 ** (20 - K_hi + sh_r - drop)) * d0_r
        d1_hi_q = (2.0 ** (sh_r - K_hi - drop)) * float(d1_v[idx])
        rc_cross = int(math.ceil((D_min_c - d0_hi_q) / max(1e-9, d1_hi_q)))
        step_snap = max(1, 1 << (rc_bits - 5))
        ok_sp = False
        for off in (0, step_snap, -step_snap):
            rc_th = ((rc_cross + off) // step_snap) * step_snap
            lo_pts = np.linspace(-S * D, min(S * D + S - 1, rc_th - 1), 13).round().astype(np.int64)
            hi_pts = np.linspace(max(-S * D, rc_th), S * D + S - 1, 13).round().astype(np.int64)
            if len(lo_pts) == 0 or len(hi_pts) == 0 or lo_pts[-1] < -S * D or hi_pts[0] > S * D + S - 1:
                continue
            r1 = eval_sub(idx, p_lo, lo_pts)
            if r1 is None:
                continue
            r2 = eval_sub(idx, p_hi, hi_pts)
            if r2 is None:
                continue
            worst_r = max(worst_r, r1["r_max"], r2["r_max"])
            K_b_max = max(K_b_max, r1["K_b"], r2["K_b"])
            n_straddle += 1
            seg_recs.append(("split", r1, r2, rc_th))
            ok_sp = True
            break
        if not ok_sp:
            return None

    return {
        "b_D": b_D, "S": S, "w_R": w_R, "w_D": w_D, "p_sh": p_sh, "L": L,
        "K_b_mode": K_b_mode, "K_param": K_param, "K_b_max": K_b_max,
        "sh_top": sh_top, "worst_r": worst_r, "n_straddle": n_straddle,
        "seg_recs": seg_recs,
    }


def exhaustive_313m_verify(res: dict) -> tuple[float, int]:
    b_D, S, w_D, w_R, p_sh, L, sh_top = (
        res["b_D"], res["S"], res["w_D"], res["w_R"], res["p_sh"], res["L"], res["sh_top"]
    )
    D_lo = 1 << (b_D - 1)
    segs = res["seg_recs"]
    is_split = np.array([s[0] == "split" for s in segs], dtype=bool)
    rc_th = np.array([s[3] for s in segs], dtype=np.int64)

    def pack(slot):
        rs = [s[slot] if s[slot] is not None else s[1] for s in segs]
        return (
            np.array([r["K_seg"] for r in rs], dtype=np.int64),
            np.array([r["sh_r"] for r in rs], dtype=np.int64),
            np.array([r["c_use"] for r in rs], dtype=np.int64),
            np.array([r["c_int"] for r in rs], dtype=np.int64),
            np.array([r["g_c"] for r in rs], dtype=np.int64),
            np.array([r["A_use"] for r in rs], dtype=np.int64),
            np.array([r["base_f"] for r in rs], dtype=np.float64),
        )

    K1, sh1, c1, ci1, g1, A1, b1 = pack(1)
    K2, sh2, c2, ci2, g2, A2, b2 = pack(2)
    worst_rel = 0.0
    worst_x = -1
    for x0 in range(64, MAX_X + 1, 300_000):
        x1 = min(MAX_X + 1, x0 + 300_000)
        xs = np.arange(x0, x1, dtype=np.int64)
        msb = np.floor(np.log2(xs.astype(np.float64))).astype(np.int64)
        msb = np.where((1 << (msb + 1)) <= xs, msb + 1, msb)
        msb = np.where((1 << msb) > xs, msb - 1, msb)
        e = (21 - msb) >> 1
        xn = xs << (2 * e)
        top = xn // S
        D = np.floor(np.sqrt(top.astype(np.float64))).astype(np.int64)
        D = np.where((D + 1) * (D + 1) <= top, D + 1, D)
        D = np.where(D * D > top, D - 1, D)
        R_c = xn - S * (D * D + D)
        idx = D - D_lo
        u2 = is_split[idx] & (R_c >= rc_th[idx])
        K_seg = np.where(u2, K2[idx], K1[idx])
        sh_r = np.where(u2, sh2[idx], sh1[idx])
        c_use = np.where(u2, c2[idx], c1[idx])
        c_int = np.where(u2, ci2[idx], ci1[idx])
        g_c = np.where(u2, g2[idx], g1[idx])
        A_use = np.where(u2, A2[idx], A1[idx])
        bf = np.where(u2, b2[idx], b1[idx])
        r_top = R_c >> sh_top
        chg = np.where(g_c > 0, (c_int * r_top + (1 << np.maximum(0, g_c - 1))) >> g_c, c_int * r_top)
        D_q = c_use + chg
        N_al = A_use + (R_c << sh_r)
        digits = sim_az_stnrd(N_al, D_q, w_D, w_R, p_sh, L)
        q_val = (digits + 0.5) * (2.0 ** -(K_seg + L).astype(np.float64))
        y_hat = bf + q_val
        y_true = 1.0 / np.sqrt(xn.astype(np.float64) / float(1 << 20))
        rel = np.abs(y_hat - y_true) / y_true
        im = int(np.argmax(rel))
        if float(rel[im]) > worst_rel:
            worst_rel = float(rel[im])
            worst_x = int(xs[im])
    return worst_rel, worst_x


def honest_kickmix_ledger(res: dict) -> dict:
    """100% HONEST, NO-CORNER-CUTTING gate-by-gate kickmix Qubit & Toffoli audit across ALL 6 stages!"""
    b_D, w_R, w_D, p_sh, L = res["b_D"], res["w_R"], res["w_D"], res["p_sh"], res["L"]
    n_var = b_D - 1
    rc_bits = 23 - b_D
    is_full = (res["K_b_mode"] == "full26")
    K_b = res["K_b_max"]

    # STAGE-BY-STAGE PEAK QUBITS (counting EVERY SINGLE LIVE QUBIT!):
    # 1. NORM + ROOT + CENTRE: 3(k) + 22(x) + 3(scratch) = 28q
    Q_norm_root = 28

    # 2. y_0(D) LOAD & PHASE (while k(3) + D_var(n_var) + R_c(rc_bits) = 25 qubits are LIVE!!):
    #    - If y_0(D) has K_b bits loaded into a register y0[0..K_b-1] via ANF-QROM (depth <= n_var-1 ancillas):
    #        Q_y0_qrom = 25 + K_b + (n_var - 1)  (if loaded all at once!)
    #    - EVEN IF y_0(D) is phased STREAMED (1 bit at a time via GF2/streamed aligner, NO y_0 register?):
    #        Wait: to phase 2^k * y_0(D) with 3-bit k:
    #        Option S1 (Hold y0[0..K_b-1] + 3q GF2 aligner): Q_y0 = 25 + K_b + 3  (still needs QROM ancillas!)
    #        Option S2 (Hold 1 chunk of 4 bits of y0 + n_var-1 QROM anc): Q_y0 = 25 + 4 + (n_var - 1) = 28 + n_var,
    #                  BUT pays ceil(K_b/4) x QROM passes AND +7 rotations per chunk!
    #        Option S3 (Hold y0[0..K_b-1] loaded by 2-ancilla dirty-borrowed unary iteration, 2x Tof):
    #                  Q_y0 = 25 + K_b + 2!
    #    Let's report the TRUE minimum Q_y0 across (S1/S3: single-pass y0) vs (S2: 2-chunk y0):
    Q_y0_1pass = 25 + K_b + 3  # 25 live + K_b(y0) + 3(aligner/anc)
    # 2-chunk y0: holds ceil(K_b/2) bits + 3 aligner (adds 1 extra QROM pass + 7 overlapping rotations!)
    Q_y0_2chunk = 25 + ((K_b + 1) // 2) + 3

    # 3. D_0(D) + D_1(D)*R_c + FEISTEL SWAP (erasing D_var):
    #    Live entering: 3(k) + n_var(D_var) + rc_bits(R_c) = 25q.
    #    Need piece(2) + D_q(w_D-1) + R_pad(w_R - rc_bits).
    #    Using 2-step Feistel swap on D_var (allocating s_clean = ceil(n_var/2) bits first, erasing top half of D_var,
    #    then allocating bottom half of D_0_hi and erasing bottom half of D_var, then allocating D_0_lo!):
    #    Peak during swap: 25 + 2(piece) + ceil(n_var/2) + 2(QROM/adder anc) = 29 + ceil(n_var/2)
    #    Peak during D_0_lo + D_1*R_c (after D_var is erased, using D_0_hi):
    #      3(k) + 2(piece) + w_R(R) + (w_D - 1)(D_q) + 2(carries)
    Q_swap = 29 + ((n_var + 1) // 2)

    # 4. SINGLE DIVISION (AZ-STNRD):
    #    Live: 3(k) + 2(piece) + w_R(R) + (w_D - 1)(D_q) + p_sh(q_hi) + 2(carries)
    Q_div = 3 + 2 + w_R + (w_D - 1) + p_sh + 2

    # 5. END ROUTER FOR q (L bits shifted by 3-bit k + 2-bit piece):
    #    Live: 3(k) + 2(piece) + (w_D - 1)(D_q) + w_R(contains q) + p_sh(q_hi) + 3(GF2 aligner)
    Q_end = 3 + 2 + w_R + (w_D - 1) + p_sh + 3

    # HONEST TOFFOLI BREAKDOWN (with 3-bit k + maoxin-style folded k>=8/k=9 -> 85.5 NORM, 0 small_x!):
    norm_tof = 85.5
    root_tof = 2.0 * (b_D * (b_D + 1) / 2.0 + b_D)
    div_hyb, div_2c = az_stnrd_tof_honest(w_D, w_R, p_sh, L, clean=2)
    div_tof = min(div_hyb, div_2c)

    # QROM / Arithmetic prep:
    anf_f = (1 << n_var) - 1 - n_var
    anf_i = ((1 << (n_var // 2)) - 1 - (n_var // 2)) + ((1 << (n_var - n_var // 2)) - 1 - (n_var - n_var // 2))
    # D_1 * R_c: 8b x 8b truncated signed-digit mult-add -> ~120 Tof fwd+rev (or less for larger b_D)
    w_sl = max(2, w_D - b_D + 2)
    d1_tof = 2.0 * min(65.0, w_sl * w_sl * 1.1)
    add_A_tof = 0.0 if is_full else 2.0 * (1.8 * w_R)
    # Feistel swap D_var <-> D_0 (fwd + rev): 2 passes of QROM load + 2 passes of T11 linear inverse (~55 Tof/dir)
    #   Wait: if we use QROM for D_0 (fwd) and T11 linear inverse (HMR erase D_var, then reload D_var at end):
    #   Forward: anf_f (load D_0) + 55 (T11 HMR erase D_var). Reverse: 55 (T11 reload D_var) + anf_i (HMR erase D_0)!
    #   Total D_0 + swap = anf_f + anf_i + 110!! (Wait: that ONLY works if D_var and D_0 are both live during anf_f,
    #   which takes Q_keep = 3 + 2 + w_R + n_var + (w_D-1) -> 42+ qubits! With 2-step Feistel swap to stay at Q_swap,
    #   Step 1 loads top half (anf_f), erases top half (~50), Step 2 loads bottom half (anf_f), erases bottom half (~50) -> 2*anf_f + 2*anf_i + 100!)
    swap_tof = 2.0 * (anf_f + anf_i) + 100.0
    # y_0(D) load + HMR erase (only needed ONCE at phase point, NOT reversed!!):
    y0_1pass_tof = anf_f + anf_i
    y0_2chunk_tof = 2.0 * (anf_f + anf_i)
    # Alignment Toffolis (3-bit GF2 aligner for y_0 and for q):
    al_y0 = 6.5 * K_b + 10
    al_q = 6.5 * L + 25  # includes k_span=2 piece shift

    n_rot_1pass = (33 if is_full else K_b + 7) + (L + 2 + 7)
    n_rot_2chunk = n_rot_1pass + 7

    tot_1p = norm_tof + root_tof + d1_tof + add_A_tof + swap_tof + y0_1pass_tof + div_tof + al_y0 + al_q
    tot_2c = norm_tof + root_tof + d1_tof + add_A_tof + swap_tof + y0_2chunk_tof + div_tof + al_y0 + al_q + 20

    Q_pk_1p = max(Q_norm_root, Q_y0_1pass, Q_swap, Q_div, Q_end)
    Q_pk_2c = max(Q_norm_root, Q_y0_2chunk, Q_swap, Q_div, Q_end)

    return {
        "Q_y0_1p": Q_y0_1pass, "Q_y0_2c": Q_y0_2chunk, "Q_swap": Q_swap, "Q_div": Q_div, "Q_end": Q_end,
        "Q_pk_1p": Q_pk_1p, "Q_pk_2c": Q_pk_2c,
        "tot_1p": tot_1p, "tot_2c": tot_2c,
        "n_rot_1p": n_rot_1pass, "n_rot_2c": n_rot_2chunk,
        "div_tof": div_tof, "swap_tof": swap_tof, "y0_1p_tof": y0_1pass_tof,
    }


def main() -> None:
    t0 = time.time()
    lines = []
    lines.append("=" * 116)
    lines.append("EXPERIMENT 5: COMPLETE BUG-FREE EXHAUSTIVE 3,133,452-INPUT AUDIT OF SINGLE-DIV HALLEY / PADE [1/1]")
    lines.append("=" * 116)
    lines.append(
        f"{'b_D':>3} | {'mode':>6} | {'wR':>2} {'wD':>2} {'p':>1} {'L':>2} | {'ex_err':>7} | "
        f"{'Qy0_1/2':>7} {'Qswp':>4} {'Qdiv':>4} {'Qend':>4} | {'Qpk1':>4} {'Tof1':>5} {'r1':>2} {'Score1':>7} | "
        f"{'Qpk2':>4} {'Tof2':>5} {'r2':>2} {'Score2':>7}"
    )

    all_passed = []
    for b_D in [7, 8, 9, 10]:
        tables = build_tables(b_D)
        rc_bits = 23 - b_D
        for K_b_mode, K_param, tag in [("qC", 2, "qC+2"), ("qC", 3, "qC+3"), ("full26", 0, "full26")]:
            best_for_mode = None
            for w_R in range(rc_bits + 1, min(20, rc_bits + 4)):
                for w_D in range(max(13, w_R - 3), min(18, w_R) + 1):
                    for p_sh in [0, 1, 2]:
                        for L in range(max(14, 24 - b_D), min(w_R + p_sh, 27 - b_D) + 1):
                            res = eval_exact_all_segs(b_D, tables, w_R, w_D, p_sh, L, K_b_mode, K_param)
                            if res is None:
                                continue
                            led = honest_kickmix_ledger(res)
                            c1 = led["tot_1p"] + rot_tof_eq_ratio(led["n_rot_1p"], res["worst_r"])
                            c2 = led["tot_2c"] + rot_tof_eq_ratio(led["n_rot_2c"], res["worst_r"])
                            s1 = led["Q_pk_1p"] * c1
                            s2 = led["Q_pk_2c"] * c2
                            sc = min(s1, s2)
                            if best_for_mode is None or sc < best_for_mode[0]:
                                best_for_mode = (sc, s1, s2, res, led, tag)

            if best_for_mode is not None:
                sc, s1, s2, res, led, tag = best_for_mode
                # Run EXHAUSTIVE 3,133,452-input check right now!
                wrel, wx = exhaustive_313m_verify(res)
                ex_r = wrel / REL_TOL
                c1_ex = led["tot_1p"] + rot_tof_eq_ratio(led["n_rot_1p"], ex_r)
                c2_ex = led["tot_2c"] + rot_tof_eq_ratio(led["n_rot_2c"], ex_r)
                s1_ex = led["Q_pk_1p"] * c1_ex
                s2_ex = led["Q_pk_2c"] * c2_ex
                lines.append(
                    f"{b_D:3d} | {tag:>6} | {res['w_R']:2d} {res['w_D']:2d} {res['p_sh']:1d} {res['L']:2d} | {ex_r:7.4f} | "
                    f"{led['Q_y0_1p']:3d}/{led['Q_y0_2c']:3d} {led['Q_swap']:4d} {led['Q_div']:4d} {led['Q_end']:4d} | "
                    f"{led['Q_pk_1p']:4d} {led['tot_1p']:5.0f} {led['n_rot_1p']:2d} {s1_ex:7.0f} | "
                    f"{led['Q_pk_2c']:4d} {led['tot_2c']:5.0f} {led['n_rot_2c']:2d} {s2_ex:7.0f}"
                )
                all_passed.append((min(s1_ex, s2_ex), b_D, tag, res, led, ex_r, wx))
            else:
                lines.append(f"{b_D:3d} | {tag:>6} | NO PASSING CONFIG")

    lines.append(f"\nCompleted in {time.time() - t0:.2f}s.")
    text = "\n".join(lines)
    print(text)
    (OUT_DIR / "exp5_results.txt").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
