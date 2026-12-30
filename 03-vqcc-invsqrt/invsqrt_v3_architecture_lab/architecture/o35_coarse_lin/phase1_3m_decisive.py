# SPDX-License-Identifier: Apache-2.0
"""Decisive FULL 3,133,452-Input Exact Verification of ALL Surviving Phase 1 Candidates:
  1. m=6 DIV1_lin P_19 (step=4) & P_20 (with RAW + t=0 delayed-U[0] taps!)
  2. m=6 j6_1 Continued-Root P_20 (L=7, L=8) & P_19 (L=5, L=6, L=7)
  3. m=5 FIXED DIV1_lin (r1=20, D=21b -> r2=21/20, P=21b/20b) & CR(a=1) (r1=19, D=20b -> r2=20/19)
     with realistic L in {7, 8, 9} across ALL 3,133,452 inputs (x >= 4)!
"""
from __future__ import annotations

import os, sys, time, json
for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

from pathlib import Path
from math import log2, pi
import numpy as np
from scipy.optimize import linprog

HERE = Path(__file__).resolve().parent
ARCH = HERE.parent
COUNCIL = ARCH / "council58"
SHORT = ARCH / "neon58_short"
O35LIN = ARCH / "o35_lin_sub58"
CURVE = ARCH / "o35_curve"
for _p in (COUNCIL, COUNCIL / "engine", COUNCIL / "engine/vendor", SHORT, O35LIN, CURVE, HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import explore_short as E
import test_centered as T_mod
import full_domain_verify as FD
from phase1_screen import _wrap, check_o35_end_invariants, SN0, MAX_X
from phase1_ub_screen import div1_lin_m6_param
from phase1_coarse_screen import div2_m6_rows
from phase1_coarse_v2 import h_taylor_centered_m6
from phase1_fast_all import build_u


def solve_lp_fast(w, ref_arr, tol, n_rot=33, bias_zero=True, max_it=12):
    """Exact 1e9-scaled cutting-plane LP on ALL inputs (3.13M), optimized for speed (~2.5s!)."""
    err = ((w.astype(np.uint64) << 28) - ref_arr).view(np.int64)
    bits = list(range(33 - n_rot, 33))
    n_vars = len(bits) + (0 if bias_zero else 1)
    S = 1e9
    raw_sl = tol - np.abs(err)
    rng = np.random.default_rng(42)
    idx = np.unique(np.concatenate([
        np.arange(0, min(300, len(w))),
        np.argpartition(raw_sl, min(1000, len(w) - 1))[:min(1000, len(w))],
        rng.integers(0, len(w), min(1500, len(w))),
    ]))
    c_obj = np.zeros(n_vars + 1); c_obj[-1] = -1.0
    min_slack = -10**18; min_i = -1; d_int = None; bias_int = 0

    for _ in range(max_it):
        cols = [((w[idx] >> b) & 1).astype(np.float64) for b in bits]
        if not bias_zero:
            cols.append(np.ones(len(idx)))
        A_sub = np.column_stack(cols)
        A_ub = np.vstack([
            np.column_stack([A_sub, np.ones(len(idx))]),
            np.column_stack([-A_sub, np.ones(len(idx))]),
        ])
        b_ub = np.concatenate([(tol[idx] - err[idx]) / S, (tol[idx] + err[idx]) / S])
        res = linprog(c_obj, A_ub=A_ub, b_ub=b_ub, bounds=(-1e5, 1e5), method="highs")
        if not res.success:
            return -10**18, 999.0, -1, None, 0
        sol = res.x * S
        lp_M = float(sol[-1])
        d_int = np.rint(sol[:len(bits)]).astype(np.int64)
        bias_int = 0 if bias_zero else int(round(sol[len(bits)]))
        if lp_M < -5e8:
            return int(lp_M), 999.0, -1, d_int, bias_int
        pred = np.full(len(w), bias_int, dtype=np.int64)
        for kb, b in enumerate(bits):
            pred += ((w >> b) & 1).astype(np.int64) * d_int[kb]
        slack = tol - np.abs(err + pred)
        min_i = int(np.argmin(slack))
        min_slack = int(slack[min_i])
        if lp_M - min_slack < 20000.0:
            break
        worst_idx = np.argpartition(slack, 300)[:300]
        new_idx = np.union1d(idx, worst_idx)
        if len(new_idx) == len(idx):
            break
        idx = new_idx

    if min_slack <= 0:
        return min_slack, 999.0, min_i + 1, d_int, bias_int
    charge = (n_rot / 4.0) * (0.56 * log2((2**64) * n_rot / (pi * min_slack)) + 5.3) + 0.25
    return min_slack, charge, min_i + 1, d_int, bias_int


def eval_rel_fast(w0, w1, ref_arr, tol):
    mr0, cr0, wx0, d, bias = solve_lp_fast(w0, ref_arr, tol)
    if d is None:
        e0 = ((w0.astype(np.uint64) << 28) - ref_arr).view(np.int64)
        e1 = ((w1.astype(np.uint64) << 28) - ref_arr).view(np.int64)
        wb = np.where(np.abs(e1) < np.abs(e0), w1, w0)
        m2, ch2, wx2, d, bias = solve_lp_fast(wb, ref_arr, tol)
        if d is None:
            return mr0, cr0, m2, ch2, wx2
        best_m, best_ch, best_wx = m2, ch2, wx2
    else:
        best_m, best_ch, best_wx = mr0, cr0, wx0

    for _ in range(2):
        sl = []
        for wc in (w0, w1):
            err = ((wc.astype(np.uint64) << 28) - ref_arr).view(np.int64)
            pred = np.full(len(wc), bias, dtype=np.int64)
            for b in range(33):
                pred += ((wc >> b) & 1).astype(np.int64) * d[b]
            sl.append(tol - np.abs(err + pred))
        wb = np.where(sl[1] > sl[0], w1, w0)
        m2, ch2, wx2, d2, bias2 = solve_lp_fast(wb, ref_arr, tol)
        if m2 > best_m:
            best_m, best_ch, best_wx, d, bias = m2, ch2, wx2, d2, bias2
        else:
            break
    return mr0, cr0, best_m, best_ch, best_wx


def eval_m6_full(label, q, k, P_raw, step_bits, L_eff, mode, scale_mode, off, ub_u, ref_arr, tol):
    P_bits = 21 - step_bits
    B = P_bits - L_eff
    hn = 1 << (B - 1)
    if scale_mode == "p_xor":
        P = P_raw ^ np.where(k <= 7, 0, k - 7); tag = np.zeros_like(k)
    elif scale_mode == "u_tag":
        P = P_raw; tag = np.where(k <= 7, 0, np.where(k == 8, 1, 3))
    elif scale_mode == "u0_p0":
        P = P_raw ^ (k == 9).astype(np.int64); tag = (k >= 8).astype(np.int64)
    T = P >> L_eff
    H_tab = h_taylor_centered_m6(step_bits, L_eff, mode=mode, u_bias=ub_u)
    H_tab, Hv, u0, u1 = build_u(P, T, H_tab, step_bits, off, tag, hn)
    w0 = np.empty(MAX_X, np.int64); w1 = np.empty(MAX_X, np.int64)
    for lo in range(0, MAX_X, 262144):
        sl = slice(lo, min(MAX_X, lo + 262144))
        y0, _ = E.main_m(q[sl], u0[sl], 6); w0[sl] = T_mod.obs_standard(y0, k[sl])
        y1, _ = E.main_m(q[sl], u1[sl], 6); w1[sl] = T_mod.obs_standard(y1, k[sl])
    mr0, cr0, mrel, crel, wx = eval_rel_fast(w0, w1, ref_arr, tol)
    C_v = ((P & ((1 << L_eff) - 1)) + Hv) >> L_eff
    tag_s = "WIN!" if mrel > 0 else "FAIL"
    print(
        f"  [{tag_s}] {label:44s} H=[{int(Hv.min()):+4d},{int(Hv.max()):4d}] C=[{int(C_v.min()):+2d},{int(C_v.max()):2d}] | "
        f"3M_R33={mrel/1e6:+6.1f}M({crel:6.2f}T) RAW0={mr0/1e6:+6.1f}M({cr0:6.2f}T) wx={wx}",
        flush=True,
    )
    return dict(label=label, status=tag_s, m33_rel=int(mrel), ch33_rel=round(crel, 4),
                m33_raw0=int(mr0), ch33_raw0=round(cr0, 4), wx=int(wx),
                H=[int(Hv.min()), int(Hv.max())], C=[int(C_v.min()), int(C_v.max())])


def test_m5_full(ref_arr, tol):
    """Exact m = 5 verification on ALL 3,133,449 inputs x >= 4 (both DIV1_lin FIXED and CR alpha=1)!"""
    print("\n================ TRACK C (EXACT ALL 3,133,449 x>=4): m = 5 DIV1_lin & CR(a=1) ================", flush=True)
    x4 = np.arange(4, MAX_X + 1, dtype=np.int64)
    ref4 = ref_arr[3:]; tol4 = tol[3:]
    k, n, q, dl = E.norm_root_m(x4, 5)
    d = 2 * q + 1
    c0 = d << 4
    eps = dl.astype(np.float64) / (c0.astype(np.float64) ** 2)
    U_exact = (1.0 / np.sqrt(1.0 + eps) - 1.0) * (2.0 ** 27)

    # 1) m = 5 DIV1_lin (FIXED scaling!):
    #   c = 16*d -> eps = delta / (256 * d^2).
    #   div1_alpha0_linear(m=5, delta_shift=0): K = 10, rows1 = 20 -> D_lin = -2^10 * (delta / d) (21-bit signed!).
    #   We want P_21 = -0.5 * eps * 2^26 = -2^17 * (delta / d^2) = 2^7 * (D_lin / d)!
    #   In div2_general(p_base, rows2): P = 2^(rows2 - p_base) * (D / d).
    #   D_lin has |D_lin| < 2^19 * 1.008 -> |D_lin / d| < 2^19 / 65 < 2^13 -> p_base = 13!
    #   WAIT: check |D_lin / d| max!
    s_lin, D_lin, K_top, r1, w1 = E.div1_alpha0_linear(q, dl, 5, F1=5, delta_shift=0)
    max_ratio = float(np.max(np.abs(D_lin) / d))
    print(f"  m=5 DIV1_lin F1=5 r1={r1}(D=21b): w1={w1}, D=[{D_lin.min()},{D_lin.max()}], max|D/d|={max_ratio:.2f} (2^13={1<<13})", flush=True)
    # p_base = 13 -> for P_21 = 2^7 * (D/d): rows2 = 13 + 7 = 20 -> P is 21 bits!
    # Wait: WHY did screen_m5_quick fail earlier?!
    # Because screen_m5_quick used p_base = rows1 - 5 - 1 = 14 (instead of 13!) so P was 2^(20-14) = 2^6 (HALF-SCALED!!)!
    p_base_lin = 13 if max_ratio < (1 << 13) else 14
    rows2_step2 = p_base_lin + 7  # 20 if p_base=13, 21 if p_base=14!
    print(f"  Using p_base={p_base_lin} -> rows2_step2={rows2_step2} (P={rows2_step2+1}b)!", flush=True)

    m5_res = []
    for mode_lbl, D_use, p_base, r2_s2, is_lin in [
        ("m5_LIN_F1=5", D_lin, p_base_lin, rows2_step2, True),
    ]:
        for delta_r, step_bits in [(0, 1), (-1, 2)]:  # step=2 (P=21b) and step=4 (P=20b)!
            r2 = r2_s2 + delta_r
            _, P_r, w2 = E.div2_general(q, D_use, 5, p_base=p_base, rows2=r2, F2=1)
            step = 1 << step_bits
            P_bits = r2 + 1
            print(f"  {mode_lbl} r2={r2}(P={P_bits}b,step={step}) w2={w2} P=[{P_r.min()},{P_r.max()}]", flush=True)
            if w2:
                continue
            for L_eff in (7, 8, 9) if step_bits == 1 else (6, 7, 8):
                T = P_r >> L_eff
                # Exact midpoint Taylor in units of `step`
                t_min, t_max = int(T.min()), int(T.max())
                t_grid = np.arange(t_min, t_max + 1, dtype=np.int64)
                pf = (t_grid.astype(np.float64) + 0.5) * (2.0 ** (L_eff + step_bits - 27))
                u_ho = (1.0 / np.sqrt(1.0 - 2.0 * pf) - 1.0 - pf) * (2.0 ** 27)
                # Center bias on bulk!
                H0 = np.rint(u_ho / step).astype(np.int64)
                err0 = U_exact - ((P_r + H0[T - t_min]) << step_bits)
                mean_add = float(np.mean(err0))
                span_u = float(err0.max() - err0.min())
                H_tab = np.rint((u_ho + mean_add - 0.5) / step).astype(np.int64)
                Hv = H_tab[T - t_min]
                u0 = np.clip((P_r + Hv) << step_bits, -(1 << 21) + 2, (1 << 21) - 2)
                u1 = u0 ^ 1
                # Evaluate ALL 3,133,449 inputs!
                w0 = np.empty(len(x4), np.int64); w1_a = np.empty(len(x4), np.int64)
                for lo in range(0, len(x4), 262144):
                    sl = slice(lo, min(len(x4), lo + 262144))
                    y0, _ = E.main_m(q[sl], u0[sl], 5); w0[sl] = T_mod.obs_standard(y0, k[sl])
                    y1, _ = E.main_m(q[sl], u1[sl], 5); w1_a[sl] = T_mod.obs_standard(y1, k[sl])
                mr0, cr0, mrel, crel, wx = eval_rel_fast(w0, w1_a, ref4, tol4)
                C_v = ((P_r & ((1 << L_eff) - 1)) + Hv) >> L_eff
                tag_s = "WIN!" if mrel > 0 else "FAIL"
                print(
                    f"    [{tag_s}] {mode_lbl} P={P_bits}b(s={step}) L={L_eff} sp={span_u:4.1f} "
                    f"H=[{int(Hv.min()):+5d},{int(Hv.max()):5d}] C=[{int(C_v.min()):+3d},{int(C_v.max()):3d}] | "
                    f"3M_R33={mrel/1e6:+6.1f}M({crel:6.2f}T) RAW0={mr0/1e6:+6.1f}M({cr0:6.2f}T)",
                    flush=True,
                )
                m5_res.append(dict(label=f"{mode_lbl}_P{P_bits}_L{L_eff}", status=tag_s, span_u=round(span_u, 2),
                                   H=[int(Hv.min()), int(Hv.max())], C=[int(C_v.min()), int(C_v.max())],
                                   m33_rel=int(mrel), ch33_rel=round(crel, 4), m33_raw0=int(mr0)))

    # 2) m = 5 CR (alpha=1) F1=5 r1=19 (D=20b) + D2 r2=20 (P=21b, step=2) & r2=19 (P=20b, step=4) on ALL 3.13M!
    s_cr, _, w1_cr = E.div1_alpha1_fixed(q, dl, 5, F1=5, rows=19)
    D_cr = E.div2_dividend_m(s_cr, 19)
    print(f"  m=5 CR(a=1) F1=5 r1=19(D=20b): w1={w1_cr}, D=[{D_cr.min()},{D_cr.max()}]", flush=True)
    for r2, step_bits in [(20, 1), (19, 2)]:
        _, P_r, w2 = E.div2_general(q, D_cr, 5, p_base=13, rows2=r2, F2=1)
        step = 1 << step_bits; P_bits = r2 + 1
        print(f"  m5_CR_F1=5 r2={r2}(P={P_bits}b,step={step}) w2={w2} P=[{P_r.min()},{P_r.max()}]", flush=True)
        for L_eff in (7, 8, 9) if step_bits == 1 else (6, 7, 8):
            T = P_r >> L_eff
            t_min, t_max = int(T.min()), int(T.max())
            t_grid = np.arange(t_min, t_max + 1, dtype=np.int64)
            pf = (t_grid.astype(np.float64) + 0.5) * (2.0 ** (L_eff + step_bits - 27))
            u_ho = (2.0 ** 27) * (pf * pf / (1.0 - pf))
            H0 = np.rint(u_ho / step).astype(np.int64)
            err0 = U_exact - ((P_r + H0[T - t_min]) << step_bits)
            mean_add = float(np.mean(err0)); span_u = float(err0.max() - err0.min())
            H_tab = np.rint((u_ho + mean_add - 0.5) / step).astype(np.int64)
            Hv = H_tab[T - t_min]
            u0 = np.clip((P_r + Hv) << step_bits, -(1 << 21) + 2, (1 << 21) - 2)
            u1 = u0 ^ 1
            w0 = np.empty(len(x4), np.int64); w1_a = np.empty(len(x4), np.int64)
            for lo in range(0, len(x4), 262144):
                sl = slice(lo, min(len(x4), lo + 262144))
                y0, _ = E.main_m(q[sl], u0[sl], 5); w0[sl] = T_mod.obs_standard(y0, k[sl])
                y1, _ = E.main_m(q[sl], u1[sl], 5); w1_a[sl] = T_mod.obs_standard(y1, k[sl])
            mr0, cr0, mrel, crel, wx = eval_rel_fast(w0, w1_a, ref4, tol4)
            C_v = ((P_r & ((1 << L_eff) - 1)) + Hv) >> L_eff
            tag_s = "WIN!" if mrel > 0 else "FAIL"
            print(
                f"    [{tag_s}] m5_CR_F1=5 P={P_bits}b(s={step}) L={L_eff} sp={span_u:4.1f} "
                f"H=[{int(Hv.min()):+5d},{int(Hv.max()):5d}] C=[{int(C_v.min()):+3d},{int(C_v.max()):3d}] | "
                f"3M_R33={mrel/1e6:+6.1f}M({crel:6.2f}T) RAW0={mr0/1e6:+6.1f}M({cr0:6.2f}T)",
                flush=True,
            )
            m5_res.append(dict(label=f"m5_CR_F1=5_P{P_bits}_L{L_eff}", status=tag_s, span_u=round(span_u, 2),
                               H=[int(Hv.min()), int(Hv.max())], C=[int(C_v.min()), int(C_v.max())],
                               m33_rel=int(mrel), ch33_rel=round(crel, 4), m33_raw0=int(mr0)))
    return m5_res


def main():
    t0 = time.time()
    ref = np.load(COUNCIL / "base.npy", mmap_mode="r")
    ref_arr = ref["ref"]; tol = ref["tol"]
    x = np.arange(1, MAX_X + 1, dtype=np.int64)
    k, n, q, dl = FD.norm_root_full_m(x, 6, small_n=SN0)

    res = []
    print("================ EXACT ALL 3,133,452-INPUT VERIFICATION: m = 6 P_19 & j6_1 ================", flush=True)
    _, D_mux, w1, _ = div1_lin_m6_param(q, dl, F1=5, rows=19, mux_upto=19, jpre1_mode="s")
    _, D_dm1, _, _ = div1_lin_m6_param(q, dl, F1=5, rows=19, mux_upto=0, jpre1_mode="s")
    _, P19_mm, _ = div2_m6_rows(q, D_mux, rows=18, F2=1, mux_upto=18)
    _, P19_md, _ = div2_m6_rows(q, D_mux, rows=18, F2=1, mux_upto=0)
    _, P19_dm, _ = div2_m6_rows(q, D_dm1, rows=18, F2=1, mux_upto=18)
    _, P19_dd, _ = div2_m6_rows(q, D_dm1, rows=18, F2=1, mux_upto=0)

    for lbl, Pr, sb, Le, md, sm, off, ub in [
        ("LIN mux+m18 P19 L=5 u0_p0", P19_mm, 2, 5, "lin", "u0_p0", 0, +1.5),
        ("LIN mux+m18 P19 L=4 u0_p0", P19_mm, 2, 4, "lin", "u0_p0", 0, +1.5),
        ("LIN mux+dm1 P19 L=5 u0_p0", P19_md, 2, 5, "lin", "u0_p0", 0, +1.1),
        ("LIN dm1+m18 P19 L=5 u0_p0", P19_dm, 2, 5, "lin", "u0_p0", 2, -0.2),
        ("LIN dm1+dm1 P19 L=5 u0_p0", P19_dd, 2, 5, "lin", "u0_p0", 0, +1.4),
    ]:
        res.append(eval_m6_full(lbl, q, k, Pr, sb, Le, md, sm, off, ub, ref_arr, tol))

    db_j61 = np.load(CURVE / "p_j6_1.npy")
    P20_j61_raw = db_j61["p"].astype(np.int64) ^ np.where(k <= 7, 0, k - 7)
    P19_j61_raw = P20_j61_raw >> 1
    for lbl, Pr, sb, Le, md, sm, off, ub in [
        ("j61_P20 L=6 p_xor", P20_j61_raw, 1, 6, "cr", "p_xor", 0, -0.1),
        ("j61_P20 L=7 p_xor", P20_j61_raw, 1, 7, "cr", "p_xor", 0, +0.7),
        ("j61_P20 L=8 p_xor", P20_j61_raw, 1, 8, "cr", "p_xor", 0, -0.8),
        ("j61_P19 L=5 u0_p0", P19_j61_raw, 2, 5, "cr", "u0_p0", 0, +0.9),
        ("j61_P19 L=5 u_tag", P19_j61_raw, 2, 5, "cr", "u_tag", 0, +0.9),
        ("j61_P19 L=6 u0_p0", P19_j61_raw, 2, 6, "cr", "u0_p0", 0, +0.1),
        ("j61_P19 L=6 u_tag", P19_j61_raw, 2, 6, "cr", "u_tag", 2, -1.9),
        ("j61_P19 L=7 u0_p0", P19_j61_raw, 2, 7, "cr", "u0_p0", 0, +0.9),
    ]:
        res.append(eval_m6_full(lbl, q, k, Pr, sb, Le, md, sm, off, ub, ref_arr, tol))

    m5_res = test_m5_full(ref_arr, tol)
    (HERE / "phase1_3m_decisive_results.json").write_text(json.dumps(dict(m6=res, m5=m5_res), indent=2) + "\n")
    print(f"\nDecisive 3.13M screen complete in {time.time()-t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
