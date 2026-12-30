# SPDX-License-Identifier: Apache-2.0
"""Decisive Check of:
  1. m = 5 (DIV1_lin & CR alpha=1) at L = 6 & L = 5 on ALL 3,133,449 inputs (x >= 4) + exact H/C/cubic size!
  2. m = 6 20-bit P_20 DIV1_lin (630.5T, 646T, 649T, 664.5T) with:
       - grid/late.py U[0] delayed (-8.00 T) + RAW vs t=0 physical rank-32 taps!
       - FULL r160-style rank-150 physical taps vs short_body rank-123 taps!
     tested on BOTH exact Taylor AND realistic `ij<=17 + oct8+q4` / `ij<=16 + oct8+q4`!
"""
from __future__ import annotations

import os, sys, time, json
for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

from pathlib import Path
from math import log2, pi
import numpy as np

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
from phase1_screen import SN0, MAX_X
from phase1_3m_decisive import solve_lp_fast, eval_rel_fast
from diagnose_err_wall import build_H_sq_trunc
from screen_v2 import z_bits


def solve_gf2_taps(A: np.ndarray, y: np.ndarray):
    """Exact GF(2) solve A @ s == y (mod 2) via bit-packed Gaussian elimination.
    A: (m, K) uint8, y: (m,) uint8. Returns s (K,) uint8 or None if inconsistent."""
    m, K = A.shape
    pivots = {}
    for i in range(m):
        # Pack row i into python int (bit K = rhs)
        row = 0
        for c in np.flatnonzero(A[i]):
            row |= 1 << int(c)
        if y[i]:
            row |= 1 << K
        while row & ((1 << K) - 1):
            lsb = (row & -row).bit_length() - 1
            if lsb in pivots:
                row ^= pivots[lsb]
            else:
                pivots[lsb] = row
                break
        else:
            if row >> K:
                return None
    # Back-substitute to get sparse solution s
    s = np.zeros(K, dtype=np.uint8)
    for col in sorted(pivots.keys(), reverse=True):
        row = pivots[col]
        val = (row >> K) & 1
        rem = row & ((1 << K) - 1) & ~(1 << col)
        while rem:
            b = (rem & -rem).bit_length() - 1
            val ^= int(s[b])
            rem ^= 1 << b
        s[col] = val
    return s


def build_m6_taps_cols(q, k, u_even, mode="full150"):
    """Build m=6 0-T tap feature matrix (N, K) uint8 for:
      - 't0'      : ONLY wires live right before BM row t=0 (rank 32; 100% compatible with U[0] delayed -8.00 T!)
      - 'full150' : ALL legal r160-style BM_HEAD + BM taps (rank 150; U[0] live!)
    """
    v = q - 64
    d = 2 * q + 1
    k_sat = np.minimum(k, 7)
    cols = [np.ones(len(q), np.uint8)]
    for b in range(6): cols.append(((v >> b) & 1).astype(np.uint8))
    for b in range(3): cols.append(((k_sat >> b) & 1).astype(np.uint8))

    if mode == "t0":
        rem = (1 << 27) + u_even - 3 * d * (1 << 18)
        s_bits = []
        for t in range(17, 0, -1):
            s_t = (rem < 0).astype(np.uint8)
            rem = rem - np.where(rem < 0, -d, d) * (1 << t)
            if t <= 13:
                s_bits.append(s_t)
        for b in range(1, 10): cols.append(((rem >> b) & 1).astype(np.uint8))
        for sb in s_bits: cols.append(sb)
        return np.column_stack(cols)

    # full150:
    for b in range(1, 21): cols.append(((u_even >> b) & 1).astype(np.uint8))
    rem = (1 << 27) + u_even - 3 * d * (1 << 18)
    for b in range(18, 23): cols.append(((rem >> b) & 1).astype(np.uint8))
    for t in (17, 16, 15):
        s = (rem >= 0).astype(np.int64)
        for b in range(t, 22): cols.append((((rem >> b) & 1) ^ s).astype(np.uint8))
        rem = rem - (2 * s - 1) * (d << t)
        for b in range(t, 23 if t > 15 else 24):
            val = ((rem >> b) & 1) ^ (s if b < 23 else 0)
            cols.append(val.astype(np.uint8))
    for t in range(14, 0, -1):
        rem = rem - np.where(rem < 0, -d, d) * (1 << t)
        for b in range(t, min(23, t + 9)):
            cols.append(((rem >> b) & 1).astype(np.uint8))
    return np.column_stack(cols)


def fit_physical_taps_3m(q, k, u_even, w0, w1, ref_arr, tol, mode="t0"):
    """Exact physical GF(2) tap fit on ALL 3,133,452 inputs using binary-search over forced decisions!"""
    # 1. Start from relaxed LP deltas d
    mr0, cr0, mrel, crel, wx = eval_rel_fast(w0, w1, ref_arr, tol)
    if mrel <= 0:
        return mr0, mrel, -10**18, 999.0, 0
    # Re-get d from best relaxed w
    e0 = ((w0.astype(np.uint64) << 28) - ref_arr).view(np.int64)
    e1 = ((w1.astype(np.uint64) << 28) - ref_arr).view(np.int64)
    # Run 2 alternating steps to get relaxed deltas d
    _, _, _, d, _ = solve_lp_fast(np.where(np.abs(e1) < np.abs(e0), w1, w0), ref_arr, tol)
    for _ in range(2):
        sl0 = tol - np.abs(e0 + sum(((w0 >> b) & 1).astype(np.int64) * d[b] for b in range(33)))
        sl1 = tol - np.abs(e1 + sum(((w1 >> b) & 1).astype(np.int64) * d[b] for b in range(33)))
        wb = np.where(sl1 > sl0, w1, w0)
        _, _, _, d2, _ = solve_lp_fast(wb, ref_arr, tol)
        if d2 is not None:
            d = d2
    sl0 = tol - np.abs(e0 + sum(((w0 >> b) & 1).astype(np.int64) * d[b] for b in range(33)))
    sl1 = tol - np.abs(e1 + sum(((w1 >> b) & 1).astype(np.int64) * d[b] for b in range(33)))
    mins = np.minimum(sl0, sl1)
    maxs = np.maximum(sl0, sl1)
    lim = int(maxs.min())
    ix = np.flatnonzero(mins < lim)
    if len(ix) == 0:
        # RAW0 ALREADY achieves lim!
        return mr0, mrel, mr0, cr0, 0
    # Sort forced indices by worst `mins` first!
    order = np.argsort(mins[ix])
    # Limit to top 2000 hardest rows (always > max rank 150)
    ix_ord = ix[order[:2000]]
    A = build_m6_taps_cols(q[ix_ord], k[ix_ord], u_even[ix_ord], mode=mode)
    target = (sl1[ix_ord] > sl0[ix_ord]).astype(np.uint8)
    # Binary search largest prefix `lo` that is GF(2)-consistent!
    lo, hi = 0, len(ix_ord) + 1
    best_s = np.zeros(A.shape[1], dtype=np.uint8)
    while hi - lo > 1:
        mid = (lo + hi) // 2
        s_try = solve_gf2_taps(A[:mid], target[:mid])
        if s_try is not None:
            lo = mid
            best_s = s_try
        else:
            hi = mid
    # Evaluate best_s across ALL 3,133,452 inputs in chunks!
    used_cols = np.flatnonzero(best_s)
    dec = np.zeros(MAX_X, dtype=np.uint8)
    if len(used_cols):
        for lo_i in range(0, MAX_X, 262144):
            sl = slice(lo_i, min(MAX_X, lo_i + 262144))
            Ac = build_m6_taps_cols(q[sl], k[sl], u_even[sl], mode=mode)
            dec[sl] = np.bitwise_xor.reduce(Ac[:, used_cols], axis=1)
    w_phys = np.where(dec, w1, w0)
    mp, chp, wxp, _, _ = solve_lp_fast(w_phys, ref_arr, tol)
    return mr0, mrel, mp, chp, len(used_cols)


def run_m5_l6_check(ref_arr, tol):
    print("================ PART 1: EXACT 3.13M m = 5 AT L = 6 & L = 5 (DIV1_lin & CR) ================", flush=True)
    x4 = np.arange(4, MAX_X + 1, dtype=np.int64)
    ref4 = ref_arr[3:]; tol4 = tol[3:]
    k, n, q, dl = E.norm_root_m(x4, 5)
    d = 2 * q + 1
    c0 = d << 4
    eps = dl.astype(np.float64) / (c0.astype(np.float64) ** 2)
    U_exact = (1.0 / np.sqrt(1.0 + eps) - 1.0) * (2.0 ** 27)

    out = []
    # 1) m=5 DIV1_lin F1=5 r1=20(D=21b) + D2 r2=20(P=21b, step=2) at L=6, 5 (and step=4 at L=5)!
    _, D_lin, _, _, w1 = E.div1_alpha0_linear(q, dl, 5, F1=5, delta_shift=0)
    assert w1 == 0
    _, P_lin21, w2 = E.div2_general(q, D_lin, 5, p_base=13, rows2=20, F2=1)
    assert w2 == 0
    _, P_lin20, _ = E.div2_general(q, D_lin, 5, p_base=13, rows2=19, F2=1)

    # 2) m=5 CR(a=1) F1=5 r1=19(D=20b) + D2 r2=20(P=21b, step=2) at L=6, 5 (and step=4 at L=5)!
    s_cr, _, w1_cr = E.div1_alpha1_fixed(q, dl, 5, F1=5, rows=19)
    assert w1_cr == 0
    D_cr = E.div2_dividend_m(s_cr, 19)
    _, P_cr21, w2_cr = E.div2_general(q, D_cr, 5, p_base=13, rows2=20, F2=1)
    assert w2_cr == 0
    _, P_cr20, _ = E.div2_general(q, D_cr, 5, p_base=13, rows2=19, F2=1)

    for lbl, P_r, step_bits, L_eff, is_lin in [
        ("m5_LIN_F1=5 P21(s=2) L=6", P_lin21, 1, 6, True),
        ("m5_LIN_F1=5 P21(s=2) L=5", P_lin21, 1, 5, True),
        ("m5_LIN_F1=5 P20(s=4) L=5", P_lin20, 2, 5, True),
        ("m5_CR_F1=5  P21(s=2) L=6", P_cr21,  1, 6, False),
        ("m5_CR_F1=5  P21(s=2) L=5", P_cr21,  1, 5, False),
        ("m5_CR_F1=5  P20(s=4) L=5", P_cr20,  2, 5, False),
    ]:
        step = 1 << step_bits
        T = P_r >> L_eff
        t_min, t_max = int(T.min()), int(T.max())
        t_grid = np.arange(t_min, t_max + 1, dtype=np.int64)
        pf = (t_grid.astype(np.float64) + 0.5) * (2.0 ** (L_eff + step_bits - 27))
        if is_lin:
            u_ho = (1.0 / np.sqrt(1.0 - 2.0 * pf) - 1.0 - pf) * (2.0 ** 27)
        else:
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
            f"  [{tag_s}] {lbl:28s} sp={span_u:4.1f} H=[{int(Hv.min()):+5d},{int(Hv.max()):5d}] "
            f"C=[{int(C_v.min()):+3d},{int(C_v.max()):3d}] | "
            f"3M_R33={mrel/1e6:+6.1f}M({crel:6.2f}T) RAW0={mr0/1e6:+6.1f}M({cr0:6.2f}T)",
            flush=True,
        )
        out.append(dict(label=lbl, status=tag_s, span_u=round(span_u, 2),
                        H=[int(Hv.min()), int(Hv.max())], C=[int(C_v.min()), int(C_v.max())],
                        m33_rel=int(mrel), ch33_rel=round(crel, 4), m33_raw0=int(mr0), ch33_raw0=round(cr0, 4)))
    return out


def run_m6_taps_check(ref_arr, tol):
    print("\n================ PART 2: EXACT 3.13M m = 6 P_20 TAPS (t=0 DELAYED-U[0] vs r150 FULL) ================", flush=True)
    # Load cached dbs from o35_lin_sub58!
    cases = [
        ("630.5T_L6 (F5dm1+D2dm1)", O35LIN / "db_f5dm1s_d2dm1s.npy", 630.5, 6),
        ("649.0T_L6 (F5mux+D2dm1)", O35LIN / "db_f5muxs_d2dm1s.npy", 649.0, 6),
        ("649.0T_L7 (F5mux+D2dm1)", O35LIN / "db_f5muxs_d2dm1s.npy", 649.0, 7),
        ("646.0T_L7 (F5dm1_1ms+m19)", O35LIN / "db_f5dm1_1ms_d2m19.npy", 646.0, 7),
        ("664.5T_L7 (F5mux+D2m19)", O35LIN / "db_f5muxs_d2m19s.npy", 664.5, 7),
    ]
    out = []
    for cname, db_path, fT, L in cases:
        db = np.load(db_path, mmap_mode="r")
        p = db["p"].astype(np.int64); q = db["q"].astype(np.int64); k = db["k"].astype(np.int64)
        B = 20 - L; hn = 1 << (B - 1)
        t_grid = np.arange(-hn, hn, dtype=np.int64)
        Z = z_bits(t_grid, B)
        p_mid = (t_grid.astype(np.float64) + 0.5) * (1 << L)
        pf = p_mid / (2.0**26)
        H_ex = (1.0 / np.sqrt(1.0 - 2.0 * pf) - 1.0 - pf) * (2.0**26)
        # Also build realistic `ij<=17 + oct8_cont`!
        hsq17, _ = build_H_sq_trunc(Z, L, 17)
        z1 = Z[1]; sgn_z = 1 - 2 * z1
        m_bits = [None] + [1 - (z1 ^ Z[j + 1]) for j in range(1, 10)]
        oc = 4 * m_bits[1] + 2 * m_bits[2] + m_bits[3]
        x_abs = np.abs(pf) * 128.0
        c_oct = np.zeros_like(H_ex)
        for o in range(8):
            x0, x1 = o / 8.0, (o + 1) / 8.0
            y0, y1 = 80.0 * x0**3, 80.0 * x1**3
            slope = (y1 - y0) / (x1 - x0)
            sag = 0.5 * (y0 + y1) - 80.0 * (0.5 * (x0 + x1))**3
            c_oct = np.where(oc == o, y0 + slope * (x_abs - x0) - 0.5 * sag, c_oct)
        H_real = np.rint(hsq17 + sgn_z * c_oct + (m_bits[1] & m_bits[2] & m_bits[3])).astype(np.int64)

        for hname, H_tab in [("EXACT", np.rint(H_ex).astype(np.int64)), ("ij17+oct8", H_real)]:
            u_even = np.minimum(2 * p + 2 * H_tab[(p >> L) + hn], 1048574)
            w0 = np.empty(MAX_X, np.int64); w1 = np.empty(MAX_X, np.int64)
            for lo in range(0, MAX_X, 262144):
                sl = slice(lo, min(MAX_X, lo + 262144))
                y0, _ = E.main_m(q[sl], u_even[sl], 6); w0[sl] = T_mod.obs_standard(y0, k[sl])
                y1, _ = E.main_m(q[sl], u_even[sl] | 1, 6); w1[sl] = T_mod.obs_standard(y1, k[sl])

            mr0, mrel, mp_t0, ch_t0, nc_t0 = fit_physical_taps_3m(q, k, u_even, w0, w1, ref_arr, tol, mode="t0")
            _, _, mp_150, ch_150, nc_150 = fit_physical_taps_3m(q, k, u_even, w0, w1, ref_arr, tol, mode="full150")
            # Budget with U[0] delayed (-8.00 T in MAIN -> backend 492.50 T!) vs standard (500.50 T)!
            bud_t0 = (58000.0 / 35.0 - (fT + 492.50 + ch_t0)) if mp_t0 > 0 else -999.0
            bud_150 = (58000.0 / 35.0 - (fT + 500.50 + ch_150)) if mp_150 > 0 else -999.0
            print(
                f"  {cname:26s} {hname:9s} | RAW0={mr0/1e6:+6.1f}M REL={mrel/1e6:+5.1f}M | "
                f"t0(-8T MAIN): {mp_t0/1e6:+6.1f}M({ch_t0:6.2f}T,nc={nc_t0:2d},BUD={bud_t0:6.2f}T) | "
                f"r150(std): {mp_150/1e6:+6.1f}M({ch_150:6.2f}T,nc={nc_150:2d},BUD={bud_150:6.2f}T)",
                flush=True,
            )
            out.append(dict(case=cname, hname=hname, front_T=fT, L=L,
                            m_raw0=int(mr0), m_rel=int(mrel),
                            m_t0=int(mp_t0), ch_t0=round(ch_t0, 4), bud_t0=round(bud_t0, 4),
                            m_r150=int(mp_150), ch_r150=round(ch_150, 4), bud_r150=round(bud_150, 4)))
    return out


def main():
    t0 = time.time()
    ref = np.load(COUNCIL / "base.npy", mmap_mode="r")
    ref_arr = ref["ref"]; tol = ref["tol"]
    r_m5 = run_m5_l6_check(ref_arr, tol)
    r_m6 = run_m6_taps_check(ref_arr, tol)
    (HERE / "phase1_m5_and_m6_taps.json").write_text(json.dumps(dict(m5=r_m5, m6_taps=r_m6), indent=2) + "\n")
    print(f"\nComplete in {time.time()-t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
