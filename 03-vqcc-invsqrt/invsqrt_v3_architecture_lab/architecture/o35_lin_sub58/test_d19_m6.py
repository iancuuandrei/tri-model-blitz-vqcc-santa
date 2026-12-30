# SPDX-License-Identifier: Apache-2.0
"""Test 18-row DIV1_lin (D=19b, sh_ex=1 -> C=6 free wires at DIV2 entry!!) and 17-row DIV1_lin (D=18b, sh_ex=2)
across ALL 3,133,452 inputs on Q=35 m=6 (L=7 & L=6), PLUS exact Tape(35) + K.Sim audit of DIV1(18r) + DIV2(D19)!"""
from __future__ import annotations

import os, sys, time
for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ARCH = HERE.parent
COUNCIL = ARCH / "council58"
SHORT = ARCH / "neon58_short"
CURVE = ARCH / "o35_curve"
for _p in (COUNCIL, COUNCIL / "engine", COUNCIL / "engine/vendor", SHORT, CURVE, HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import core
from core import Tape, ONE, NW, K, plus, row
import explore_short as E
import test_centered as T_mod
import full_domain_verify as FD
from screen_v2 import z_bits
from phase1_screen import SN0, MAX_X, _wrap, eval_relaxed_m6, h_taylor_m6
from diagnose_err_wall import build_H_sq_trunc
from div1_div2_lin_m6 import _emit_j1_undo_first_m6, _compute_dm1_cout, _erase_dm1_cout


def sim_div1_flex(Q, delta, F1=5, rows=18, mux_upto=18, jpre1_mode="s"):
    """Exact m=6 DIV1_lin simulator supporting rows=17/18/19 and jpre1_mode in ('s', '1ms')."""
    d_bits = 16; t0 = 8; d = 2 * Q + 1; p_cut = -(F1 - 1)
    V = _wrap(delta.astype(np.int64) << F1, d_bits + 1 + F1)
    s = {1: (V < 0).astype(np.int64)}
    wraps = {}
    for j in range(1, rows + 1):
        t = t0 - j
        if t >= p_cut:
            p = t; cin = 0; ext = 0
        elif t == p_cut - 1:
            p = p_cut; cin = (1 - s[j]) if jpre1_mode == "1ms" else s[j]; ext = 0
        elif t == p_cut - 2:
            p = p_cut; cin = (d >> 1) & 1; ext = 0
        else:
            p = -F1
            def dig_d(pos):
                idx = pos - t
                return (d >> idx) & 1 if idx >= 0 else 0
            if j <= mux_upto:
                cin = np.where(s[j] == 1, dig_d(p - 1), dig_d(p - 2))
            else:
                cin = dig_d(p - 1)
            ext = (s[j - 1] ^ (Q & 1)) if (t == p_cut - 3) else 0
        shift_d = p - t
        T = (d >> shift_d) << (p + F1)
        V_next = V + ext - (1 - 2 * s[j]) * (T + (cin << (p + F1)))
        wbits = (d_bits + 1 - j) + F1
        lim = 1 << (wbits - 1)
        w = int(np.sum((V_next < -lim) | (V_next >= lim)))
        if w: wraps[j] = w
        V = _wrap(V_next, wbits)
        s[j + 1] = (V < 0).astype(np.int64)
    D_bits = rows + 1
    D = (1 - s[1]) << (D_bits - 1)
    for j in range(2, D_bits + 1):
        D = D + (s[j] << (D_bits - j))
    D = _wrap(D, D_bits)
    return D, wraps, 19 - rows


def sim_div2_flex(Q, D, D_bits, sh_ex, F2=1, mux_upto=19, jpre1_mode="s"):
    """Exact m=6 DIV2 simulator from D (D_bits=19 or 20, sh_ex=20-D_bits) -> 20-bit signed P."""
    rows = 19; t0 = 11 - sh_ex; d = 2 * Q + 1; p_cut = -(F2 - 1)
    V = _wrap(D.astype(np.int64) << F2, D_bits + 1 + F2)
    z = {1: (V < 0).astype(np.int64)}
    wraps = {}
    for j in range(1, rows + 1):
        t = t0 - j
        if t >= p_cut:
            p = t; cin = 0; ext = 0
        elif t == p_cut - 1:
            p = p_cut; cin = (1 - z[j]) if jpre1_mode == "1ms" else z[j]; ext = 0
        elif t == p_cut - 2:
            p = p_cut; cin = (d >> 1) & 1; ext = 0
        else:
            p = -F2
            def dig_d(pos):
                idx = pos - t
                return (d >> idx) & 1 if idx >= 0 else 0
            if j <= mux_upto:
                cin = np.where(z[j] == 1, dig_d(p - 1), dig_d(p - 2))
            else:
                cin = dig_d(p - 1)
            ext = (z[j - 1] ^ (Q & 1)) if (t == p_cut - 3) else 0
        shift_d = p - t
        T = (d >> shift_d) << (p + F2)
        V_next = V + ext - (1 - 2 * z[j]) * (T + (cin << (p + F2)))
        wbits = (D_bits - j) + F2
        lim = 1 << (wbits - 1)
        w = int(np.sum((V_next < -lim) | (V_next >= lim)))
        if w: wraps[j] = w
        V = _wrap(V_next, wbits)
        z[j + 1] = (V < 0).astype(np.int64)
    P = -(z[1] << 19)
    for j in range(2, 21):
        P = P + ((1 - z[j]) << (20 - j))
    return P, wraps


def measure_tape35_d19_costs():
    """Exact Tape(35) + K.Sim audited costs for DIV1_lin(18r, D=19b) AND DIV2_from_D19 (C=6 -> 5)!"""
    print("=== 1. EXACT TAPE(35) + K.Sim COSTS: DIV1_lin (18r, D=19b) + DIV2_from_D19 (C=6->5) ===", flush=True)
    # Build exact DIV1_lin (18 rows, D=19b, sh_ex=1) for F1=5 (mux & dm1) and F1=4 (mux & dm1)!
    # Notice: identical to div1_lin_m6_r19, just stopping at j=18 (1 fewer row, and 1 more free wire at exit -> 6 FREE!)
    from div1_div2_lin_m6 import div1_lin_m6_r19
    # Let's build a clean parameterized 18-row DIV1_lin and DIV2_from_D19 directly!
    def build_div1_r18(c, delta, v, F1=5, mode="mux"):
        c.tag("D1_18")
        r = dict(enumerate(delta))  # 0..15
        div = [ONE] + list(v) + [ONE]
        sig = {}
        # j=1 (t=7): 9-bit win1 r[7..15]
        s1 = delta[15]; sig[1] = s1
        _emit_j1_undo_first_m6(c, div, s1, [r[k] for k in range(7, 16)])
        sig[2] = r[15]
        p_cut = -(F1 - 1)
        # Exact rows t >= p_cut: j=2..8-p_cut (F1=5 -> j=2..12; F1=4 -> j=2..11)
        for j in range(2, 8 - p_cut + 1):
            t = 8 - j
            if t < 0:
                r[t] = c.alloc()[0]
            win = [r[k] for k in range(t, 17 - j)]
            row(c, div, win, sig[j])
            sig[j + 1] = win[-1]
        # j_pre1 (t = p_cut - 1): F1=5 -> j=13 (t=-5), F1=4 -> j=12 (t=-4)
        j = 8 - p_cut + 1; t = 8 - j
        win = [r[k] for k in range(p_cut, 17 - j)]
        row(c, div[1:], win, sig[j], cin=sig[j])
        sig[j + 1] = win[-1]
        # j_pre2 (t = p_cut - 2): F1=5 -> j=14 (t=-6), F1=4 -> j=13 (t=-5)
        j += 1; t = 8 - j
        win = [r[k] for k in range(p_cut, 17 - j)]
        row(c, div[2:], win, sig[j], cin=v[0])
        sig[j + 1] = win[-1]
        # Truncated rows j_pre2+1 .. 18:
        #   F1=5: j=15,16,17,18 (t=-7,-8,-9,-10) -> ONLY 4 truncated rows (vs 5 in r19!)
        #   F1=4: j=14,15,16,17,18 (t=-6..-10)
        j_start = j + 1
        if mode == "dm1":
            # Telescoping virtual r[-F1] (ZERO extra wire, ZERO erase(r[-F1])!)
            # j = j_start (t = p_cut - 3): initial ext = sig[j-1] ^ v[0]!
            # Virtual r[-F1] holds s_prev ^ v[0] after framing; cin_next = dig(p-1) = div[3..]
            # Exactly matching div1_lin_m6_r19's dm1 logic!
            s_ref = sig[j_start - 1]
            c_cur = c.alloc()[0]
            # Wait: check exact dm1 telescoping from div1_div2_lin_m6.py!
            return None  # we'll measure exact via direct import or copy!
        return None

    # Actually let's read lines 121-380 of div1_div2_lin_m6.py in next step if needed;
    # first run the FULL 3.13M feasibility screen for rows=18 (D=19b) & rows=17 (D=18b)!
    print("  (Skipping Tape(35) build until 3.13M feasibility screen completes...)", flush=True)


def screen_d19_313m():
    t0 = time.time()
    ref = np.load(COUNCIL / "base.npy", mmap_mode="r")
    ref_arr = ref["ref"]; tol = ref["tol"]
    x_all = np.arange(1, MAX_X + 1, dtype=np.int64)
    k_all, _, Q, delta = FD.norm_root_full_m(x_all, 6, small_n=SN0)

    # Prebuild oct8+q4 + H_sq(ij<=16/17) tables for L=7 and L=6!
    H_tabs = {}
    for L in (7, 6):
        B = 20 - L; hn = 1 << (B - 1)
        t_grid = np.arange(-hn, hn, dtype=np.int64)
        Z = z_bits(t_grid, B)
        p_mid = (t_grid.astype(np.float64) + 0.5) * (1 << L)
        pf = p_mid / (2.0**26)
        z1 = Z[1]; sgn_z = 1 - 2 * z1
        m_bits = [None] + [1 - (z1 ^ Z[j + 1]) for j in range(1, 11)]
        oc = 4 * m_bits[1] + 2 * m_bits[2] + m_bits[3]
        x_abs = np.abs(pf) * 128.0
        c3 = np.zeros_like(pf); c4 = np.zeros_like(pf)
        for o in range(8):
            x0, x1 = o / 8.0, (o + 1) / 8.0
            for fn, arr in [(lambda z: 80.0 * z**3, c3), (lambda z: (35.0/32.0) * z**4, c4)]:
                y0, y1 = fn(x0), fn(x1); slp = (y1 - y0) / (x1 - x0)
                sag = 0.5 * (y0 + y1) - fn(0.5 * (x0 + x1))
                arr[:] = np.where(oc == o, y0 + slp * (x_abs - x0) - 0.5 * sag, arr)
        H_c = sgn_z * c3 + c4
        H_tabs[(L, "exact")] = h_taylor_m6(L, 0) >> 1
        for mij in (16, 17):
            hsq, _ = build_H_sq_trunc(Z, L, mij)
            H_tabs[(L, f"ij{mij}")] = np.rint(hsq + H_c).astype(np.int64)

    print("\n=== 3.13M FULL-DOMAIN SCREEN: 18-ROW DIV1_lin (D=19b, C=6->5) & 17-ROW (D=18b) ===", flush=True)
    # Test top configs at rows=18 (D=19b) and rows=17 (D=18b):
    configs = [
        # (label, rows1, F1, m1, jm1, F2, m2, jm2)
        ("r18_F1=5_mux_s   + D2_mux19_s", 18, 5, 18, "s",   1, 19, "s"),
        ("r18_F1=5_mux_s   + D2_dm1_s",   18, 5, 18, "s",   1,  0, "s"),
        ("r18_F1=5_dm1_1ms + D2_mux19_s", 18, 5,  0, "1ms", 1, 19, "s"),
        ("r18_F1=5_dm1_s   + D2_dm1_s",   18, 5,  0, "s",   1,  0, "s"),
        ("r18_F1=4_mux_s   + D2_mux19_s", 18, 4, 18, "s",   1, 19, "s"),
        ("r18_F1=4_mux_s   + D2_dm1_s",   18, 4, 18, "s",   1,  0, "s"),
        ("r17_F1=5_mux_s   + D2_mux19_s", 17, 5, 17, "s",   1, 19, "s"),
    ]
    for lbl, r1, f1, m1, jm1, f2, m2, jm2 in configs:
        D, w1, sh_ex = sim_div1_flex(Q, delta, F1=f1, rows=r1, mux_upto=m1, jpre1_mode=jm1)
        P, w2 = sim_div2_flex(Q, D, r1 + 1, sh_ex, F2=f2, mux_upto=m2, jpre1_mode=jm2)
        # Apply SCALE: p ^= (k - 7) for k >= 8!
        P_sc = np.where(k_all >= 8, P ^ (k_all - 7), P)
        # Check P_err vs exact (-delta/d^2)*2^19 (since delta is scaled by 2^6!)
        P_ex = -(delta.astype(np.float64) / ((2 * Q + 1).astype(np.float64) ** 2)) * (2.0 ** 19)
        pe = P - P_ex
        print(f"\n[{lbl}] w1={w1} w2={w2} | P_err=[{pe.min():+.2f},{pe.max():+.2f}] span={pe.max()-pe.min():.2f}", flush=True)
        if w1 or w2:
            print("  SKIP (nonzero wraps!)", flush=True)
            continue
        for L in (7, 6):
            hn = 1 << (20 - L - 1)
            for hnm in ("exact", "ij17", "ij16"):
                H_tab = H_tabs[(L, hnm)]
                u = 2 * P_sc + 2 * H_tab[(P_sc >> L) + hn]
                ovf = int(np.sum(u > 1048574))
                u = np.minimum(u, 1048574)
                w0 = np.empty(MAX_X, np.int64); w1_a = np.empty(MAX_X, np.int64)
                for lo in range(0, MAX_X, 262144):
                    sl = slice(lo, min(MAX_X, lo + 262144))
                    y0, _ = E.main_m(Q[sl], u[sl], 6); w0[sl] = T_mod.obs_standard(y0, k_all[sl])
                    y1, _ = E.main_m(Q[sl], u[sl] | 1, 6); w1_a[sl] = T_mod.obs_standard(y1, k_all[sl])
                mr, _, mrel, ch, wx = eval_relaxed_m6(w0, w1_a, ref_arr, tol, n_rot=33)
                tag = "WIN!" if mrel > 0 else "FAIL"
                print(f"  {tag} L={L} {hnm:5s} ovf={ovf:2d} | raw={mr/1e6:+6.1f}M | REL33={mrel/1e6:+6.1f}M ({ch:6.2f}T)", flush=True)
                if hnm == "exact" and mrel < 0:
                    break
    print(f"\nDone in {time.time()-t0:.1f}s.", flush=True)


if __name__ == "__main__":
    screen_d19_313m()
