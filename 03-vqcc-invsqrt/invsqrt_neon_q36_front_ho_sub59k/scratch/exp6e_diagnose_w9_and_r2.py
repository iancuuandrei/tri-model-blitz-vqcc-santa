"""Scratch Exp 6e:
  1. Diagnose WHY `W9_f6_s12_13_14_15_z7` (err=[-3.07,+2.73]) got bad=2.7M while `W10_f6_B1314` (err=[-3.08,+2.95]) PASSED!
     (Check bound, check x=4..63, check LP infeasibility witness!)
  2. Test `r2 = 3, 4, 5, 0` (exact cost vs margin trade!) with BOTH `W9 NO-SLOT` and `W10`!
  3. Test `W10_f5_s13_14_15_z6` and `W10_f6_B1314` + `r1=0,7,6` + `r2=3,4`!
  4. ALSO test `W10` with `s13 + s14 + z6` + `s15_cheap` (e.g. only 2-3 bits of s15 or 1 bit `s15>=3`!)
     to find the CHEAPEST hardware HO table that PASSES with HIGH margin (low C_rot!)!
"""
import sys, time, math
from pathlib import Path
import numpy as np

W44 = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_q36_front_ho_sub59k\work")
E38 = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_astra_wave10_m6_dd_q35")
ASTRA = Path(r"D:\tri-model-blitz\00-alphaevolve-arena\council_invsqrt\scripts_astra")
WS = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_q36_front_ho_sub59k")
sys.path.insert(0, str(W44)); sys.path.insert(1, str(E38)); sys.path.insert(2, str(ASTRA)); sys.path.insert(3, str(WS))

import numeric as num44
from router import observable
from exception import offset
from fit import solve
import arithmetic as a38
from scratch.exp6d_high_acc_w9_w10_lp import build_tables, price_rot, N, BS, CODE, T, ideal_C, Z, best_kbit_lut

def main():
    tabs = build_tables()
    # Add a few ultra-clean W10 and W9 variants!
    w11 = np.full(len(T), 512, dtype=np.int64)
    w12 = np.full(len(T), 1024, dtype=np.int64)
    for i in range(1, 13):
        for j in range(i + 1, 13):
            if i + j <= 11: w11 -= (Z[i] ^ Z[j]) << (11 - i - j)
            if i + j <= 12: w12 -= (Z[i] ^ Z[j]) << (12 - i - j)
    p = [Z[1]^Z[11], Z[2]^Z[10], Z[3]^Z[9], Z[4]^Z[8], Z[5]^Z[7]]
    q = [Z[1]^Z[12], Z[2]^Z[11], Z[3]^Z[10], Z[4]^Z[9], Z[5]^Z[8], Z[6]^Z[7]]
    r = [Z[2]^Z[12], Z[3]^Z[11], Z[4]^Z[10], Z[5]^Z[9], Z[6]^Z[8]]
    t15 = [Z[3]^Z[12], Z[4]^Z[11], Z[5]^Z[10], Z[6]^Z[9], Z[7]^Z[8]]
    s12, s13, s14, s15 = sum(p), sum(q), sum(r), sum(t15)
    z6_edge = Z[6] & (1 - (Z[1] ^ Z[2]))

    def make_w10(base_C, kbits=(1,2,3,4,5)):
        f_lut, _ = best_kbit_lut(ideal_C - base_C - (T & 1) + 0.5, kbits)
        val = base_C + f_lut
        return (val & ~1) + (T & 1)

    def make_w9(base_V, kbits=(1,2,3,4,5)):
        f_lut, _ = best_kbit_lut((ideal_C - (T & 1)) / 2.0 - base_V, kbits)
        return 2 * (base_V + f_lut) + (T & 1)

    # Check W10 with exact s13 + s14 + 1-bit s15 (s15>=3) + z6_edge!
    # Also W10 with f6 + B1314 + z6? (f6 already includes z6!) -> f6 + s13_14_15!
    tabs["W10_f6_s13_14_15"] = make_w10(3*w12 - np.rint(1.5*s13 + 0.75*s14 + 0.375*s15).astype(np.int64), (1,2,3,4,5,6))
    tabs["W10_f5_s13_14_r15b1_z6"] = make_w10(3*w12 - np.rint(1.5*s13 + 0.75*s14).astype(np.int64) - (s15 >= 3).astype(np.int64) - z6_edge)
    tabs["W10_f5_s13_14_r15h_z6"] = make_w10(3*w12 - np.rint(1.5*s13 + 0.75*s14).astype(np.int64) - (s15 >= 2).astype(np.int64) - (s15 >= 5).astype(np.int64) - z6_edge)
    # Check W10 with ONLY 4-bit popcount + 2-bit for s13, 3-bit for s14, 1-bit for s15, z6_edge, AND exact B1314:
    B1314 = 2*s13 + s14
    tabs["W10_f5_B1314_15b1_z6"] = make_w10(3*w12 - 3*(B1314 >> 2) - np.rint(0.75*(B1314 & 3)).astype(np.int64) - (s15 >= 3).astype(np.int64) - z6_edge)
    tabs["W10_f6_B1314_15b1"] = make_w10(3*w12 - 3*(B1314 >> 2) - np.rint(0.75*(B1314 & 3)).astype(np.int64) - (s15 >= 3).astype(np.int64), (1,2,3,4,5,6))
    # W9 ideal (baseline upper bound for W9)
    tabs["W9_ideal"] = 2 * np.rint((ideal_C - (T & 1)) / 2.0).astype(np.int64) + (T & 1)

    for nm in ["W10_f6_s13_14_15", "W10_f5_s13_14_r15b1_z6", "W10_f5_s13_14_r15h_z6",
               "W10_f5_B1314_15b1_z6", "W10_f6_B1314_15b1", "W9_ideal"]:
        e = tabs[nm] - ideal_C
        print(f"  NEW {nm:24s}: err=[{e.min():+5.2f},{e.max():+5.2f}] rms={np.sqrt(np.mean(e**2)):.2f}")

    # 1. Diagnose why W9_f6_s12_13_14_15_z7 failed! Check `err / tol` directly on x=4..3.13M vs W10_f5_s13_14_15_z6!
    k_all = np.empty(N, np.int8)
    q_all = np.empty(N, np.int16)
    dr_all = np.empty(N, np.int32)
    tr_val = np.empty(N, np.uint64)
    tr_tol = np.empty(N, np.int64)
    for i in range(0, N, BS):
        x = np.arange(i + 1, min(i + BS, N) + 1, dtype=np.int64)
        k, n, q, dr = num44.M.norm_root(x)
        k_all[i:i+len(x)] = k; q_all[i:i+len(x)] = q; dr_all[i:i+len(x)] = dr
        tv, tt = num44.reference(x)
        tr_val[i:i+len(x)] = tv; tr_tol[i:i+len(x)] = tt

    # Precompute P for (r1=0,r2=3), (r1=7,r2=3), (r1=0,r2=4), (r1=7,r2=4), (r1=0,r2=0)
    P_map = {}
    for r1, r2 in [(0, 3), (7, 3), (0, 4), (7, 4), (0, 0)]:
        p_all = np.empty(N, np.int32)
        for i in range(0, N, BS):
            sl = slice(i, min(i + BS, N))
            d = 2 * q_all[sl].astype(np.int64) + 1
            a, _ = a38.div(d, 7, dr_all[sl].astype(np.int64), 5, 18, 5, 0, r1)
            p, _ = a38.div(d, 7, ~a, 8, 18, 2, 0, r2)
            p_all[sl] = p
        P_map[(r1, r2)] = p_all

    # Diagnose W9_f6_s12_13_14_15_z7 at (0, 3) vs (0, 4) vs (0, 0) AND print worst |err|/tol!
    print("\n=== DIAGNOSE W9 & W10 ACROSS (r1, r2) ===")
    test_list = [
        ("W9_ideal",               0, 3),
        ("W9_f6_s12_13_14_15_z7",  0, 3),
        ("W9_f6_s12_13_14_15_z7",  0, 4),
        ("W9_f6_s12_13_14_15_z7",  0, 0),
        ("W9_f6_s12_13_14_15",     0, 4),
        ("W9_f6_s12_13_14_15",     0, 0),
        ("W9_f5_s12_13_14_z6",     0, 4),
        ("W9_f5_s12_13_14_z6",     0, 0),
        ("W10_f5_s13_14_15_z6",    0, 3),
        ("W10_f5_s13_14_15_z6",    7, 3),
        ("W10_f5_s13_14_15_z6",    0, 4),
        ("W10_f5_s13_14_15_z6",    7, 4),
        ("W10_f6_s13_14_15",       0, 3),
        ("W10_f6_s13_14_15",       7, 3),
        ("W10_f5_s13_14_r15b1_z6", 0, 3),
        ("W10_f5_s13_14_r15h_z6",  0, 3),
        ("W10_f5_s13_14_r15h_z6",  7, 3),
        ("W10_f5_B1314_15b1_z6",   0, 3),
        ("W10_f6_B1314_15b1",      0, 3),
        ("W10_f6_B1314_15b1",      7, 3),
        ("W10_f5_B1314_z6",        0, 4),
        ("W10_f5_s13_s14_z6",      0, 4),
    ]
    for nm, r1, r2 in test_list:
        C_tab = tabs[nm]
        p_all = P_map[(r1, r2)]
        mask = np.empty(N, np.int64)
        err = np.empty(N, np.int64)
        u_over = 0
        for i in range(0, N, BS):
            sl = slice(i, min(i + BS, N))
            x = np.arange(sl.start + 1, sl.stop + 1, dtype=np.int64)
            k = k_all[sl].astype(np.int64)
            q = q_all[sl].astype(np.int64)
            p = p_all[sl].astype(np.int64) ^ CODE[np.maximum(0, k - 7)]
            u = 2 * p + C_tab[(p >> 7) + 2048]
            u_over += int(np.sum((u >= 524288) | (u < -524288)))
            u = np.clip(u, -524288, 524287)
            y, _ = num44.main(q, u)
            w = observable(y, np.where(x <= 3, 8, k))
            mask[sl] = w & ((1 << 33) - 1)
            err[sl] = ((w.astype(np.uint64) << 28) + (offset(x).astype(np.uint64) << 61) - tr_val[sl]).view(np.int64)
        err[:3] = 0
        # Also check raw max|err|/tol on x=4..63 vs x=64..N!
        fitres = solve(mask, err, tr_tol, 33, bound=1e13)
        m = int(fitres['fit']['margin'])
        crot = price_rot(33, m, baseT=2)
        print(f"{nm:24s} r1={r1} r2={r2} | ov={u_over} bad={fitres['fit']['bad']:6d} "
              f"margin={m:12d} C_rot={str(round(crot,2) if crot else None):>6s}", flush=True)

if __name__ == "__main__":
    main()
