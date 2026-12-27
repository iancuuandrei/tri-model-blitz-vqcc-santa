"""opt_ho_and_main_fast.py — Fast Windows Python sweep for:
  1. DIV1=delta/d (F1=5, F2=1 & F1=4, F2=1) exact coll==0 buildable HO (S_main=15, S_half=15 + smooth cube)!
  2. Cont-root single-carry Bit-8 HO (NO z_13, NO z_14, NO c_6!) exact coll==0 + 32r/33r LP margin!
  3. Audit & shrink ALL Boolean nets in main_bool_nets.json (especially y6: 20 ANDs -> <= 6 ANDs, y5_post14: 11 -> <= 6 ANDs, ret_v4: 11 -> <= 6 ANDs!).
"""
from __future__ import annotations

import gc
import json
import os
import sys
import numpy as np

sys.path.insert(0, r"D:\tri-model-blitz\00-alphaevolve-arena\research\sota_repos\jakedamico-vqcc\docs\invsqrt\tools")
import imodel
from compare_q35_champions import MAX_X, norm_root_m
from test_deltad_v2 import div1_delta_over_d_s5
from test_deltad_19b import div2_19b_s8
from test_deltad_3m_lp import solve_lp_exact


def signed_z_from_P(P: np.ndarray):
    Pu = P & ((1 << 19) - 1)
    z = [None, ((Pu >> 18) & 1).astype(np.int64)]
    for j in range(2, 20):
        z.append((1 - ((Pu >> (19 - j)) & 1)).astype(np.int64))
    return z


def eval_deltad_smooth_ho(P: np.ndarray, S_main: int = 15, S_half: int = 15, cube_mode: str = "H5", off: int = -1):
    """Exact buildable pair-sum HO for DIV1 = delta/d:
      C_ideal = 1.5 * P^2/2^25 + 2.5 * P^3/2^51 + 4.375 * P^4/2^77
    Note: 1.5 * 2^(13-i-j) = 3 * 2^(12-i-j)!
    Keeping S_main = 15 (down to weight 2^-2 = 0.25) and S_half = 15 (weight 2^-3 = 0.125):
    Wait: why did cube_bits=6 have 53 collisions in design_ho_deltad_vs_cr.py?
    Let's check WHERE the collisions were (cube jump vs S_half jump!)!
    """
    z = signed_z_from_P(P)
    # Accumulate in units of 2^-3 (= 1/8) so S_main, S_half up to 16 are exact!
    acc8 = np.zeros_like(P, dtype=np.int64)
    for i in range(1, 16):
        for j in range(i + 1, 19):
            pij = 1 - (z[i] ^ z[j])
            if i + j <= S_main:
                acc8 += pij << (16 - i - j)   # weight 2^(13-i-j) = 2^(16-i-j) / 8
            if i + j <= S_half:
                acc8 += pij << (15 - i - j)   # weight 2^(12-i-j) = 2^(15-i-j) / 8

    # Smooth cubic+quartic:
    if cube_mode.startswith("H"):
        cb = int(cube_mode[1:])
        sh = 19 - cb
        H_c = P >> sh
        P_c = (H_c << sh) + (1 << (sh - 1))
        tc = -P_c.astype(np.float64) / (1 << 25)
        c34_8 = np.floor((1 << 30) * (-0.3125 * tc**3 + (35.0 / 128.0) * tc**4) + 0.5).astype(np.int64)
    elif cube_mode == "poly_triples":
        # Exact smooth cubic from top 6 digits (step = 2^13 -> max jump < 0.8!) evaluated at 1/8 precision
        sh = 19 - 7
        H_c = P >> sh
        P_c = (H_c << sh) + (1 << (sh - 1))
        tc = -P_c.astype(np.float64) / (1 << 25)
        c34_8 = np.floor((1 << 30) * (-0.3125 * tc**3 + (35.0 / 128.0) * tc**4) + 0.5).astype(np.int64)
    else:
        c34_8 = np.zeros_like(P, dtype=np.int64)

    t = -P.astype(np.float64) / (1 << 25)
    C_id = (1 << 27) * (0.375 * t**2 - 0.3125 * t**3 + (35.0 / 128.0) * t**4)
    C_raw = (acc8 + c34_8 + 4) >> 3
    base_c = int(round(float(np.mean(C_id - C_raw))))
    return C_raw + base_c + off, C_id


def audit_main_nets():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    print("=== 1. CURRENT main_bool_nets.json SIZES ===", flush=True)
    with open(os.path.join(base_dir, "main_bool_nets.json")) as fp:
        mdata = json.load(fp)
    for k, v in mdata.items():
        print(f"  {k:22s}: {len(v['nodes']):2d} ANDs | in={v['in_names']}", flush=True)


def check_deltad_ho():
    print("\n=== 2. DIV1=delta/d COLLISION DIAGNOSIS & SMOOTH HO (F1=5,F2=1 & F1=4,F2=1) ===", flush=True)
    xs = np.arange(1, MAX_X + 1, dtype=np.int64)
    k, n, Q, d, delta = norm_root_m(xs, m=7)
    for F1, F2 in [(5, 1), (4, 1)]:
        s1, _ = div1_delta_over_d_s5(Q, delta, F1=F1, rows=18)
        D19 = (1 - s1[1]) << 18
        for j in range(2, 19):
            D19 = D19 + (s1[j] << (19 - j))
        D19 = imodel._wrap(D19 + (s1[19] ^ ((k == 8) | (k == 9)).astype(np.int64)), 19)
        del s1; gc.collect()
        z2, _ = div2_19b_s8(Q, D19, F2=F2, rows=18)
        _, P19 = imodel.quotient(z2)
        del D19, z2; gc.collect()
        uP = np.unique(P19)
        print(f"\n  [F1={F1}, F2={F2}] uniq P19={len(uP):,d}, range=[{uP.min()}, {uP.max()}]", flush=True)

        # Check ideal C collisions first!
        t = -uP.astype(np.float64) / (1 << 25)
        C_id = np.floor((1 << 27) * (0.375 * t**2 - 0.3125 * t**3 + (35.0 / 128.0) * t**4) + 0.5).astype(np.int64)
        raw_id = 2 * uP + C_id - 1
        print(f"    IDEAL C: C_range=[{C_id.min()},{C_id.max()}], wr={int(np.count_nonzero((raw_id<-(1<<19))|(raw_id>=(1<<19))))}, coll={len(uP)-len(np.unique(raw_id))}", flush=True)

        for Sm, Sh, cm in [
            (14, 14, "H4"), (14, 14, "H5"), (14, 14, "H6"),
            (15, 14, "H4"), (15, 14, "H5"), (15, 15, "H4"), (15, 15, "H5"),
            (15, 15, "H6"), (16, 15, "H5"), (16, 15, "H6"), (16, 16, "H6"),
        ]:
            Cu, Cidu = eval_deltad_smooth_ho(uP, Sm, Sh, cm, off=-1)
            err = Cu - Cidu
            raw_u = 2 * uP + Cu
            wr = int(np.count_nonzero((raw_u < -(1 << 19)) | (raw_u >= (1 << 19))))
            coll = len(uP) - len(np.unique(raw_u))
            tag = "OK!" if (wr == 0 and coll == 0) else "SKIP"
            print(f"    S=({Sm},{Sh}) {cm}: C=[{Cu.min()},{Cu.max()}] err=[{err.min():+.2f},{err.max():+.2f}] rms={np.sqrt(np.mean(err**2)):.2f} wr={wr} coll={coll} {tag}", flush=True)
            if wr == 0 and coll == 0 and (Sm <= 15):
                # Test full 3.13M LP!
                C_all, _ = eval_deltad_smooth_ho(P19, Sm, Sh, cm, off=-1)
                N20 = imodel._wrap((2 * P19 + C_all) ^ ((k == 9) | (k == 10)).astype(np.int64), 20)
                y_m, _ = imodel.main_div(Q, N20, tail=7, top=18)
                W = imodel.end_word(k, y_m, digits=26, junk=True)
                del C_all, N20, y_m; gc.collect()
                sl32, mr32, cr32 = solve_lp_exact(xs, W, k, drop_lsb=True)
                sl33, mr33, cr33 = solve_lp_exact(xs, W, k, drop_lsb=False)
                del W; gc.collect()
                print(f"      -> 3.13M LP: 32r={sl32:11.0f} ({mr32:.4f}x, C~{cr32:.1f}) | 33r={sl33:11.0f} (C~{cr33:.1f})", flush=True)
        del P19, uP; gc.collect()


if __name__ == "__main__":
    audit_main_nets()
    check_deltad_ho()
