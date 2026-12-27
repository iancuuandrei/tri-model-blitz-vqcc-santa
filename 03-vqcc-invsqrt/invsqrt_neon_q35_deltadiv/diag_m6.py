#!/usr/bin/env python3
"""Quick 5-second error-budget breakdown per stage for m=6 (and m=5) over ALL 3,133,452 inputs."""
import os, math, time
os.environ["OMP_NUM_THREADS"] = "2"
import numpy as np
from explore_m6_model import get_reference, ref_norm, ref_root, nr_div_line, ref_main_w26, solve_lp_w26, MAX_X

target, tol = get_reference()
x = np.arange(1, MAX_X + 1, dtype=np.int64)
n, k = ref_norm(x)
Q, _ = ref_root(n, 6)
d = 2 * Q + 1
S = 3
delta = n - 64 * d * d
eps = delta.astype(np.float64) / (64.0 * d.astype(np.float64) ** 2)
u_lin_ex = -0.5 * eps * (2.0 ** 26)
u_full_ex = ((1.0 / np.sqrt(1.0 + eps)) - 1.0) * (2.0 ** 26)

# 1. Exact ideal U_full_ex rounded -> MAIN(bt=0, 4, 5, 6)
for bt in (0, 3, 4, 5, 6):
    U_id = np.rint(u_full_ex).astype(np.int64)
    Y, sm, fm = ref_main_w26((1 << 26) + U_id, d, 6, bt=bt)
    # Check Y error vs exact 2^36 / sqrt(n)
    y_ex = (2.0 ** 36) / np.sqrt(n.astype(np.float64))
    y_err = np.abs(Y.astype(np.float64) - y_ex)
    # 1 tol unit in Y units = 2^-24 * (2^36 / sqrt(n)) = 2^12 / sqrt(n) in [2.0, 4.0]
    tol_y = (2.0 ** 12) / np.sqrt(n.astype(np.float64))
    print(f"IDEAL_U -> MAIN(bt={bt}): max |Y-y_ex| = {y_err.max():.3f}, max err/tol = {(y_err/tol_y).max():.4f}x", flush=True)

# 2. Check DIV1 + DIV2 error on U vs u_lin_ex!
print("\n--- DIV1 + DIV2 error in LSBs of U (1 tol = 4.0 LSBs of U!) ---")
for name, F1, a1, s1, a2, s2 in [
    ("F5_L6[001234]_L7[0012345]", 5, 12, [0,0,1,2,3,4],     12, [0,0,1,2,3,4,5]),
    ("F5_L6[000123]_L7[0001234]", 5, 12, [0,0,0,1,2,3],     12, [0,0,0,1,2,3,4]),
    ("F5_L7[0012345]_L6[001234]", 5, 12, [0,0,1,2,3,4,5],   13, [0,0,1,2,3,4]),
    ("F6_L6[000123]_L6[000123]",  6, 13, [0,0,0,1,2,3],     13, [0,0,0,1,2,3]),
    ("F6_L5[00123]_L7[0012345]",  6, 13, [0,0,1,2,3],       13, [0,0,1,2,3,4,5]),
    ("F6_L6[001234]_L6[001234]",  6, 13, [0,0,1,2,3,4],     13, [0,0,1,2,3,4]),
    ("F5_L7[0001234]_L6[000123]", 5, 12, [0,0,0,1,2,3,4],   13, [0,0,0,1,2,3]),
    ("F6_L5[00012]_L7[0001234]",  6, 13, [0,0,0,1,2],       13, [0,0,0,1,2,3,4]),
    ("F5_L6[000012]_L7[0000123]", 5, 12, [0,0,0,0,1,2],     12, [0,0,0,0,1,2,3]),
]:
    _, v1 = nr_div_line(delta, d, a1, s1, F_shift=F1)
    # Check v1 error vs exact (delta/d)*2^(F1+len(s1)+1)
    v1_ex = (delta.astype(np.float64) / d.astype(np.float64)) * (1 << (F1 + len(s1) + 1))
    e1_in_U = np.abs(v1 - v1_ex) * (1 << len(s2)) / d.astype(np.float64)
    _, v2 = nr_div_line(v1, d, a2, s2, F_shift=0)
    U = -(v2 + 1) >> 1
    eU = np.abs(U.astype(np.float64) - u_lin_ex)
    print(f"  {name:28s}: n1={a1+len(s1)+2:2d}, n2={a2+len(s2)+2:2d} | max e1_U={e1_in_U.max():.3f}, max |U-u_lin|={eU.max():.3f} ({eU.max()/4.0:.3f}x tol)", flush=True)

# 3. Test full LP on the BEST config above!
print("\n--- Testing full LP with F6_L6[000123]_L6[000123] + ideal H1 + MAIN(bt=4,5) ---")
_, v1 = nr_div_line(delta, d, 13, [0,0,0,1,2,3], F_shift=6)
_, v2 = nr_div_line(v1, d, 13, [0,0,0,1,2,3], F_shift=0)
U = -(v2 + 1) >> 1
uf = U.astype(np.float64)
hf = 1.5*uf**2/2**26 + 2.5*uf**3/2**52 + 4.375*uf**4/2**78 + 7.875*uf**5/2**104
U_tot = U + np.rint(hf).astype(np.int64)
for bt in (4, 5):
    Y, sm, fm = ref_main_w26((1 << 26) + U_tot, d, 6, bt=bt)
    lp = solve_lp_w26(Y, k, target, tol, n_tun_wraps=7)
    print(f"  bt={bt}: raw_worst={lp['raw_worst_ratio']:.4f}x, raw_m={lp['raw_margin']:.3e} | "
          f"LP_m={lp['final_margin']:.3e}, worst={lp['worst_ratio']:.4f}x @x={lp['worst_rat_x']}, C_rot={lp['c_rot']:.2f}", flush=True)
