"""Inspect the EXACT Boolean structure of C = (2*L + h[T+2048]) >> 8 on (c0, ln6, z0..z4) (114 unified care points!)
AND check exact multiplicative complexity of:
  1. b3 alone, b2 alone, b1/c1 alone
  2. (res_f0, diff) jointly on 6 inputs (for RECOVER!)
  3. (b1, b2, b3) jointly on 7 inputs (for 1-CARRY ZERO-RECOVER HO!)
"""
import sys, time
sys.path.insert(0, "/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_neon_q36_front_ho_sub59k/work_cr")
sys.path.insert(0, "/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_neon_q36_front_ho_sub59k/work_cr/vendor")
import numpy as np
from folded import correction

h = correction()
d = np.load("/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_neon_q36_front_ho_sub59k/work_cr/tmp/root.npz")
P = np.unique(d['p'])
T_old = P >> 7
L = P & 127
ht = h[T_old + 2048]
N_reg = 2 * P + ht
L_new = (N_reg >> 1) & 127
T_new = N_reg >> 8
C_val = T_new - T_old
negC = (-C_val) & 15
c0 = C_val & 1
ln6 = (L_new >> 6) & 1
s_old = (T_old >> 11) & 1
s_new = (T_new >> 11) & 1
zo = [((T_old >> (10 - k)) & 1) ^ s_old for k in range(5)]
zn = [((T_new >> (10 - k)) & 1) ^ s_new for k in range(5)]

# Build unified 114-point table keyed by (z_int in 0..31, c0 in 0..1, ln6 in 0..1)
tab = {}
for zarr in (zo, zn):
    z5 = (zarr[0]<<4) | (zarr[1]<<3) | (zarr[2]<<2) | (zarr[3]<<1) | zarr[4]
    for i in range(len(P)):
        key = (int(z5[i]), int(c0[i]), int(ln6[i]))
        val = int(C_val[i])
        if key in tab:
            assert tab[key] == val
        else:
            tab[key] = val

print(f"Unified care set: {len(tab)} / 128")
print("z5   (bin)  | c0=0,l=0  c0=0,l=1 | c0=1,l=0  c0=1,l=1 | dep_l6?")
for z5 in range(32):
    vals = [tab.get((z5, cc, ll), None) for cc in (0, 1) for ll in (0, 1)]
    dep0 = vals[0] is not None and vals[1] is not None and vals[0] != vals[1]
    dep1 = vals[2] is not None and vals[3] is not None and vals[2] != vals[3]
    fs = [f"{v:+2d}" if v is not None else " ." for v in vals]
    flag = ("DEP0 " if dep0 else "     ") + ("DEP1" if dep1 else "")
    print(f"{z5:2d} ({z5:05b}) |    {fs[0]}        {fs[1]}    |    {fs[2]}        {fs[3]}    | {flag}")
