import os
os.environ["OMP_NUM_THREADS"] = "2"
import numpy as np
from explore_m6_model import ref_norm, ref_root, nr_div_line, ref_main_w26, MAX_X
import bool_synth as BS

x = np.arange(1, MAX_X + 1, dtype=np.int64)
n, k = ref_norm(x); Q, _ = ref_root(n, 7); d = 2 * Q + 1; v7 = Q - 128; delta = n - 16 * d * d
_, v1 = nr_div_line(delta, d, 9, [0,0,0,0,1,2,3,4], F_shift=4)
_, v2 = nr_div_line(v1, d, 10, [0,0,0,1,2,3,4,5], F_shift=0)
U = -(v2 + 1) >> 1
T11 = np.arange(1 << 11, dtype=np.int64)
S11 = sum(((T11 >> i) & 1) << (2 * i - 12) for i in range(6, 11))
S10 = np.zeros(1 << 11, dtype=np.int64); S9 = np.zeros(1 << 11, dtype=np.int64)
for j in range(11):
    tj = (T11 >> j) & 1
    for i in range(j):
        ti = (T11 >> i) & 1
        if i + j >= 11: S11 += (ti & tj) << (i + j - 11)
        elif i + j == 10: S10 += (ti & tj)
        elif i + j == 9: S9 += (ti & tj)
hq = (3 * S11 + 2 * S10 + S9 + ((T11 >> 5) & 1) + 1) >> 1
cub5 = np.array([0,0,0,0,0,0,0,0,0,0,0,0,1,1,1,1,1,2,2,2,3,3,3,4,5,5,6,6,7,8,9,9], dtype=np.int64)
h_hw = np.stack([hq + cub5[T11 >> 6], np.maximum(hq - cub5[T11 >> 6], 0)], axis=0)
su = (U < 0).astype(np.int64); Tu = np.where(U < 0, ~U, U)
U_tot = U + h_hw[su, Tu >> 7]
Y4, sigs4, _ = ref_main_w26((1 << 26) + U_tot, d, 7, bt=4)
R_mod = (U_tot >> 13) & 1023
R24 = (R_mod - 24 * d) & 1023
R23 = (R24 - np.where(sigs4[23] == 0, 1, -1) * 4 * d) & 1023
R22 = (R23 - np.where(sigs4[22] == 0, 1, -1) * 2 * d) & 1023
R21 = (R22 - np.where(sigs4[21] == 0, 1, -1) * 1 * d) & 1023

for rbit in (9, 8):
    print(f"=== R[{rbit}] FUSED TRANSITIONS ===", flush=True)
    for nm, R_arr, tgt in [
        ("s23_bef", R24, sigs4[23]),
        ("s23^s22", R23, sigs4[23] ^ sigs4[22]),
        ("s22^s21", R22, sigs4[22] ^ sigs4[21]),
        ("s21_aft", R21, sigs4[21]),
        ("s21^s20", R21, sigs4[21] ^ sigs4[20]),
    ]:
        for lo_v in (4, 3, 2, 1, 0):
            vt = v7 >> lo_v; nb_v = 7 - lo_v
            key = (vt << 1) | ((R_arr >> rbit) & 1)
            o = np.argsort(key)
            if not np.any((key[o][1:] == key[o][:-1]) & (tgt[o][1:] != tgt[o][:-1])):
                uk, idx = np.unique(key, return_index=True)
                Xr = np.array([[(int(kv) >> i) & 1 for i in range(nb_v + 1)] for kv in uk], dtype=np.uint8)
                p = BS.synthesize_min_and(Xr, tgt[idx].astype(np.uint8), max_and=5, conf_budget=25000)
                rv = p["r"] if p else ">5"
                print(f"  {nm:10s}: v[{lo_v}..6]+R[{rbit}] ({nb_v+1}b, {len(uk):3d} rows) -> min_AND = {rv}", flush=True)
                break
