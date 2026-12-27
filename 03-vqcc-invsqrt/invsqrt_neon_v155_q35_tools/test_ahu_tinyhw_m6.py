#!/usr/bin/env python3
"""10-second test: pure H1C pair-XOR quadratic (0 extra wires! ~45 Tof fwd!) + tiny 5b cub5 + 4b sl4*B + 4b ev4
for m=6 F1=4 ex K=6 (nb=13)! Checks 33r/32r LP margin AND exact 0-error analytic undo!"""
import math, os, sys
from pathlib import Path
import numpy as np

os.environ["OMP_NUM_THREADS"] = "2"
WORK = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_v155_q35_tools")
SRC = WORK / "v155_src/srcM"; TOOLS = WORK / "v155_src/tools"
sys.argv.append(str(SRC))
sys.path.insert(0, str(SRC)); sys.path.append(str(TOOLS))
import r37_inv_40_model as RM, r54_inv_tail_dc as DC

d = np.load(WORK / "m6_full_cache.npz")
tgt, tol, d6, k6, y_ex = d["tgt"], d["tol"], d["d6"], d["k6"], d["y_ex"]

K_bits, nb, par = 6, 13, 1
Lbits = K_bits + 1  # 7
T = y_ex >> K_bits
L_K = y_ex & ((1 << K_bits) - 1)
Tt = np.arange(-(1 << nb), 1 << nb, dtype=np.int64)
s_t = (Tt < 0).astype(np.int64)
Tf_t = np.where(s_t == 1, ~Tt, Tt) & ((1 << nb) - 1)
yt = (Tt.astype(np.float64) + 0.5) * float(1 << Lbits)
h_id = RM.f_ideal(yt) - yt
t_t = (Tt & 1) ^ par

# Pure pair-XOR quadratic in U-units (1 guard bit Gd = 1 U):
# Exact quadratic in U-units is (3/2) * Tf - sum_{i<j} (3 * 2^{i+j-14}) * (Tf_i ^ Tf_j)
# Note: (3/2) * Tf = Tf + (Tf >> 1)  (EXACT for even Tf, -0.5 for odd Tf -> average -0.25!)
# Pair weights in U-units (sh_u = 14):
#   i+j >= 14: 3 << (i+j - 14)   [exact! 30 pairs]
#   i+j == 13: 1.5 -> alternate 2, 1 (6 pairs!)
#   i+j == 12: 0.75 -> 1 (6 pairs!)
A_u = Tf_t + (Tf_t >> 1)
alt = 0
for j in range(nb):
    for i in range(j):
        if i + j >= 14:
            A_u = A_u - (3 << (i + j - 14)) * (((Tf_t >> i) ^ (Tf_t >> j)) & 1)
        elif i + j == 13:
            w = 2 if (alt % 2 == 0) else 1
            alt += 1
            A_u = A_u - w * (((Tf_t >> i) ^ (Tf_t >> j)) & 1)
        elif i + j == 12:
            A_u = A_u - (((Tf_t >> i) ^ (Tf_t >> j)) & 1)

Z_t = Tf_t >> 5  # 8 bits
A_t = Z_t >> 3   # 5 bits
B_t = Z_t & 7    # 3 bits
A4  = Z_t >> 4   # 4 bits

target_g = (h_id - t_t) - A_u
idx_p = (1 << nb) + Tf_t; idx_n = (1 << nb) - 1 - Tf_t
even_g = 0.5 * (target_g[idx_p] + target_g[idx_n])
odd_g  = 0.5 * (target_g[idx_p] - target_g[idx_n])

sl_tab = np.array([int(round(2.0 * 3.0 * 160.0 * (((16 * a4 + 8) / 256.0) ** 2) / 256.0)) for a4 in range(16)], dtype=np.int64)
cub_sl = (sl_tab[A4] * B_t) >> 1
cub5 = np.array([int(round((odd_g - cub_sl)[A_t == ai].mean())) for ai in range(32)], dtype=np.int64)
ev4  = np.array([int(round(even_g[A4 == ai].mean())) for ai in range(16)], dtype=np.int64)

tot_g = A_u + ev4[A4] + np.where(s_t == 1, -1, 1) * (cub5[A_t] + cub_sl) + ((Tf_t & 1) ^ s_t)
h_half_t = np.maximum(tot_g >> 1, 0)
max_T_pos = int(T.max()); max_L_top = int(L_K[T == max_T_pos].max())
while max_T_pos + ((max_L_top + int(h_half_t[max_T_pos + (1 << nb)])) >> K_bits) >= (1 << nb):
    ev4[max_T_pos >> 9] -= 2
    tot_g = A_u + ev4[A4] + np.where(s_t == 1, -1, 1) * (cub5[A_t] + cub_sl) + ((Tf_t & 1) ^ s_t)
    h_half_t = np.maximum(tot_g >> 1, 0)

seen = np.zeros(len(Tt), dtype=bool); seen[T + (1 << nb)] = True
err_u = (2 * h_half_t + t_t - h_id)[seen]
hh = h_half_t[T + (1 << nb)]
slot = (T & 1) ^ par
Ls = L_K + hh
C = Ls >> K_bits; Lpp = Ls & ((1 << K_bits) - 1); c0 = C & 1; Tp = T + C; ch = C >> 1
U = 2 * (y_ex + hh) + slot
c0_bad = int((c0 != ((Tp & 1) ^ slot ^ par)).sum())
inj = len(np.unique(U)) == len(np.unique(y_ex))

Y = RM.main_rows(U, d6, 6, 5, 1, "zero")
for drop in (False, True):
    fire, ang, fixed = DC.ring_fast(Y, k6, 26)
    if drop: fire, ang = fire[1:], ang[1:]
    tot = fixed.copy()
    for a_, f_ in zip(ang, fire): tot += np.where(f_ == 1, np.uint64(a_), np.uint64(0))
    err = (tot - tgt).view(np.int64).astype(np.float64)
    fire_c = np.vstack([fire, np.ones((1, len(err)), dtype=np.uint8)])
    mg, _, _, _ = DC.lp_dv(err, tol, fire_c, rounds=45)
    nr = fire.shape[0]
    eps = math.pi * max(mg, 1.0) / 2.0 ** 64 / nr
    req = nr * (0.56 * math.log2(1.0 / eps) + 5.3) / 4.0 if mg > 0 else float("inf")
    print(f"  {nr}r: mg={mg:11.0f} (rot_eq={req:.2f})", flush=True)

print(f"A_u pair-XOR + tiny cub5/sl4/ev4: err=[{err_u.min():+.2f},{err_u.max():+.2f}] C=[{C.min()},{C.max()}] c0b={c0_bad} inj={inj}")
print(f"  ev4={ev4.tolist()} | cub5={cub5.tolist()} | sl4={sl_tab.tolist()}")

# Check 0-error analytic undo with 5-bit Q_sq AND check if Qh_est ONLY needs top 8 bits (NO zlo!!)!
s_p = (Tp < 0).astype(np.int64)
Tf_p = np.where(s_p == 1, ~Tp, Tp) & ((1 << nb) - 1)
Zz = Tf_p >> (nb - 5)
Q_sq_p = (3 * Zz * Zz) >> 5
T_est = np.clip(Tp - Q_sq_p, -(1 << nb), (1 << nb) - 1)
hh_est = h_half_t[T_est + (1 << nb)]
Qh_est = hh_est >> K_bits; rh_est = hh_est & ((1 << K_bits) - 1)
ch_est = (Qh_est + (1 - c0)) >> 1
b_ovf_est = c0 ^ (Qh_est & 1)
tb = K_bits - 1
pp = ((s_p == 1) & (b_ovf_est == 0) & (((Lpp >> tb) & 1) == 0) & (((rh_est >> tb) & 1) == 1)).astype(np.int64)
pn = ((s_p == 0) & (b_ovf_est == 1) & (((Lpp >> tb) & 1) == 1) & (((rh_est >> tb) & 1) == 0)).astype(np.int64)
print(f"  UNDO 5b Q_sq exact errors = {int((ch != (ch_est + pp - pn)).sum())} / 3133452")
# Check how many bits of A_u are actually needed in Pass 1 (mod 256) vs Pass 2 (Qh = tot_g >> 7)!
print(f"  tot_g range: [{tot_g.min()}, {tot_g.max()}] (min>=0? {(tot_g>=0).all()})")
