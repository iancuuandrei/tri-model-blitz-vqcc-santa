#!/usr/bin/env python3
"""10-second check of:
1) Does m=6 F1=4 K=8 (C in [0,24], ONLY 4 bits C>>1) or F1=5 K=8/9 pass LP?
2) Exact ANF & threshold structure of `eb` (1-bit chi correction!) for `ex K=7 z=8` AND `F1=5 K=8`!
3) Exact hardware formula for `eb` using `[Lpp < R_thresh]` (NO giant LUT!)!
"""
import math, os, sys, time
from pathlib import Path
import numpy as np

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"

WORK = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_v155_q35_tools")
SRC = WORK / "v155_src/srcM"; TOOLS = WORK / "v155_src/tools"
sys.argv.append(str(SRC))
sys.path.insert(0, str(SRC)); sys.path.append(str(TOOLS))
import r37_inv_40_model as RM, r54_inv_tail_dc as DC

d = np.load(WORK / "m6_full_cache.npz")
tgt, tol, d6, k6, y_st, y_ex, y_5 = d["tgt"], d["tol"], d["d6"], d["k6"], d["y_st"], d["y_ex"], d["y_5"]

def rot_eq(mg, nrot=33):
    if mg is None or mg <= 0: return None
    eps = math.pi * mg / 2.0 ** 64 / nrot
    return nrot * (0.56 * math.log2(1.0 / eps) + 5.3) / 4.0

def lp_eval(Y, k_arr, N=26, drop_lsb=False):
    if Y.min() < (1 << 26) or Y.max() >= (1 << 27):
        return -1e30, False, None
    fire, ang, fixed = DC.ring_fast(Y, k_arr, N)
    if drop_lsb: fire, ang = fire[1:], ang[1:]
    tot = fixed.copy()
    for a_, f_ in zip(ang, fire):
        tot += np.where(f_ == 1, np.uint64(a_), np.uint64(0))
    err = (tot - tgt).view(np.int64).astype(np.float64)
    fire_c = np.vstack([fire, np.ones((1, len(err)), dtype=np.uint8)])
    mg, conv, bnd, _ = DC.lp_dv(err, tol, fire_c, rounds=45)
    return mg, conv, rot_eq(mg, fire.shape[0])

# 1. Check ideal K=8 (F1=4) and K=9 (F1=5)!
for label, y, K_bits, slot_mode in [
    ("F1=4 ex K=8 ideal", y_ex, 8, True),
    ("F1=5 st K=9 ideal", y_5,  9, False),
    ("F1=5 st K=8 ideal", y_5,  8, False),
]:
    Lbits = K_bits + (1 if slot_mode else 0)
    T = y >> K_bits
    yt = (T.astype(np.float64) + 0.5) * float(1 << Lbits)
    h_id = RM.f_ideal(yt) - yt
    if slot_mode:
        slot = (T & 1) ^ 1
        hh = np.maximum(np.round((h_id - slot) / 2.0).astype(np.int64), 0)
        U = np.minimum(2 * (y + hh) + slot, (1 << 20) - 1)
        C = ((y & ((1 << K_bits) - 1)) + hh) >> K_bits
    else:
        hu = np.maximum(np.round(h_id).astype(np.int64), 0)
        U = np.minimum(y + hu, (1 << 20) - 1)
        C = ((y & ((1 << K_bits) - 1)) + hu) >> K_bits
    Y = RM.main_rows(U, d6, 6, 5, 1, "zero")
    mg33, _, r33 = lp_eval(Y, k6, 26, False)
    s33 = f"{r33:.2f}" if r33 else "FAIL"
    print(f"{label:22s}: C=[{C.min()},{C.max()}] 33r mg={mg33:11.0f} ({s33})", flush=True)

# 2. Now analyze the EXACT hardware-friendly H1_m6 on F1=4 ex K=7 z=8 (ALREADY PASSED at +73.5M!)
# AND check: what if h_half(T) = Q_h(T) * 128 + R_h(T) where Q_h(T) ONLY DEPENDS ON TOP 8 BITS Z = Tf >> 4 (and s)?!
# WAIT A SECOND!! STOP AND CHECK THIS!!
# Suppose we constrain h_half(T) = 128 * Q_0(Z, s) + r_0(Z, s) + F_1(Z, z_lo),
# where F_1(Z, z_lo) <= 46, and r_0(Z, s) in [0, 127].
# Let's check exact chi_fwd AND chi_bwd structure for ex K=7 z=8!
K_bits, nb, z_bits, par = 7, 12, 8, 1
lo_bits = nb - z_bits
Lbits = K_bits + 1
T = y_ex >> K_bits
L_K = y_ex & ((1 << K_bits) - 1)
Tt = np.arange(-(1 << nb), 1 << nb, dtype=np.int64)
s_t = (Tt < 0).astype(np.int64)
Tf_t = np.where(s_t == 1, ~Tt, Tt) & ((1 << nb) - 1)
yt = (Tt.astype(np.float64) + 0.5) * float(1 << Lbits)
h_id = RM.f_ideal(yt) - yt
t_t = (Tt & 1) ^ par
Z_t = Tf_t >> lo_bits
zlo_t = Tf_t & ((1 << lo_bits) - 1)
sh_z2 = 29 - 2 * Lbits - 2 * lo_bits - 1
sh_f1 = 28 - 2 * Lbits - lo_bits - 1
W_t = 3 * Z_t
F1_g = np.zeros_like(Tt)
for b in range(lo_bits):
    sh = sh_f1 - b
    term = ((W_t >> sh) + ((W_t >> (sh - 1)) & 1)) if sh > 0 else (W_t << (-sh))
    F1_g += ((zlo_t >> b) & 1) * term
target_g = (h_id - t_t) - F1_g
idx_p = (1 << nb) + Tf_t; idx_n = (1 << nb) - 1 - Tf_t
even_g = 0.5 * (target_g[idx_p] + target_g[idx_n])
odd_g  = 0.5 * (target_g[idx_p] - target_g[idx_n])
q_z2 = ((3 * Z_t * Z_t) >> sh_z2) if sh_z2 >= 0 else ((3 * Z_t * Z_t) << (-sh_z2))
res_ev = even_g - q_z2
F_ev = np.array([int(round(res_ev[Z_t == zi].mean())) for zi in range(1 << z_bits)], dtype=np.int64)
F_od = np.array([int(round(odd_g[Z_t == zi].mean())) for zi in range(1 << z_bits)], dtype=np.int64)
tot_g = q_z2 + F_ev[Z_t] + np.where(s_t == 1, -1, 1) * F_od[Z_t] + F1_g - t_t + 1
h_half_t = np.maximum(tot_g >> 1, 0)
max_T_pos = int(T.max()); max_L_top = int(L_K[T == max_T_pos].max())
while max_T_pos + ((max_L_top + int(h_half_t[max_T_pos + (1 << nb)])) >> K_bits) >= (1 << nb):
    F_ev[max_T_pos >> lo_bits] -= 2
    tot_g = q_z2 + F_ev[Z_t] + np.where(s_t == 1, -1, 1) * F_od[Z_t] + F1_g - t_t + 1
    h_half_t = np.maximum(tot_g >> 1, 0)

hh = h_half_t[T + (1 << nb)]
Ls = L_K + hh
C = Ls >> K_bits
Lpp = Ls & ((1 << K_bits) - 1)
c0 = C & 1
Tp = T + C
ch = C >> 1

# Check our 1-STEP FIXED POINT UNDO for C >> 1!
# Define C_approx(Tp) = (h_half_approx(Tp) >> 7), compute T_est = Tp - C_approx(Tp)
# Compare Q_h(T_est) vs Q_h(T)!!
Qh_true = hh >> 7
# What if we define Q_simple(T) = (3 * (Tf >> 4)^2) >> 12 (PURE 8-bit squarer top 6 bits, ZERO cubic!)?
# Wait: check (3 * Z^2 + ...) >> 12!
F0_hh = (q_z2 + F_ev[Z_t] + np.where(s_t == 1, -1, 1) * F_od[Z_t]) >> 1
Q0_tab = F0_hh >> 7  # pure function of (Z, s)! Wait: indexed by T!
Q0_in = Q0_tab[T + (1 << nb)]
# Forward: ch = C >> 1. Compare ch with (Q0_in + (1 - c0)) >> 1!
ch_from_Q0_in = (Q0_in + (1 - c0)) >> 1
diff_f = ch - ch_from_Q0_in
print(f"\n=== ex K=7 z=8 EXACT ARITHMETIC CHI ANALYSIS ===", flush=True)
print(f"  ch = C>>1 in [{ch.min()},{ch.max()}] (5 bits!)")
print(f"  FWD: ch - ((Q0(Z,s) + 1 - c0) >> 1) range: [{diff_f.min()}, {diff_f.max()}] (nonzero on {int((diff_f != 0).sum())}/{len(diff_f)} = {100*(diff_f!=0).mean():.2f}%)")
# Check undo: T_est = Tp - Q0(Tp), then Q0(T_est)!
Q0_p = Q0_tab[Tp + (1 << nb)]
T_est = np.clip(Tp - Q0_p, -(1 << nb), (1 << nb) - 1)
Q0_est = Q0_tab[T_est + (1 << nb)]
ch_from_Q0_est = (Q0_est + (1 - c0)) >> 1
diff_b = ch - ch_from_Q0_est
print(f"  BWD (1-step fixed point): ch - ((Q0(Tp - Q0(Tp)) + 1 - c0) >> 1) range: [{diff_b.min()}, {diff_b.max()}] (nonzero on {int((diff_b != 0).sum())}/{len(diff_b)} = {100*(diff_b!=0).mean():.2f}%)")

# Check directly using FULL h_half_t[T_est] (if we subtract C_est from Tp and check hh_est >> 7):
Qh_est = h_half_t[T_est + (1 << nb)] >> 7
ch_from_Qh_est = (Qh_est + (1 - c0)) >> 1
diff_b2 = ch - ch_from_Qh_est
print(f"  BWD (Qh(Tp - Q0(Tp))): ch - ((Qh(T_est) + 1 - c0) >> 1) range: [{diff_b2.min()}, {diff_b2.max()}] (nonzero on {int((diff_b2 != 0).sum())}/{len(diff_b2)} = {100*(diff_b2!=0).mean():.2f}%)")

# Check when diff_b2 != 0: is diff_b2 DETERMINED BY Lpp[6] (1 bit!)?
# Specifically: diff_b2 in {-1, 0, +1}! When is diff_b2 == +1 vs -1?
s_p = (Tp < 0).astype(np.int64)
nz = diff_b2 != 0
if nz.any():
    print(f"  When diff_b2 == +1 ({int((diff_b2==1).sum())}): s_p vals={np.unique(s_p[diff_b2==1])}, Lpp[6] vals={np.unique((Lpp[diff_b2==1]>>6)&1)}, Lpp range=[{Lpp[diff_b2==1].min()},{Lpp[diff_b2==1].max()}]")
    if (diff_b2 == -1).any():
        print(f"  When diff_b2 == -1 ({int((diff_b2==-1).sum())}): s_p vals={np.unique(s_p[diff_b2==-1])}, Lpp[6] vals={np.unique((Lpp[diff_b2==-1]>>6)&1)}, Lpp range=[{Lpp[diff_b2==-1].min()},{Lpp[diff_b2==-1].max()}]")
