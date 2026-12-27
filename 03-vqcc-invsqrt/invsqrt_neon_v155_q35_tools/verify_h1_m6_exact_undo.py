#!/usr/bin/env python3
"""5-second exact verification of:
1) Zero-error analytic undo formula for ch = C >> 1 in `ex K=7 z=8` (NO 11-input LUT, NO SAT!)
2) Even cleaner: check if `Q0(Z, s) = (3 * Z^2) >> 12` (PURE squarer, NO cubic in Q0!) still gives diff in {0, 1}
   AND check how simple F0(Z, s) is (cubic via 5-bit table + linear slope -> ~20 ANDs instead of 8-bit LUT!)
"""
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

K_bits, nb, z_bits, par = 7, 12, 8, 1
lo_bits = nb - z_bits  # 4
Lbits = K_bits + 1     # 8
T = y_ex >> K_bits
L_K = y_ex & ((1 << K_bits) - 1)
Tt = np.arange(-(1 << nb), 1 << nb, dtype=np.int64)
s_t = (Tt < 0).astype(np.int64)
Tf_t = np.where(s_t == 1, ~Tt, Tt) & ((1 << nb) - 1)
yt = (Tt.astype(np.float64) + 0.5) * float(1 << Lbits)
h_id = RM.f_ideal(yt) - yt
t_t = (Tt & 1) ^ par

# Decompose Tf = 16*Z + zlo (Z: 8 bits, zlo: 4 bits)
# AND decompose Z = 8*A + B (A: 5 bits 0..31, B: 3 bits 0..7) for TINY cubic!
Z_t = Tf_t >> lo_bits
zlo_t = Tf_t & ((1 << lo_bits) - 1)
A_t = Z_t >> 3  # 5 bits!
B_t = Z_t & 7   # 3 bits!

# 1) Quadratic exact in U-units (Gd = 1 U):
#    (3 / 2^12) * (16*Z + zlo + 0.5)^2
#    = (3 / 16) * Z^2  +  (3 / 128) * Z * (zlo + 0.5)  +  (3/4096)*(zlo+0.5)^2
#    In U-units:
#    - q_z2 = (3 * Z^2) >> 4  (exact to +-0.5 U! 14 bits: 0..12192)
#    - F1_g = sum_{b=0}^3 zlo[b] * round(3 * Z / 2^{7-b})  (18 cadd bits!)
W_t = 3 * Z_t
F1_g = np.zeros_like(Tt)
for b in range(lo_bits):
    sh = 7 - b
    term = (W_t >> sh) + ((W_t >> (sh - 1)) & 1)
    F1_g += ((zlo_t >> b) & 1) * term

# 2) Tiny hardware cubic on 5-bit A + 3-bit B (NO 8-bit LUT!!):
#    cub_ideal(Z) ≈ 160 * (Z/256)^3 = 160 * (A/32)^3 + (15/2) * (A/32)^2 * B + ...
#    Let cub5(A) = round(160 * ((8*A + 3.5)/256)^3)  (5-bit table, 32 entries, 0..155!)
#    Let sl3(A>>2) = round(7.5 * (A/32)^2) -> ONLY depends on top 3 bits of A (0..7) or 4 bits of A!
target_g = (h_id - t_t) - F1_g
idx_p = (1 << nb) + Tf_t; idx_n = (1 << nb) - 1 - Tf_t
even_g = 0.5 * (target_g[idx_p] + target_g[idx_n])
odd_g  = 0.5 * (target_g[idx_p] - target_g[idx_n])
q_z2 = (3 * Z_t * Z_t) >> 4

# Fit 5-bit cub5(A) + 4-bit slope4(A>>1) * B + 4-bit quartic ev4(A>>1)!!
A4 = Z_t >> 4  # 4 bits (0..15)!
# Slope of cubic wrt B (0..7) is ~ 7.5 * (Z/256)^2 -> in [0, 7] (3 bits!), function of 4-bit A4!
sl_tab = np.zeros(16, dtype=np.int64)
for a4 in range(16):
    # center of bin a4 is (16*a4 + 8)/256
    z_mid = (16 * a4 + 8) / 256.0
    sl_tab[a4] = int(round(3.0 * 160.0 * (z_mid ** 2) / 256.0))
cub_sl = sl_tab[A4] * B_t
# Now fit 5-bit cub5(A) and 4-bit ev4(A4) to residuals!
cub5 = np.array([int(round((odd_g - cub_sl)[A_t == ai].mean())) for ai in range(32)], dtype=np.int64)
ev4  = np.array([int(round((even_g - q_z2)[A4 == ai].mean())) for ai in range(16)], dtype=np.int64)

cub_hw = cub5[A_t] + cub_sl
tot_g = q_z2 + ev4[A4] + np.where(s_t == 1, -1, 1) * cub_hw + F1_g - t_t + 1
h_half_t = np.maximum(tot_g >> 1, 0)
max_T_pos = int(T.max()); max_L_top = int(L_K[T == max_T_pos].max())
while max_T_pos + ((max_L_top + int(h_half_t[max_T_pos + (1 << nb)])) >> K_bits) >= (1 << nb):
    ev4[max_T_pos >> 8] -= 2
    tot_g = q_z2 + ev4[A4] + np.where(s_t == 1, -1, 1) * cub_hw + F1_g - t_t + 1
    h_half_t = np.maximum(tot_g >> 1, 0)

seen = np.zeros(len(Tt), dtype=bool); seen[T + (1 << nb)] = True
err_u = (2 * h_half_t + t_t - h_id)[seen]
hh = h_half_t[T + (1 << nb)]
slot = (T & 1) ^ par
Ls = L_K + hh
C = Ls >> K_bits
Lpp = Ls & ((1 << K_bits) - 1)
c0 = C & 1
Tp = T + C
U = 2 * (y_ex + hh) + slot
c0_bad = int((c0 != ((Tp & 1) ^ slot ^ par)).sum())
inj = len(np.unique(U)) == len(np.unique(y_ex))

Y = RM.main_rows(U, d6, 6, 5, 1, "zero")
fire, ang, fixed = DC.ring_fast(Y, k6, 26)
tot = fixed.copy()
for a_, f_ in zip(ang, fire): tot += np.where(f_ == 1, np.uint64(a_), np.uint64(0))
err = (tot - tgt).view(np.int64).astype(np.float64)
fire_c = np.vstack([fire, np.ones((1, len(err)), dtype=np.uint8)])
mg33, _, _, _ = DC.lp_dv(err, tol, fire_c, rounds=45)
eps33 = math.pi * max(mg33, 1.0) / 2.0 ** 64 / 33
r33 = 33 * (0.56 * math.log2(1.0 / eps33) + 5.3) / 4.0 if mg33 > 0 else float("inf")
print(f"TINY-HW (5b cub5 + 4b sl3*B + 4b ev4 + 4b F1): err=[{err_u.min():+.2f},{err_u.max():+.2f}] c0b={c0_bad} inj={inj}")
print(f"  33r: mg={mg33:.0f} (rot_eq={r33:.2f}) | cub5={cub5.tolist()} | sl={sl_tab.tolist()} | ev4={ev4.tolist()}")

# 3) EXACT ZERO-ERROR UNDO CHECK FOR ch = C >> 1!!
#    Let Q_sq(T) = (3 * Z^2) >> 12  (ONLY 8-bit squarer top 6 bits — NO cubic, NO F1, NO LUT!)
#    Wait: check BOTH Q_sq(T) and Q_full(T) = h_half_t[T] >> 7!
ch = C >> 1
s_p = (Tp < 0).astype(np.int64)
Tf_p = np.where(s_p == 1, ~Tp, Tp) & ((1 << nb) - 1)
Z_p = Tf_p >> 4
Q_sq_p = (3 * Z_p * Z_p) >> 12  # pure 8-bit squarer!
T_est = np.clip(Tp - Q_sq_p, -(1 << nb), (1 << nb) - 1)
# Evaluate h_half_t[T_est]!
hh_est = h_half_t[T_est + (1 << nb)]
Qh_est = hh_est >> 7
rh_est = hh_est & 127
ch_est = (Qh_est + (1 - c0)) >> 1
diff = ch - ch_est
print(f"\n=== EXACT ANALYTIC UNDO CHECK (T_est = Tp - ((3*Z_p^2)>>12)) ===")
print(f"  diff = ch - ((Qh(T_est)+1-c0)>>1) range: [{diff.min()}, {diff.max()}], counts: -1:{int((diff==-1).sum())} 0:{int((diff==0).sum())} +1:{int((diff==1).sum())}")
for val in (-1, 1):
    mk = diff == val
    if mk.any():
        print(f"  diff=={val:+d} ({int(mk.sum())}): s_p={np.unique(s_p[mk])}, Lpp=[{Lpp[mk].min()},{Lpp[mk].max()}], rh_est=[{rh_est[mk].min()},{rh_est[mk].max()}], c0={np.unique(c0[mk])}")

# Check exact analytic correction:
#   When diff == +1: s_p==1 AND Lpp < 32 AND rh_est >= 96? Test exact 1-bit predicate!
for th_l, th_r in [(32, 96), (64, 64), (16, 112)]:
    pred = ((s_p == 1) & (Lpp < th_l) & (rh_est >= th_r)).astype(np.int64)
    # Wait: could pred fire when diff == 0?! Check!
    bad_p = int((pred != (diff == 1)).sum())
    bad_n = int(((diff == -1)).sum())
    # Also check pred_neg: when diff == -1, s_p==0 AND Lpp >= 96 AND rh_est < 32!
    pred_n = ((s_p == 0) & (Lpp >= 128 - th_l) & (rh_est < 128 - th_r)).astype(np.int64)
    tot_bad = int((ch != (ch_est + pred - pred_n)).sum())
    print(f"  Rule (L<{th_l}, rh>={th_r}): exact_errors = {tot_bad} / 3133452 (fp={int(((pred==1)&(diff!=1)).sum())}, fn={int(((pred==0)&(diff==1)).sum())}, neg_err={int((pred_n!=(diff==-1)).sum())})")

# EVEN BETTER: Test 2-bit predicate using exact b_ovf = c0 ^ (Qh_est & 1)!!
# Think: when diff == +1, Qh(T) = Qh_est + 1 (or +2), so C = Qh(T) + b_ovf_true = Qh_est + 2 (same parity as Qh_est -> b_ovf_est == 0!)
# That means b_ovf_est == 0 (thinking Lpp >= rh_est, so Lpp should be >= 112!), YET Lpp < 32!!
# Check: pred = (b_ovf_est == 0) & (Lpp < 64) & (rh_est >= 64)  (NO EVEN NEEDING s_p?!)
b_ovf_est = c0 ^ (Qh_est & 1)
pred_pos = ((b_ovf_est == 0) & (Lpp < 64) & (rh_est >= 64)).astype(np.int64)
pred_neg = ((b_ovf_est == 1) & (Lpp >= 64) & (rh_est < 64)).astype(np.int64)
tot_bad_1bit = int((ch != (ch_est + pred_pos - pred_neg)).sum())
print(f"\n*** 1-BIT-TOP-OF-Lpp + 1-BIT-TOP-OF-rh RULE (LITERALLY 2 CCXs!!) ***")
print(f"  b_ovf_est = c0 ^ Qh_est[0]; pred_pos = (~b_ovf_est) & (~Lpp[6]) & rh_est[6]; pred_neg = b_ovf_est & Lpp[6] & (~rh_est[6])")
print(f"  EXACT ERRORS ACROSS ALL 3,133,452 INPUTS = {tot_bad_1bit} !!")
# Also check with T_est = Tp - (Q_sq_p + 1) or using Qh_p directly (NO T_est subtraction at all!!)!
hh_p = h_half_t[Tp + (1 << nb)]
Qh_p = hh_p >> 7; rh_p = hh_p & 127
ch_p = (Qh_p + (1 - c0)) >> 1
b_p = c0 ^ (Qh_p & 1)
pp2 = ((b_p == 0) & (Lpp < 64) & (rh_p >= 64)).astype(np.int64)
pn2 = ((b_p == 1) & (Lpp >= 64) & (rh_p < 64)).astype(np.int64)
print(f"  WITHOUT EVEN SUBTRACTING Q_sq_p (DIRECTLY ON Tp!!): errors = {int((ch != (ch_p + pp2 - pn2)).sum())} (diff_raw=[{(ch-ch_p).min()},{(ch-ch_p).max()}])")
