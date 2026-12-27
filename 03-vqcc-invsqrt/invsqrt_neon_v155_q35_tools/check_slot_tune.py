#!/usr/bin/env python3
"""Check hn_exact + off on F1=4 r56 AND check m=6 delta/d DIV1 exact 3.13M LP (33r and 32r)!"""
import json
import math
import os
import sys
import time
from pathlib import Path
import numpy as np

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"

WORK = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_v155_q35_tools")
SRC = WORK / "v155_src/srcM"
TOOLS = WORK / "v155_src/tools"
if len(sys.argv) < 2:
    sys.argv.append(str(SRC))
sys.path.insert(0, str(SRC))
sys.path.append(str(TOOLS))

import invsqrt_fc_g8 as F8
import invsqrt_fc_gen as G
import r37_inv_40_model as RM
import r54_inv_tail_dc as DC
from inv_i39_chicheck import chi

z_h = np.load(WORK / "htab_cfgM_exact.npz")
hn_exact = z_h["h"].astype(np.int64)
Tt = z_h["T"].astype(np.int64)
yt = (Tt.astype(np.float64) + 0.5) * 512.0
h_ideal = np.round(RM.f_ideal(yt) - yt).astype(np.int64)

x = np.arange(1, 3133452 + 1, dtype=np.int64)
n, k, Q, d, delta = F8.ref_chain(x, 7)
tgt, tol = G.target_tol(x)

def rot_eq(mg, nrot=33):
    if mg is None or mg <= 0:
        return None
    eps = math.pi * mg / 2.0 ** 64 / nrot
    return nrot * (0.56 * math.log2(1.0 / eps) + 5.3) / 4.0

def lp_eval(Y, k, N=26, drop_lsb=False):
    if Y.min() < (1 << 26) or Y.max() >= (1 << 27):
        return -1e30, False, None
    fire, ang, fixed = DC.ring_fast(Y, k, N)
    if drop_lsb:
        # Drop 2^-36 rotation (slot 0 in N=26 ring -> p=0)
        fire = fire[1:]
        ang = ang[1:]
    tot = fixed.copy()
    for a_, f_ in zip(ang, fire):
        tot += np.where(f_ == 1, np.uint64(a_), np.uint64(0))
    err = (tot - tgt).view(np.int64).astype(np.float64)
    mg, conv, bnd, _ = DC.lp_dv(err, tol, fire, rounds=80)
    return mg, conv, rot_eq(mg, fire.shape[0])

# Part A: F1=4 r56 with hn_exact + off and h_ideal + off
s1 = [0, 0, 0, 0, 1, 2, 4, 5]
s2 = [0, 0, 0, 0, 1, 3, 4, 5]
_, q1, _ = DC.div_trace(delta << 4, d, 9, s1)
_, P, _ = DC.div_trace(q1, d, 9, s2)
y = -((P + 1) >> 1)
T = y >> 8
Tf_in = np.where(T < 0, ~T, T) & 1023
z = (Tf_in >> 6) & 15
seen = np.zeros(2048, dtype=bool)
seen[T + 1024] = True
diff = (hn_exact - h_ideal)[seen]
print(f"F1=4 r56 seen T={seen.sum()}/2048; (hn_exact - h_ideal) on seen: min={diff.min()} max={diff.max()} mean={diff.mean():.2f}", flush=True)

for hname, base_h in [("hn_exact", hn_exact), ("h_ideal", h_ideal)]:
    for off in (-2, -1, 0, 1):
        htab = base_h + off
        for par in (0, 1):
            t_bit = (T & 1) ^ par
            hnv = htab[T + 1024]
            huse = hnv + ((hnv ^ t_bit) & 1)
            U = 2 * y + huse
            Ls = ((2 * y) & 511) + huse
            C = Ls >> 9
            Lpp = Ls & 511
            ch = chi(z, (Lpp >> 7) & 1, (Lpp >> 8) & 1, C & 1)
            chi_bad = int((ch != (C >> 1)).sum())
            c0_bad = int(((C & 1) != (((U >> 9) & 1) ^ (U & 1) ^ par)).sum())
            if chi_bad == 0 and c0_bad == 0:
                Y = DC.main_trace(U, d)[0]
                mg, conv, req = lp_eval(Y, k, 26)
                req_s = f"{req:.2f}" if req else "FAIL"
                if mg > -3e7:
                    print(f"  {hname:8s} off={off:+d} par={par} up(+b): mg={mg:11.0f} rot_eq={req_s}", flush=True)

# Part B: Check F1=4 with slightly tighter sw + cubtab correction (table of (Tf>>1)&127 + s*dc[Tf>>4])!
# How well can dw[(Tf>>1)&127] + (1-2s)*dc[Tf>>4] approximate (h_ideal - hn_exact)?
err_h = h_ideal - hn_exact
Tf_t = np.where(Tt < 0, ~Tt, Tt) & 1023
s_t = (Tt < 0).astype(np.int64)
# Fit dw[0..127] (by (Tf>>1)&127) and dc[0..63] (by Tf>>4, signed by 1-2s) on seen T!
dw = np.zeros(128, dtype=np.float64)
dc = np.zeros(64, dtype=np.float64)
b_w = (Tf_t >> 1) & 127
b_c = Tf_t >> 4
sgn_t = np.where(s_t == 1, -1.0, 1.0)
for _ in range(15):
    res = err_h - dw[b_w] - sgn_t * dc[b_c]
    for j in range(128):
        m = seen & (b_w == j)
        if m.any():
            dw[j] += res[m].mean()
    res = err_h - dw[b_w] - sgn_t * dc[b_c]
    for j in range(64):
        m = seen & (b_c == j)
        if m.any():
            dc[j] += (res[m] * sgn_t[m]).mean()
dw_i = np.round(dw).astype(np.int64)
dc_i = np.round(dc).astype(np.int64)
h_fit = hn_exact + dw_i[b_w] + np.where(s_t == 1, -1, 1) * dc_i[b_c]
rem_e = (h_fit - h_ideal)[seen]
print(f"F1=4 fitted (dw_128 + sgn*dc_64): residual min={rem_e.min()} max={rem_e.max()} rms={np.sqrt((rem_e**2).mean()):.2f}", flush=True)
for par in (0, 1):
    t_bit = (T & 1) ^ par
    hnv = h_fit[T + 1024]
    huse = hnv + ((hnv ^ t_bit) & 1)
    U = 2 * y + huse
    Ls = ((2 * y) & 511) + huse
    C = Ls >> 9
    Lpp = Ls & 511
    ch = chi(z, (Lpp >> 7) & 1, (Lpp >> 8) & 1, C & 1)
    chi_bad = int((ch != (C >> 1)).sum())
    c0_bad = int(((C & 1) != (((U >> 9) & 1) ^ (U & 1) ^ par)).sum())
    Y = DC.main_trace(U, d)[0]
    mg, conv, req = lp_eval(Y, k, 26)
    req_s = f"{req:.2f}" if req else "FAIL"
    print(f"  h_fit par={par} up(+b): chi={chi_bad} c0={c0_bad} mg={mg:11.0f} rot_eq={req_s}", flush=True)

# Part C: Check if F1=4 + parking F[3] on U[0] (for k>=8, 63 inputs!) passes LP AND is injective!
print("\n=== TEST F[3] FOLD ON U[0] (63 inputs k>=8!) ===", flush=True)
t_bit = (T & 1) ^ 1
hnv = h_fit[T + 1024]
huse = hnv + ((hnv ^ t_bit) & 1)
U_base = 2 * y + huse
f3 = (k >= 8).astype(np.int64)
U_park = U_base ^ f3
Y_park = DC.main_trace(U_park, d)[0]
mg_p, conv_p, req_p = lp_eval(Y_park, k, 26)
print(f"F1=4 h_fit + F[3] parked on U[0]: mg={mg_p:.0f} conv={conv_p} rot_eq={req_p}", flush=True)
# Check injectivity of (v, f0, f1, f2, Y_park, rest) for recovering f3!
Y_p, Rs_p, sg_p, fin_p = DC.main_trace(U_park, d)
R1 = Rs_p[1]
Mw = R1 >> 8
A = 1 + ((d >> 7) & 1)
L = (Mw >> 1) & 3
res = np.where(R1 < 0, L + A, L - A)
r0 = (res & 1).astype(np.int64)
r1 = (Mw & 1).astype(np.int64)
v_bits = (d >> 1) & 127
f012 = k & 7
# Pack (f012, v_bits, Y_p>>1, r0, r1) into int64 (3 + 7 + 26 + 2 = 38 bits!)
state_code = (f012 << 35) | (v_bits << 28) | ((Y_p >> 1) << 2) | (r0 << 1) | r1
# Check if any f3=1 input collides with ANY f3=0 input!
s1_set = set(state_code[f3 == 1].tolist())
coll = np.isin(state_code[f3 == 0], list(s1_set)).sum()
print(f"F[3] recoverability from (f0..f2, v, word, r0, r1): collisions = {coll} (out of 63 k>=8 inputs)", flush=True)

# ALSO check if coding k>=7 as 111 and parking [k>=8] on U[0] (just 63 inputs inside 255 k>=7 inputs!) works!
f012_sat = np.minimum(k, 7)
state_sat = (f012_sat << 35) | (v_bits << 28) | ((Y_park >> 1) << 2) | (r0 << 1) | r1
s_k7 = state_sat[k == 7]
s_k8 = state_sat[k == 8]
s_k9 = state_sat[k == 9]
s_k10 = state_sat[k == 10]
print(f"k>=7 saturated (only 255 inputs!): distinct states: k7={len(set(s_k7))} k8={len(set(s_k8))} k9={len(set(s_k9))} k10={len(set(s_k10))}", flush=True)
print(f"  overlaps: k7&k8={len(set(s_k7)&set(s_k8))} k8&k9={len(set(s_k8)&set(s_k9))} k9&k10={len(set(s_k9)&set(s_k10))} k7&k9={len(set(s_k7)&set(s_k9))}", flush=True)
