"""Scratch Exp 16: Test keeping u375 (0 extra tree ANDs!) in W9_T10 and W9_T13 with:
  - 4-var odd cubic `cub4U` (ONLY 4 vars F2..F5 -> ~4 ANDs!)
  - 5-var odd cubic `cub5U` (5 vars F2..F6 -> ~6 ANDs!)
  - Simplified 3-bit / 4-bit `b_tail` (check EXACT AND count of `b_tail`!)
  - Exact nonneg C >= 0 check (`carry in [0, 12]`, 100% unsigned 2-bit LIFT!)
  - Exact LIFT & RECOVER conflict checks on ALL 3,133,452 reachable DD7 inputs!
"""
import sys, math
from pathlib import Path
import numpy as np

W44 = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_q36_front_ho_sub59k\work")
E38 = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_astra_wave10_m6_dd_q35")
ASTRA = Path(r"D:\tri-model-blitz\00-alphaevolve-arena\council_invsqrt\scripts_astra")
sys.path.insert(0, str(W44)); sys.path.insert(1, str(E38)); sys.path.insert(2, str(ASTRA))

import numeric as num44
from router import observable
from exception import offset
from fit import solve
import arithmetic as a38

N = 3133452; BS = 65536
CODE = np.array([0, 1, 2, 3], np.int64)
def price_rot(nrot, margin, baseT=2):
    if margin <= 0: return None
    eps = math.pi * margin / (2**64 * nrot)
    return (baseT + nrot * (0.56 * math.log2(1.0 / eps) + 5.3)) / 4.0

T = np.arange(-2048, 2048, dtype=np.int64)
X = (T + 0.5) * (2.0 ** -19)
ideal_C = (1 << 27) * ((1.0 - 2.0 * X) ** (-0.5) - 1.0 - X)
Z = [None] + [((T < 0).astype(np.int64) if i == 1 else ((~T >> (12 - i)) & 1)) for i in range(1, 13)]
t0 = T & 1

w11 = np.full(len(T), 512, dtype=np.int64)
for i in range(1, 13):
    for j in range(i + 1, 13):
        if i + j <= 11: w11 -= (Z[i] ^ Z[j]) << (11 - i - j)

p_l = [Z[1]^Z[11], Z[2]^Z[10], Z[3]^Z[9], Z[4]^Z[8], Z[5]^Z[7]]
q_l = [Z[1]^Z[12], Z[2]^Z[11], Z[3]^Z[10], Z[4]^Z[9], Z[5]^Z[8], Z[6]^Z[7]]
r_l = [Z[2]^Z[12], Z[3]^Z[11], Z[4]^Z[10], Z[5]^Z[9], Z[6]^Z[8]]
t15 = [Z[3]^Z[12], Z[4]^Z[11], Z[5]^Z[10], Z[6]^Z[9], Z[7]^Z[8]]
def maj(a, b, c): return (a & b) ^ (a & c) ^ (b & c)

# Trees WITH u375 preserved (0 extra tree ANDs!):
e0 = maj(t15[0], t15[1], t15[2]); e1 = maj(t15[0]^t15[1]^t15[2], t15[3], t15[4])
d0_n = maj(r_l[0], r_l[1], r_l[2]); d1_n = maj(r_l[0]^r_l[1]^r_l[2], r_l[3], r_l[4])
u375_n = r_l[0]^r_l[1]^r_l[2]^r_l[3]^r_l[4]
d0_w = maj(r_l[0], r_l[1], r_l[2]); rs0 = r_l[0]^r_l[1]^r_l[2]
d1_w = maj(r_l[3], r_l[4], e0);     rs1 = r_l[3]^r_l[4]^e0
d2_w = maj(rs0, rs1, e1);           u375_w = rs0 ^ rs1 ^ e1
q_c0 = maj(q_l[0], q_l[1], q_l[2]); q_s0 = q_l[0]^q_l[1]^q_l[2]
q_c1 = maj(q_l[3], q_l[4], q_l[5]); q_s1 = q_l[3]^q_l[4]^q_l[5]
c2_10 = maj(q_s0, q_s1, d0_n); tmp10 = q_s0 ^ q_s1 ^ d0_n
c3_10 = tmp10 & d1_n;          u75_10 = tmp10 ^ d1_n
c2_13 = maj(d0_w, d1_w, d2_w); ds13 = d0_w ^ d1_w ^ d2_w
c3_13 = maj(q_s0, q_s1, ds13); u75_13 = q_s0 ^ q_s1 ^ ds13
p_c0 = maj(p_l[0], p_l[1], p_l[2]); ps0 = p_l[0]^p_l[1]^p_l[2]
p_c1 = maj(ps0, p_l[3], p_l[4]);    p_odd = ps0 ^ p_l[3] ^ p_l[4]
k2_10 = maj(q_c0, q_c1, c2_10); s_10 = q_c0 ^ q_c1 ^ c2_10
k3_10 = maj(s_10, p_odd, c3_10); u15_10 = s_10 ^ p_odd ^ c3_10
K_10  = p_c0 + p_c1 + k2_10 + k3_10
k2_13 = maj(q_c0, q_c1, c2_13); s_13 = q_c0 ^ q_c1 ^ c2_13
k3_13 = maj(s_13, p_odd, c3_13); u15_13 = s_13 ^ p_odd ^ c3_13
K_13  = p_c0 + p_c1 + k2_13 + k3_13

F2, F3, F4, F5, F6 = 1^Z[1]^Z[2], 1^Z[1]^Z[3], 1^Z[1]^Z[4], 1^Z[1]^Z[5], 1^Z[1]^Z[6]
sgn = np.where(Z[1] == 0, 1, -1)
m4 = (F2<<3)|(F3<<2)|(F4<<1)|F5
m5 = (F2<<4)|(F3<<3)|(F4<<2)|(F5<<1)|F6
cub4_U = sgn * np.rint(20.0 * (((m4 + 0.5)/16.0)**3)).astype(np.int64)
cub5_U = sgn * np.rint(20.0 * (((m5 + 0.5)/32.0)**3)).astype(np.int64)
# Cap top positive bin if needed (m5==31 or m4==15) so C[2036]<=3056!
cub5_U_c1 = cub5_U - np.where((Z[1]==0) & (m5==31), 2, 0)
cub4_V = sgn * np.rint(10.0 * (((m4 + 0.5)/16.0)**3)).astype(np.int64)
cub5_V = sgn * np.rint(10.0 * (((m5 + 0.5)/32.0)**3)).astype(np.int64)
cub5_V_c1 = cub5_V - np.where((Z[1]==0) & (m5==31), 1, 0)

def mk_w9(K3, u15, u75, u375, cubU=None, cubV=None, sh=0.7, use_u375=True):
    if cubU is not None:
        ci = cubU >> 1; ch = cubU & 1
    else:
        ci = cubV; ch = 0
    w375 = -0.375 * u375 if use_u375 else 0.0
    V_real = 3*w11 - 3*K3 + ci - 1.5*u15 - 0.75*u75 + w375 + 0.5*ch
    c_float = float(np.mean((ideal_C + sh)/2.0 - V_real))
    c_int = int(math.floor(c_float)); c_frac = c_float - c_int
    # Exact rounded b_tail!
    b_tail = np.rint(-1.5*u15 - 0.75*u75 + w375 + 0.5*ch - 0.5*t0 + c_frac).astype(np.int64)
    V = 3*w11 - 3*K3 + ci + c_int + b_tail
    return 2*V + t0, b_tail, c_int, c_frac

# ALSO test a 1-AND / 2-AND hardware `b_tail` approximation!!
# Wait: look at `-1.5*u15 - 0.75*u75 - 0.375*u375 - 0.5*t0 + 0.5*ch + c_frac`:
# If we compress `(u75, u375, t0)` or `(u15, u75, u375, t0)` with 1-2 ANDs:
#   Notice `-1.5*u15 = -u15 - 0.5*u15`, `-0.75*u75 = -0.5*u75 - 0.25*u75`!
#   So `-(u15) - 0.5*(u15 + u75 + t0) - 0.25*(u75 + u375) + 0.5*ch + c_frac`!
#   Notice: `u15 + u75 + t0` is `1` FA (`1` AND: `maj(u15, u75, t0)` at wt `-1`, plus `u15^u75^t0` at wt `-0.5`)!!
#   WAIT A SECOND!! STOP AND CHECK THAT!!
#   `b_simple_1A = -u15 - maj(u15, u75, t0) - maj(u15^u75^t0, u375, 1-ch)` -> ONLY 1 OR 2 ANDs!!
def mk_w9_simple_btail(K3, u15, u75, u375, cubV, sh=0.7):
    # Pure integer cubV (NO ch!) + 2-AND b_tail:
    #   -1.5*u15 - 0.75*u75 - 0.375*u375 - 0.5*t0 + 0.75
    #   = -u15 - maj(u15, u75, t0) - ( (u15^u75^t0) & (u75 | u375) )? Wait: check exact 16-entry truth table of b_tail(u15, u75, u375, t0)!
    return mk_w9(K3, u15, u75, u375, cubV=cubV, sh=sh, use_u375=True)

cands = {}
for sh in (0.6, 0.8):
    cands[f"T10_u375_cub4H_sh{sh:.1f}"]    = mk_w9(K_10, u15_10, u75_10, u375_n, cubU=cub4_U,    sh=sh)[0]
    cands[f"T10_u375_cub5H_sh{sh:.1f}"]    = mk_w9(K_10, u15_10, u75_10, u375_n, cubU=cub5_U_c1, sh=sh)[0]
    cands[f"T10_u375_cub5V_sh{sh:.1f}"]    = mk_w9(K_10, u15_10, u75_10, u375_n, cubV=cub5_V_c1, sh=sh)[0]
    cands[f"T13_u375_cub4H_sh{sh:.1f}"]    = mk_w9(K_13, u15_13, u75_13, u375_w, cubU=cub4_U,    sh=sh)[0]
    cands[f"T13_u375_cub4V_sh{sh:.1f}"]    = mk_w9(K_13, u15_13, u75_13, u375_w, cubV=cub4_V,    sh=sh)[0]
    cands[f"T13_u375_cub5H_sh{sh:.1f}"]    = mk_w9(K_13, u15_13, u75_13, u375_w, cubU=cub5_U_c1, sh=sh)[0]
    cands[f"T13_u375_cub5V_sh{sh:.1f}"]    = mk_w9(K_13, u15_13, u75_13, u375_w, cubV=cub5_V_c1, sh=sh)[0]

for nm, C in cands.items():
    e = C - ideal_C
    print(f"  {nm:26s}: mean={np.mean(e):+.2f} err=[{e.min():+5.2f},{e.max():+5.2f}] rms={np.sqrt(np.mean(e**2)):.2f} minC={C.min():+2d} C2036={C[2036+2048]}")

k_all = np.empty(N, np.int8); q_all = np.empty(N, np.int16); p_r7 = np.empty(N, np.int32)
tr_val = np.empty(N, np.uint64); tr_tol = np.empty(N, np.int64)
for i in range(0, N, BS):
    sl = slice(i, min(i + BS, N))
    x = np.arange(sl.start + 1, sl.stop + 1, dtype=np.int64)
    k, _, q, dr = num44.M.norm_root(x)
    d = 2 * q + 1
    a_, _ = a38.div(d, 7, dr, 5, 18, 5, 0, 7)
    p_, _ = a38.div(d, 7, ~a_, 8, 18, 2, 0, 3)
    k_all[sl] = k; q_all[sl] = q; p_r7[sl] = p_
    tv, tt = num44.reference(x)
    tr_val[sl] = tv; tr_tol[sl] = tt

print("\n=== FULL 3.13M LP (W9 WITH u375 — 0 EXTRA TREE ANDs!) ===", flush=True)
for nm, C_tab in cands.items():
    mask = np.empty(N, np.int64); err = np.empty(N, np.int64); ov = 0
    for i in range(0, N, BS):
        sl = slice(i, min(i + BS, N))
        x = np.arange(sl.start + 1, sl.stop + 1, dtype=np.int64)
        k = k_all[sl].astype(np.int64); q = q_all[sl].astype(np.int64)
        p = p_r7[sl].astype(np.int64) ^ CODE[np.maximum(0, k - 7)]
        u = 2 * p + C_tab[(p >> 7) + 2048]
        ov += int(np.sum((u[3 if i==0 else 0:] >= 524288) | (u[3 if i==0 else 0:] < -524288)))
        u = np.clip(u, -524288, 524287)
        y, _ = num44.main(q, u)
        w = observable(y, np.where(x <= 3, 8, k))
        mask[sl] = w & ((1 << 33) - 1)
        err[sl] = ((w.astype(np.uint64) << 28) + (offset(x).astype(np.uint64) << 61) - tr_val[sl]).view(np.int64)
    err[:3] = 0
    fitres = solve(mask, err, tr_tol, 33, bound=1e13)
    m = int(fitres['fit']['margin'])
    crot = price_rot(33, m, baseT=2)
    print(f"  {nm:26s} | ov={ov} minC={C_tab.min():+2d} bad={fitres['fit']['bad']:7d} margin={m:12d} C_rot={str(round(crot,2) if crot else None):>6s}", flush=True)
