"""Scratch Exp 14: Fix the 2 typos from Exp 13 (u75->w8_u15/w6_u15 in W9, and exact 0.5*t0 rounding in W10)
and sweep EVERY zero-F6-LUT hardware-exact DD7 HO candidate on ALL 3,133,452 inputs!
Also checks:
  - T7  (s12 + s13 only: 7 tree ANDs!)
  - T10 (s12 + s13 + s14: 10 tree ANDs!)
  - T13 (s12 + s13 + s14 + s15: 13 tree ANDs!)
  - W10 s13+s14 (6 ANDs) & s13+s14+s15 (9 ANDs) with proper t0 rounding AND exact parity!
  - Exact 4-bit odd cubic `cub4` (with `4.375*X^4` folded into cub4 for FREE — 0 extra ANDs!) vs `cub3`!
  - Nonneg C >= 0 (`carry in [0, 12]`, 100% unsigned 2-bit LIFT!).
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
w12 = np.full(len(T), 1024, dtype=np.int64)
for i in range(1, 13):
    for j in range(i + 1, 13):
        if i + j <= 11: w11 -= (Z[i] ^ Z[j]) << (11 - i - j)
        if i + j <= 12: w12 -= (Z[i] ^ Z[j]) << (12 - i - j)

p_l = [Z[1]^Z[11], Z[2]^Z[10], Z[3]^Z[9], Z[4]^Z[8], Z[5]^Z[7]]
q_l = [Z[1]^Z[12], Z[2]^Z[11], Z[3]^Z[10], Z[4]^Z[9], Z[5]^Z[8], Z[6]^Z[7]]
r_l = [Z[2]^Z[12], Z[3]^Z[11], Z[4]^Z[10], Z[5]^Z[9], Z[6]^Z[8]]
t15 = [Z[3]^Z[12], Z[4]^Z[11], Z[5]^Z[10], Z[6]^Z[9], Z[7]^Z[8]]
def maj(a, b, c): return (a & b) ^ (a & c) ^ (b & c)

# Folded magnitude bits F2,F3,F4,F5 = 1 ^ Z[1] ^ Z[k]
F2, F3, F4, F5 = 1^Z[1]^Z[2], 1^Z[1]^Z[3], 1^Z[1]^Z[4], 1^Z[1]^Z[5]
m3 = (F2<<2)|(F3<<1)|F4
m4 = (F2<<3)|(F3<<2)|(F4<<1)|F5
sgn = np.where(Z[1] == 0, 1, -1)

# Exact odd cubic (in V and U units!) — ALSO test 4-bit odd cubic WITH quartic (0.55*u^4 in V, 1.1*u^4 in U)!
# Wait: quartic is EVEN (+1.1*u^4 on BOTH signs!), whereas cubic is ODD!
# Even simpler: check pure odd cubic (4 vars: F2..F5, negated by sgn!) AND 5-var (Z1,F2..F5)!
u3 = (m3 + 0.5) / 8.0
u4 = (m4 + 0.5) / 16.0
# Notice! At T=2036 (m4=15, Z[1]=0), 20*u^3 = 19.99, so capping m4==15 at 17 (or V=9->8) prevents U=524288 overflow!
cub3_V = sgn * np.rint(10.0 * (u3**3)).astype(np.int64)
cub4_V = sgn * np.rint(10.0 * (u4**3)).astype(np.int64)
# Half-integer odd cubic in V (`2*cub4_V` in U, so we keep the 0.5-V half-bit for FREE in `b_tail`!!):
cub4_U = sgn * np.rint(20.0 * (u4**3)).astype(np.int64)
cub3_U = sgn * np.rint(20.0 * (u3**3)).astype(np.int64)

# --- Exact 3:2 FA Compressor Trees (100% FIXED BIT WEIGHTS!) ---
# s15 (5 bits, wt -0.1875 in V / -0.375 in U):
e0 = maj(t15[0], t15[1], t15[2]); e1 = maj(t15[0]^t15[1]^t15[2], t15[3], t15[4])  # 2 ANDs
# s14 (5 bits, wt -0.375 in V / -0.75 in U):
d0_n = maj(r_l[0], r_l[1], r_l[2]); d1_n = maj(r_l[0]^r_l[1]^r_l[2], r_l[3], r_l[4])  # 2 ANDs (no s15)
u375_n = r_l[0]^r_l[1]^r_l[2]^r_l[3]^r_l[4]
d0_w = maj(r_l[0], r_l[1], r_l[2]); rs0 = r_l[0]^r_l[1]^r_l[2]
d1_w = maj(r_l[3], r_l[4], e0);     rs1 = r_l[3]^r_l[4]^e0
d2_w = maj(rs0, rs1, e1);           u375_w = rs0 ^ rs1 ^ e1                            # 3 ANDs (with s15)
# s13 (6 bits, wt -0.75 in V / -1.5 in U):
q_c0 = maj(q_l[0], q_l[1], q_l[2]); q_s0 = q_l[0]^q_l[1]^q_l[2]
q_c1 = maj(q_l[3], q_l[4], q_l[5]); q_s1 = q_l[3]^q_l[4]^q_l[5]                        # 2 ANDs
#   s13 ONLY (no s14): 1 AND -> 3 carries of wt -1.5 in V + 1 rem u75_7!
c2_7 = q_s0 & q_s1; u75_7 = q_s0 ^ q_s1
#   s13 + s14 (no s15): 2 ANDs -> 4 carries (q_c0,q_c1,c2_10,c3_10) + 1 rem u75_10!
c2_10 = maj(q_s0, q_s1, d0_n); tmp10 = q_s0 ^ q_s1 ^ d0_n
c3_10 = tmp10 & d1_n;          u75_10 = tmp10 ^ d1_n
#   s13 + s14 + s15: 2 ANDs -> 4 carries (q_c0,q_c1,c2_13,c3_13) + 1 rem u75_13!
c2_13 = maj(d0_w, d1_w, d2_w); ds13 = d0_w ^ d1_w ^ d2_w
c3_13 = maj(q_s0, q_s1, ds13); u75_13 = q_s0 ^ q_s1 ^ ds13

# s12 (5 bits, wt -1.5 in V):
p_c0 = maj(p_l[0], p_l[1], p_l[2]); ps0 = p_l[0]^p_l[1]^p_l[2]
p_c1 = maj(ps0, p_l[3], p_l[4]);    p_odd = ps0 ^ p_l[3] ^ p_l[4]                      # 2 ANDs

# Finish W9 trees (combine p_odd + s13 carries -> carries of wt -3 in V + u15 of wt -1.5 in V!):
#   T7  (s12 + s13 only): 2(s12) + 3(s13) + 2(merge 4 bits: p_odd,q_c0,q_c1,c2_7) = 7 ANDs!
k2_7 = maj(q_c0, q_c1, c2_7); s_7 = q_c0 ^ q_c1 ^ c2_7
k3_7 = s_7 & p_odd;           u15_7 = s_7 ^ p_odd
K_7  = p_c0 + p_c1 + k2_7 + k3_7
#   T10 (s12 + s13 + s14): 2 + 2 + 4 + 2 = 10 ANDs!
k2_10 = maj(q_c0, q_c1, c2_10); s_10 = q_c0 ^ q_c1 ^ c2_10
k3_10 = maj(s_10, p_odd, c3_10); u15_10 = s_10 ^ p_odd ^ c3_10
K_10  = p_c0 + p_c1 + k2_10 + k3_10
#   T13 (s12 + s13 + s14 + s15): 2 + 3 + 4 + 2 + 2 = 13 ANDs!
k2_13 = maj(q_c0, q_c1, c2_13); s_13 = q_c0 ^ q_c1 ^ c2_13
k3_13 = maj(s_13, p_odd, c3_13); u15_13 = s_13 ^ p_odd ^ c3_13
K_13  = p_c0 + p_c1 + k2_13 + k3_13

# Sanity check exact residuals BEFORE building tables!
for name, K3, u15, u75 in [
    ("T7 (s12+s13)",         K_7,  u15_7,  u75_7),
    ("T10 (s12+s13+s14)",    K_10, u15_10, u75_10),
    ("T13 (s12+s13+s14+s15)",K_13, u15_13, u75_13),
]:
    approx = 6*w11 - 6*K3 - 3*u15 - 1.5*u75 + cub4_U
    r = ideal_C - approx
    print(f"  CHECK {name:24s}: residual std={np.std(r):.3f} range=[{r.min():+5.2f},{r.max():+5.2f}]")

def make_w9_halfcub(K3, u15, u75, cubU, sh=0.8, cap_top=True, nonneg=False):
    """W9 (C = 2*V + t0) using cubU = 2*cub_V_int + cub_half (keeps 0.5-V bit in b_tail!)."""
    cub_use = cubU - np.where((Z[1]==0) & (m4==15), 2, 0) if cap_top else cubU.copy()
    cub_int = cub_use >> 1
    cub_half = cub_use & 1
    treal = -3*K3 - 1.5*u15 - 0.75*u75 + 0.5*cub_half
    c_float = float(np.mean((ideal_C + sh - 6*w11 - 2*cub_int - t0)/2.0 - treal))
    c_int = int(math.floor(c_float))
    c_frac = c_float - c_int
    b_tail = np.rint(-1.5*u15 - 0.75*u75 + 0.5*cub_half - 0.5*t0 + c_frac).astype(np.int64)
    V = 3*w11 - 3*K3 + cub_int + c_int + b_tail
    if nonneg:
        # Bump constant by +1 if min(C) < 0? Check!
        if (2*V + t0).min() < 0:
            V = V + 1
    return 2*V + t0

def make_w9_intcub(K3, u15, u75, cubV, sh=0.8, cap_top=True):
    """W9 (C = 2*V + t0) using integer cubV (only 3 bits in b_tail: u15, u75, t0!)."""
    cub_use = cubV - np.where((Z[1]==0) & (m4==15), 1, 0) if cap_top else cubV.copy()
    treal = -3*K3 - 1.5*u15 - 0.75*u75
    c_float = float(np.mean((ideal_C + sh - 6*w11 - 2*cub_use - t0)/2.0 - treal))
    c_int = int(math.floor(c_float))
    c_frac = c_float - c_int
    b_tail = np.rint(-1.5*u15 - 0.75*u75 - 0.5*t0 + c_frac).astype(np.int64)
    V = 3*w11 - 3*K3 + cub_use + c_int + b_tail
    return 2*V + t0

def make_w10_ex(K3, u15, u75, cubU, sh=0.8, cap_top=True):
    cub_use = cubU - np.where((Z[1]==0) & (m4==15), 2, 0) if cap_top else cubU.copy()
    base = 3*w12 - 3*K3 + cub_use
    c_float = float(np.mean(ideal_C + sh - base + 1.5*u15 + 0.75*u75))
    c_int = int(math.floor(c_float))
    c_frac = c_float - c_int
    rem = np.rint(-1.5*u15 - 0.75*u75 + c_frac).astype(np.int64)
    return base + c_int + rem

cands = {}
for sh in (0.6, 0.8, 1.0):
    cands[f"W9_T7_cub4H_sh{sh:.1f}  (7+4A)"]  = make_w9_halfcub(K_7,  u15_7,  u75_7,  cub4_U, sh)
    cands[f"W9_T10_cub4H_sh{sh:.1f} (10+4A)"] = make_w9_halfcub(K_10, u15_10, u75_10, cub4_U, sh)
    cands[f"W9_T10_cub4V_sh{sh:.1f} (10+3A)"] = make_w9_intcub (K_10, u15_10, u75_10, cub4_V, sh)
    cands[f"W9_T13_cub4H_sh{sh:.1f} (13+4A)"] = make_w9_halfcub(K_13, u15_13, u75_13, cub4_U, sh)
    cands[f"W9_T13_cub4V_sh{sh:.1f} (13+3A)"] = make_w9_intcub (K_13, u15_13, u75_13, cub4_V, sh)
    cands[f"W9_T13_cub3H_sh{sh:.1f} (13+2A)"] = make_w9_halfcub(K_13, u15_13, u75_13, cub3_U, sh)
    cands[f"W10_s1314_cub4_sh{sh:.1f}(6+4A)"] = make_w10_ex(q_c0+q_c1+c2_10+c3_10, u75_10, u375_n, cub4_U, sh)
    cands[f"W10_s1315_cub4_sh{sh:.1f}(9+4A)"] = make_w10_ex(q_c0+q_c1+c2_13+c3_13, u75_13, u375_w, cub4_U, sh)

print("\n=== FIXED W9 & W10 ACCURACY ===")
for nm, C in cands.items():
    e = C - ideal_C
    print(f"  {nm:34s}: err=[{e.min():+5.2f},{e.max():+5.2f}] rms={np.sqrt(np.mean(e**2)):.2f} minC={C.min():+2d} C2036={C[2036+2048]}")

k_all = np.empty(N, np.int8); q_all = np.empty(N, np.int16); p_r7 = np.empty(N, np.int32)
tr_val = np.empty(N, np.uint64); tr_tol = np.empty(N, np.int64)
for i in range(0, N, BS):
    sl = slice(i, min(i + BS, N))
    x = np.arange(sl.start + 1, sl.stop + 1, dtype=np.int64)
    k, _, q, dr = num44.M.norm_root(x)
    d = 2 * q + 1
    a, _ = a38.div(d, 7, dr, 5, 18, 5, 0, 7)
    p, _ = a38.div(d, 7, ~a, 8, 18, 2, 0, 3)
    k_all[sl] = k; q_all[sl] = q; p_r7[sl] = p
    tv, tt = num44.reference(x)
    tr_val[sl] = tv; tr_tol[sl] = tt

print("\n=== FULL 3.13M LP (DD7 r1=7, f2=2, r2=3, CODE=0123) ===", flush=True)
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
    print(f"  {nm:34s} | ov={ov} minC={C_tab.min():+2d} bad={fitres['fit']['bad']:7d} margin={m:12d} C_rot={str(round(crot,2) if crot else None):>6s}", flush=True)
