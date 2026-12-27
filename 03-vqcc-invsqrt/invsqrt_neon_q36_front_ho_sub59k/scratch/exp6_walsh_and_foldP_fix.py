"""Scratch Exp 6:
  1. Diagnose EXACTLY why `fold = P` failed on x=4..63 for DD7, and test ALL 6 permutations of CODE[1..3]
     + bias in [-2..+2] + `fold = U` on x=4..63!
  2. Compute EXACT Walsh-Hadamard spectrum of (ideal_C - 3*w12) and (ideal_C - 6*w11) so we get
     exact signs & magnitudes of EVERY residual term (X^3, X^4, s13, s14, linear)!
  3. Run full 3.13M LP on the resulting ultra-accurate W9 NO-SLOT and W10 DD7 HO tables
     (with BOTH winning `fold=P` if found AND `fold=U`, AND both r1=0 and r1=7 and r1=6)!
"""
import sys, time, math
from pathlib import Path
from itertools import permutations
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

N = 3133452
BS = 65536

def price_rot(nrot, margin, baseT=2):
    if margin <= 0: return None
    eps = math.pi * margin / (2**64 * nrot)
    return (baseT + nrot * (0.56 * math.log2(1.0 / eps) + 5.3)) / 4.0

T = np.arange(-2048, 2048, dtype=np.int64)
X = (T + 0.5) * (2.0 ** -19)
ideal_C = (1 << 27) * ((1.0 - 2.0 * X) ** (-0.5) - 1.0 - X)
Z = [None] + [((T < 0).astype(np.int64) if i == 1 else ((~T >> (12 - i)) & 1)) for i in range(1, 13)]
# Signs s[i] = 1 - 2*Z[i] in {+1, -1} (wait: check X = sum s[i] * 2^{-8-i}!)
S = [None] + [1 - 2 * Z[i] for i in range(1, 13)]
X_check = sum(S[i] * (2.0 ** (-8 - i)) for i in range(1, 13))
assert np.allclose(X, X_check), f"X mismatch! max diff {np.max(np.abs(X - X_check))}"
print("VERIFIED: X == sum_{i=1}^{12} (1 - 2*Z[i]) * 2^{-8-i} EXACTLY!")

# 1. Compute EXACT Walsh spectrum of residual of 3*w12 and 6*w11!
w11 = np.full(len(T), 512, dtype=np.int64)
w12 = np.full(len(T), 1024, dtype=np.int64)
for i in range(1, 13):
    for j in range(i + 1, 13):
        if i + j <= 11: w11 -= (Z[i] ^ Z[j]) << (11 - i - j)
        if i + j <= 12: w12 -= (Z[i] ^ Z[j]) << (12 - i - j)

def fwht_basis(vec):
    """Walsh transform in the Z[1..12] basis (idx bit 11-k is Z[k+1]).
    Coefficient c_m = mean(vec * prod_{j in m} (1 - 2*Z[j]))."""
    # Map T -> z_idx in 0..4095
    z_idx = np.zeros(4096, dtype=np.int64)
    for k in range(1, 13):
        z_idx |= Z[k] << (12 - k)
    a = np.zeros(4096, dtype=np.float64)
    a[z_idx] = vec
    h = 1
    while h < 4096:
        for i in range(0, 4096, h * 2):
            u = a[i:i+h].copy()
            v = a[i+h:i+2*h]
            a[i:i+h] = u + v
            a[i+h:i+2*h] = u - v
        h *= 2
    return a / 4096.0

def mask_to_str(m):
    bits = [k for k in range(1, 13) if (m >> (12 - k)) & 1]
    return "S_" + "".join(str(b) if b < 10 else chr(ord('a')+b-10) for b in bits) if bits else "CONST"

print("\n=== TOP 25 WALSH TERMS OF (ideal_C - 3*w12) EXCLUDING Z[1..5]-ONLY SUBSETS ===")
w_res12 = fwht_basis(ideal_C - 3 * w12)
# Mask for Z[1..5] is top 5 bits: bits 11..7 -> 0b111110000000 = 0xF80
outside5 = [(abs(w_res12[m]), w_res12[m], m) for m in range(4096) if (m & 0x07F) != 0]
outside5.sort(reverse=True)
for _, val, m in outside5[:25]:
    bits = [k for k in range(1, 13) if (m >> (12 - k)) & 1]
    print(f"  {mask_to_str(m):10s} (bits={bits}): coeff={val:+8.4f}  (in Z-xor weight = {-2*val:+8.4f})")

print("\n=== TOP 25 WALSH TERMS OF (ideal_C - 6*w11) EXCLUDING Z[1..5]-ONLY SUBSETS ===")
w_res11 = fwht_basis(ideal_C - 6 * w11)
outside5_11 = [(abs(w_res11[m]), w_res11[m], m) for m in range(4096) if (m & 0x07F) != 0]
outside5_11.sort(reverse=True)
for _, val, m in outside5_11[:25]:
    bits = [k for k in range(1, 13) if (m >> (12 - k)) & 1]
    print(f"  {mask_to_str(m):10s} (bits={bits}): coeff={val:+8.4f}  (in V-units Z-xor weight = {-val:+8.4f})")

# 2. Diagnose `fold = P` on x = 4..63!
print("\n=== DIAGNOSE fold=P ON x=4..63 (DD7 r1=0 r2=3 vs #44 CR7!) ===")
b = [(T >> (11 - k)) & 1 for k in range(12)]
s_b = [1 - 2 * b[0]] + [2 * b[k] - 1 for k in range(1, 12)]
Q2 = np.zeros(len(T)); Q3 = np.zeros(len(T))
for i in range(12):
    for j in range(i + 1, min(11, 14 - i) + 1): Q2 += (s_b[i]*s_b[j])*(3.0*(2.0**(9-(i+j))))
for i in range(12):
    for j in range(i + 1, 12):
        for k in range(j + 1, min(11, 6 - i - j) + 1): Q3 += (s_b[i]*s_b[j]*s_b[k])*(15.0*(2.0**(0-(i+j+k))))
res = ideal_C - (Q2 + Q3); c0 = float(np.mean(res)); lin = np.full(len(T), c0)
for k in range(12): lin += (round(float(np.mean((res - c0) * s_b[k])) * 2.0) / 2.0) * s_b[k]
C_raw = np.rint(Q2 + Q3 + lin).astype(np.int64)
C_ref = ((C_raw - (T & 1) + 1) & ~1) + (T & 1)

x_s = np.arange(1, 256, dtype=np.int64)
k_s, _, q_s, dr_s = num44.M.norm_root(x_s)
d_s = 2 * q_s + 1
a_s, _ = a38.div(d_s, 7, dr_s, 5, 18, 5, 0, 0)
p_dd7, _ = a38.div(d_s, 7, ~a_s, 8, 18, 2, 0, 3)
tv_s, tt_s = num44.reference(x_s)

# Compare with #44's actual frontend on x=4..63!
k44, q44, p44 = num44.frontend(x_s)
from folded import correction as corr44
C44 = corr44()
CODE0 = np.array([0, 1, 3, 2], np.int64)
for label, pp, CC in [("CR7_#44", p44, C44), ("DD7_r0_r3", p_dd7, C_ref)]:
    cd = CODE0[np.maximum(0, k_s - 7)]
    p_fold = pp ^ cd
    u_fold = 2 * p_fold + CC[(p_fold >> 7) + 2048]
    y_fold, _ = num44.main(q_s, np.clip(u_fold, -524288, 524287))
    w_fold = observable(y_fold, np.where(x_s <= 3, 8, k_s))
    ee = ((w_fold.astype(np.uint64) << 28) + (offset(x_s).astype(np.uint64) << 61) - tv_s).view(np.int64)
    ratio = np.abs(ee[3:]) / tt_s[3:]
    worst = np.argsort(ratio)[-5:][::-1] + 3
    print(f"  {label:10s} fold=P (CODE=0,1,3,2): max|err|/tol={ratio.max():.4f} (worst x: {[(int(x_s[i]), int(k_s[i]), round(float(ee[i]/tt_s[i]), 3), int(pp[i]), int(p_fold[i]-pp[i])) for i in worst]})")

# Check ALL 6 CODE permutations (c7=0, c8,c9,c10 = perm of {1,2,3}) on DD7 fold=P!
print("\nTest all 6 CODE permutations on DD7 fold=P (x=4..63):")
for perm in permutations([1, 2, 3]):
    cd_arr = np.array([0, perm[0], perm[1], perm[2]], np.int64)
    cd = cd_arr[np.maximum(0, k_s - 7)]
    p_fold = p_dd7 ^ cd
    u_fold = 2 * p_fold + C_ref[(p_fold >> 7) + 2048]
    ov = int(np.sum((u_fold[3:] >= 524288) | (u_fold[3:] < -524288)))
    y_fold, _ = num44.main(q_s, np.clip(u_fold, -524288, 524287))
    w_fold = observable(y_fold, np.where(x_s <= 3, 8, k_s))
    ee = ((w_fold.astype(np.uint64) << 28) + (offset(x_s).astype(np.uint64) << 61) - tv_s).view(np.int64)
    ratio = np.abs(ee[3:]) / tt_s[3:]
    wi = 3 + int(np.argmax(ratio))
    print(f"  CODE=(0,{perm[0]},{perm[1]},{perm[2]}): ov={ov} max|err|/tol={ratio.max():.4f} at x={x_s[wi]} (k={k_s[wi]}, err/tol={ee[wi]/tt_s[wi]:+.3f}, dp={p_fold[wi]-p_dd7[wi]:+d})")

# ALSO check why `fold = P` failed with `CODE=(0,1,3,2)` in exp5 — WAIT A SECOND!!
# Look at `exp5` line 153:
#   `p = p ^ cd; u = 2*p + C_tab[(p>>7)+2048]`
#   WAIT: in `#44`, DOES `scale.py` DO `P ^ CODE` BEFORE `HO` AND WHAT ABOUT `y = observable(y, k)`?!
#   In `#44`, `k` IS `8` FOR `x = 1, 2, 3`, AND FOR `x = 4..15` (`k = 9`), WHAT DOES `scale.py` DO?!
#   CHECK `oracle.py` IN `#44`!!
import oracle as ora44
k_o, q_o, p_o, u_o, y_o, r_o = ora44.words(x_s, 'root')
print("\nCheck #44 oracle.words(x=4..15) vs raw frontend:")
for xi in (4, 5, 6, 7, 8, 9, 10, 11, 16, 17, 64):
    i = xi - 1
    print(f"  x={xi:2d}: k44={k44[i]} k_o={k_o[i]} p44={p44[i]:7d} p_o={p_o[i]:7d} diff={p_o[i]-p44[i]:+d} u_o={u_o[i]:7d}")
