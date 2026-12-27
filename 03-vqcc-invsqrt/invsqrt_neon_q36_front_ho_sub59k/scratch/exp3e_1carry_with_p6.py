"""Scratch Exp 3e: Test 1-carry LIFT with P[6] / U[7] (AND compare 1-carry vs 2-carry LIFT on DD7 and CR7)!"""
import sys
from pathlib import Path
import numpy as np

W44 = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_q36_front_ho_sub59k\work")
sys.path.insert(0, str(W44))
from folded import correction as cr7_corr

def check_1carry_u7(name, C_tab):
    P_all = np.arange(-262144, 262144, dtype=np.int64)
    T_all = P_all >> 7
    U_all = 2 * P_all + C_tab[T_all + 2048]
    keep = (U_all >= -524288) & (U_all < 524288) & ((U_all ^ P_all) >= 0)
    P = P_all[keep]; T = T_all[keep]; U = U_all[keep]
    U_T = U >> 8
    carry = U_T - T
    c0 = carry & 1
    h = carry >> 1
    u7 = (U >> 7) & 1
    u6 = (U >> 6) & 1
    print(f"\n=== {name}: carry=[{carry.min()}, {carry.max()}], h=[{h.min()}, {h.max()}] ===")
    for nbits in (3, 4, 5):
        z_pre = (T ^ (T >> 15)) >> (11 - nbits)
        z_post = (U_T ^ (U_T >> 15)) >> (11 - nbits)
        for extra_name, ex in [("u7", u7), ("u7,u6", (u7 << 1) | u6)]:
            eb = 1 if extra_name == "u7" else 2
            k_pre = (z_pre << (eb + 1)) | (ex << 1) | c0
            k_post = (z_post << (eb + 1)) | (ex << 1) | c0
            c_pre = len(np.unique((k_pre << 4) | (h + 4))) - len(np.unique(k_pre))
            c_post = len(np.unique((k_post << 4) | (h + 4))) - len(np.unique(k_post))
            k_both = np.concatenate([k_pre, k_post]); h_both = np.concatenate([h, h])
            c_both = len(np.unique((k_both << 4) | (h_both + 4))) - len(np.unique(k_both))
            print(f"  top{nbits} + {extra_name:5s} + c0 ({nbits+eb+1} vars): pre_conf={c_pre:3d} post_conf={c_post:3d} JOINT_conf={c_both:3d}")

check_1carry_u7("CR7 (#44)", cr7_corr())

T = np.arange(-2048, 2048, dtype=np.int64)
X = (T + 0.5) * (2.0 ** -19)
ideal_C = (1 << 27) * ((1.0 - 2.0 * X) ** (-0.5) - 1.0 - X)
Z = [None] + [((T < 0).astype(np.int64) if i == 1 else ((~T >> (12 - i)) & 1)) for i in range(1, 13)]
w12 = np.full(len(T), 1024, dtype=np.int64)
for i in range(1, 13):
    for j in range(i + 1, 13):
        if i + j <= 12: w12 -= (Z[i] ^ Z[j]) << (12 - i - j)
u4 = sum((1 - 2 * Z[j]) * (2.0 ** (-8 - j)) for j in range(1, 5))
cub_C = np.rint((1 << 27) * (5.0 / 2.0) * (u4 ** 3)).astype(np.int64)
s13 = sum(Z[i] ^ Z[13 - i] for i in range(1, 7))
C_dd7 = 3 * w12 + cub_C - ((3 * s13 + 1) >> 1) - 5
C_dd7 = C_dd7 ^ ((C_dd7 ^ T) & 1)
check_1carry_u7("DD7 (3*w12 + tail)", C_dd7)
