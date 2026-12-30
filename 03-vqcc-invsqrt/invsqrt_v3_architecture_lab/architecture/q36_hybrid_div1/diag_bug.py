# SPDX-License-Identifier: Apache-2.0
import os, sys
for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import screen_phase1_3m as S

xs = np.array([14, 18, 56, 1237, 24690, 18786, 4108, 17275, 5771], dtype=np.int64)
k, n, q, dr = S.M.norm_root(xs)
s_sk, _ = S.M.div1(q, dr)
D_sk = S.M.div2_dividend(s_sk, np.zeros_like(k))

s4, D4, _ = S.div1_hyb_exact_hw(q, dr, K=4, F1=5, frac_mode="exact", cut_mode="1ms")
s4s, D4s, _ = S.div1_hyb_exact_hw(q, dr, K=4, F1=5, frac_mode="exact", cut_mode="s")
s6, D6, _ = S.div1_hyb_exact_hw(q, dr, K=6, F1=5, frac_mode="exact", cut_mode="s")

for i, xi in enumerate(xs):
    c_true = np.sqrt(float(n[i]))
    t_true = c_true - (8 * q[i] + 4)
    # Wait: what is D_true in units of D?
    # D = (1-s1)*2^17 + sum_{j=2..18} s_j * 2^(18-j), wrapped to 18b!
    # Since t = sum_{j=1..18} (1 - 2*s_j) * 2^(2-j):
    # t = (1-2s1)*2 + sum_{j=2..18} (1-2s_j)*2^(2-j) = 4 - 2^-16 - 2*(s1*2 + sum_{j=2..18} s_j*2^(2-j))
    # Multiply by 2^15: D = -t * 2^15 (up to -0.5)!
    D_true = -t_true * (1 << 15)
    print(f"x={xi:6d} q={q[i]} | D_true={D_true:+10.2f} | D_sk={D_sk[i]:+7d} (err={D_sk[i]-D_true:+6.2f}) | "
          f"D4_1ms={D4[i]:+7d} (err={D4[i]-D_true:+6.2f}) | D4_s={D4s[i]:+7d} (err={D4s[i]-D_true:+6.2f}) | D6={D6[i]:+7d} (err={D6[i]-D_true:+6.2f})")

# Trace row-by-row for x = 18 (index 1) between imodel.div1 and div1_hyb(K=4)!
print("\nRow-by-row trace for x = 18 (q=135, dr=-2640):")
i = 1
qi1 = q[i:i+1]; dr1 = dr[i:i+1]
# Manual trace of imodel.div1 vs div1_hyb(K=4)!
U_sk = dr1 << 5; sA = {1: (U_sk < 0).astype(int)}; bA = {}
U_h  = dr1 << 5; sB = {1: (U_h < 0).astype(int)};  bB = {}
low = {1: 2, 2: 0, 3: 1, 4: 0, 5: -2, 6: -3}
for j in range(1, 18):
    bA[j] = 1 - sA[j]
    p = low.get(j, -5)
    def digA(pos):
        if pos == 13 - j: return 1
        ii = pos - 6 + j
        if 0 <= ii <= 6: return (int(qi1[0]) >> ii) & 1
        ii = 6 - j - pos
        if 1 <= ii <= j: return int(bA[ii][0])
        return 0
    TA = sum(digA(pos) << (pos + 5) for pos in range(p, 14 - j))
    if j <= 2: TA += (1 + 2*int(sA[j][0])) << (2*(2-j) + 5); cinA = 0
    elif j <= 5: cinA = digA(p - 1)
    elif j == 6: cinA = int(sA[6][0])
    elif j <= 15: cinA = digA(-7) if int(sA[j][0]) == int(sA[6][0]) else digA(-6)
    else: cinA = digA(-6)
    extA = ((1 ^ int(sA[4][0]) ^ int(sA[3][0])) << 4) + 8 if j==5 else ((1 ^ int(sA[5][0]) ^ int(sA[4][0])) << 2 if j==6 else (((int(sA[6][0])^int(sA[4][0]))<<1)+(int(sA[6][0])^int(sA[5][0])) if j==7 else 0))
    U_sk = S.M._wrap(U_sk + extA - (1 - 2*sA[j])*(TA + (cinA << (p + 5))), 15 - j + 5)
    sA[j+1] = (U_sk < 0).astype(int)

    if j <= 4:
        bB[j] = 1 - sB[j]
        U_h = U_sk.copy()
        sB[j+1] = sA[j+1].copy()
        if j == 4:
            U_h = U_h + ((1 ^ sB[4] ^ sB[3]) << 4) + 14
            D_int = (int(qi1[0]) << 5) | 1
            for ii in range(1, 5): D_int |= int(bB[ii][0]) << (5 - ii)
            print(f"  After j=4: U_h={int(U_h[0])}, D_int={D_int} (2*c4={D_int/2})")
    else:
        t = 5 - 4 - j
        if t >= -5: TB = D_int << (t + 5); cinB = 0
        elif t == -6: TB = D_int >> 1; cinB = 1 - int(sB[j][0])
        else: sh = -5 - t; TB = D_int >> sh; cinB = (D_int >> (sh - 1)) & 1
        U_h = S.M._wrap(U_h - (1 - 2*sB[j])*(TB + cinB), 15 - j + 5)
        sB[j+1] = (U_h < 0).astype(int)
    if j >= 4:
        print(f"  j={j:2d}: sA={int(sA[j][0])} sB={int(sB[j][0])} | TA={TA if j>4 else 0:6d} cinA={cinA if j>4 else 0} | TB={TB if j>4 else 0:6d} cinB={cinB if j>4 else 0} | U_sk={int(U_sk[0]):+7d} U_h={int(U_h[0]):+7d} | diff={int(U_h[0]-U_sk[0]):+5d}")
