# SPDX-License-Identifier: Apache-2.0
"""1. Print exact row-by-row Toffoli breakdown of council58/skip & div1_m7_opt (320.00 T) and div2_m7_opt (243.00 T).
2. Decompose exact 3.13M U-error (DIV1 alone vs DIV1+DIV2 vs DIV1+DIV2+FIVE) for K=4,5 at F1=5,6 and r=17,18!
3. Check whether a BETTER FIVE (exact h(P) with 0 error) unlocks K=4/5 F1=5 dm1!
"""
from __future__ import annotations

import os, sys
for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ARCH = HERE.parent
SKIP = ARCH / "council58" / "skip"
FM = ARCH / "q36_front_mid"
for _p in (HERE, FM, SKIP, SKIP / "vendor"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from core import Tape
from div1_m7_opt import div1_opt
from div2_m7_opt import div2_opt
from scale import saturate
import screen_phase1_3m as S

# 1. Exact row-by-row breakdown of div1_opt & div2_opt!
c = Tape(36)
c.rare = 35
c.reclaim([22, 23, 24, 25, 35])  # 27 live: delta(0..14), v(15..21), F(22..25), rare(35)
D = div1_opt(c, list(range(15)), list(range(15, 22)))
print("=== div1_m7_opt exact row-by-row breakdown ===")
tot_f, tot_r = 0.0, 0.0
for idx, r in enumerate(c.rows):
    st, tgt, src, cin, cf, cr, tf, tr = r
    tot_f += tf; tot_r += tr
    print(f"  row {idx+1:2d}: len(tgt)={len(tgt):2d} C_f={cf} C_r={cr} | fwd={tf:5.2f} + rev={tr:5.2f} = {tf+tr:6.2f} T")
sm = c.summary()
print(f"  Summary: {sm} (unlogged tail/bundle: fwd={sm[0][3]-tot_f:.2f}, rev={sm[0][4]-tot_r:.2f}, TOTAL={sm[0][3]+sm[0][4]:.2f} T)")

# 2. Exact 3.13M U-error decomposition: DIV1 alone vs DIV1+DIV2 vs DIV1+DIV2+FIVE!
x, kr, qi, dri, target, tol = S.load_domain_and_ref()
cx = np.array([0, 1, 2], dtype=np.int64)[np.maximum(0, kr - 7)]
h = S.correction()
n_in = (8 * qi + 4) ** 2 + dri
d_f = (2 * qi + 1).astype(np.float64)
U_ideal = (1 << 27) * (4.0 * d_f / np.sqrt(n_in.astype(np.float64)) - 1.0)
t_exact = np.sqrt(n_in.astype(np.float64)) - 4.0 * d_f
D18_ex = -t_exact * (1 << 15)
# Exact P_ideal from continuous D18_ex: P_ideal = D18_ex * (2^9 / d)
# Exact U_from_P(P): 2*P + 2^27 * (1/(1 - p/2^26) - 1 - p/2^26) where p = P*2^-26?
# Check exact relation: sqrt(n) = 4d + t = 4d * (1 + t/(4d)).
# 4d / sqrt(n) - 1 = 1/(1 + t/(4d)) - 1 = -t/(4d) + (t/(4d))^2 - (t/(4d))^3 + ...
# And P = D18 / d * 2^9 = (-t * 2^15) * 2^9 / d = -t * 2^24 / d = 2^26 * (-t / (4d))!
# So 2*P = 2^27 * (-t / (4d)), and EXACT h_true(P) = 2^27 * ( (2*P/2^27)^2 / (1 - 2*P/2^27) )!
def u_from_p_exact(P):
    p = P.astype(np.float64) / float(1 << 26)  # = -t/(4d)
    return (1 << 27) * (p / (1.0 - p))  # exact 2^27 * (1/(1-p) - 1)!

k7 = x >= 256

def eval_decomp(label, D, rows=17):
    if rows == 17:
        e_d1_u = (D[k7] - D18_ex[k7]) * (1024.0 / d_f[k7])  # exact U error from DIV1 alone!
        P_sk, _ = S.div2_hw(qi, D ^ cx, mode="skip")
    else:
        e_d1_u = (D[k7] * 0.5 - D18_ex[k7]) * (1024.0 / d_f[k7])
        # exact P from D19
        P_sk = np.rint(D.astype(np.float64) * 512.0 / d_f).astype(np.int64)
    U_ex_five = u_from_p_exact(P_sk)
    e_d12 = U_ex_five[k7] - U_ideal[k7]
    U_sk_five = 2 * P_sk + h[np.clip((P_sk >> 7) + 2048, 0, len(h) - 1)]
    e_d123 = U_sk_five[k7] - U_ideal[k7]
    print(
        f"  {label:24s} | D1_only=[{e_d1_u.min():+6.2f},{e_d1_u.max():+6.2f}] ({e_d1_u.max()-e_d1_u.min():5.2f}) | "
        f"D1+D2=[{e_d12.min():+6.2f},{e_d12.max():+6.2f}] ({e_d12.max()-e_d12.min():5.2f}) | "
        f"+skip5=[{e_d123.min():+6.2f},{e_d123.max():+6.2f}] ({e_d123.max()-e_d123.min():5.2f})",
        flush=True,
    )

print("\n=== Exact 3.13M U-Error Decomposition (k <= 7) ===")
s_sk, _ = S.M.div1(qi, dri)
D_sk = S.M.div2_dividend(s_sk, np.zeros_like(kr))
eval_decomp("BASELINE skip", D_sk, 17)

# Reuse helper inline for clean return
def get_D(K, F1, cm="1ms", rows=17, bu=0):
    U = dri.astype(np.int64) << F1
    s = {1: (U < 0).astype(np.int64)}
    b_acc = np.zeros_like(qi)
    low = {1: 2, 2: 0, 3: 1, 4: 0, 5: -2}
    for j in range(1, K + 1):
        bj = 1 - s[j]; b_acc = (b_acc << 1) | bj; Bfull = (qi << j) | b_acc
        lsb_pos = 6 - 2 * j; p = low[j]; sh = p - lsb_pos
        T = ((Bfull >> sh) << (p + F1)) if sh >= 0 else (Bfull << (lsb_pos + F1))
        if j <= 2: T = T + ((1 + 2 * s[j]) << (2 * (2 - j) + F1)); cin = 0
        else: cin = (Bfull >> (sh - 1)) & 1 if sh >= 1 else 0
        ext = (((1 ^ s[4] ^ s[3]) << (F1 - 1)) + (1 << (F1 - 2))) if j == 5 else 0
        U = S.M._wrap(U + ext - (1 - 2 * s[j]) * (T + (cin << (p + F1))), 15 - j + F1)
        s[j + 1] = (U < 0).astype(np.int64)
    if K == 4: U = U + ((1 ^ s[4] ^ s[3]) << (F1 - 1)) + (7 << (F1 - 4)) + bu
    elif K == 5: U = U + (((1 ^ s[5] ^ s[4]) << 2) + 3 if F1 == 5 else ((1 ^ s[5] ^ s[4]) << (F1 - 3)) + (7 << (F1 - 6))) + bu
    D_int = (qi << (K + 1)) | (b_acc << 1) | 1
    for j in range(K + 1, rows + 1):
        t = 5 - K - j
        if t >= -F1: T = D_int << (t + F1); cin = 0
        elif t == -F1 - 1: T = D_int >> 1; cin = (1 - s[j]) if cm == "1ms" else s[j]
        else: sh = (-F1) - t; T = D_int >> sh; cin = (D_int >> (sh - 1)) & 1
        U = S.M._wrap(U - (1 - 2 * s[j]) * (T + cin), 15 - j + F1)
        s[j + 1] = (U < 0).astype(np.int64)
    Db = rows + 1
    D = (1 - s[1]) << (Db - 1)
    for j in range(2, Db + 1): D = D + (s[j] << (Db - j))
    return S.M._wrap(D, Db)

eval_decomp("K=4 F1=5 dm1 1ms r17", get_D(4, 5, "1ms", 17), 17)
eval_decomp("K=5 F1=5 dm1 1ms r17", get_D(5, 5, "1ms", 17), 17)
eval_decomp("K=4 F1=5 dm1 1ms r18", get_D(4, 5, "1ms", 18), 18)
eval_decomp("K=5 F1=5 dm1 1ms r18", get_D(5, 5, "1ms", 18), 18)
eval_decomp("K=4 F1=6 dm1 1ms b-1 r17", get_D(4, 6, "1ms", 17, -1), 17)
eval_decomp("K=5 F1=6 dm1 1ms r17", get_D(5, 6, "1ms", 17), 17)
eval_decomp("K=4 F1=6 dm1 1ms b-1 r18", get_D(4, 6, "1ms", 18, -1), 18)
eval_decomp("K=5 F1=6 dm1 1ms r18", get_D(5, 6, "1ms", 18), 18)
