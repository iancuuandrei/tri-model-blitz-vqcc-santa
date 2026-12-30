# SPDX-License-Identifier: Apache-2.0
"""Self-contained 2-second check: why did m16 jump to -27.7B at x=14/2786?"""
import os, sys
for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ARCH = HERE.parent
SKIP = ARCH / "council58" / "skip"
Q36BE = ARCH / "q36_back_end"
for _p in (HERE, Q36BE, SKIP, SKIP / "vendor"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import screen_phase1_3m as S
import endpoint_opt

x, kr, qi, dri, target, tol = S.load_domain_and_ref()
cx = np.array([0, 1, 2], dtype=np.int64)[np.maximum(0, kr - 7)]
h = S.correction()


def div1_r17_local(Q, delta, K=5, F1=6, cm="s", bu=0):
    U = delta.astype(np.int64) << F1
    s = {1: (U < 0).astype(np.int64)}
    b_acc = np.zeros_like(Q)
    low = {1: 2, 2: 0, 3: 1, 4: 0, 5: -2}
    for j in range(1, K + 1):
        bj = 1 - s[j]; b_acc = (b_acc << 1) | bj; Bfull = (Q << j) | b_acc
        lsb_pos = 6 - 2 * j; p = low[j]; sh = p - lsb_pos
        T = ((Bfull >> sh) << (p + F1)) if sh >= 0 else (Bfull << (lsb_pos + F1))
        if j <= 2: T = T + ((1 + 2 * s[j]) << (2 * (2 - j) + F1)); cin = 0
        else: cin = (Bfull >> (sh - 1)) & 1 if sh >= 1 else 0
        ext = (((1 ^ s[4] ^ s[3]) << (F1 - 1)) + (1 << (F1 - 2))) if j == 5 else 0
        U = S.M._wrap(U + ext - (1 - 2 * s[j]) * (T + (cin << (p + F1))), 15 - j + F1)
        s[j + 1] = (U < 0).astype(np.int64)
    if K == 5:
        U = U + ((1 ^ s[5] ^ s[4]) << 3) + 7 + bu
    D_int = (Q << (K + 1)) | (b_acc << 1) | 1
    for j in range(K + 1, 18):
        t = 5 - K - j
        if t >= -F1: T = D_int << (t + F1); cin = 0
        elif t == -F1 - 1: T = D_int >> 1; cin = (1 - s[j]) if cm == "1ms" else s[j]
        else:
            sh = (-F1) - t; T = D_int >> sh; cin = (D_int >> (sh - 1)) & 1
        U = S.M._wrap(U - (1 - 2 * s[j]) * (T + cin), 15 - j + F1)
        s[j + 1] = (U < 0).astype(np.int64)
    D = (1 - s[1]) << 17
    for j in range(2, 19): D = D + (s[j] << (18 - j))
    return S.M._wrap(D, 18)


def div2_r17_local(Q, D_in, mu=18):
    V = D_in.astype(np.int64) << 1
    z = {1: (V < 0).astype(np.int64)}
    d = 2 * Q + 1
    for j in range(1, 19):
        t = 9 - j
        if j <= 9: p = t; cin = 0; ext = 0
        elif j == 10: p = 0; cin = z[10]; ext = 0
        elif j == 11: p = 0; cin = (d >> 1) & 1; ext = 0
        else:
            p = -1
            if j <= mu: cin = np.where(z[j] == 1, (d >> (j - 11)) & 1, (d >> (j - 12)) & 1)
            else: cin = (d >> (j - 11)) & 1
            ext = (z[11] ^ (Q & 1)) if j == 12 else 0
        T = (d >> (p - t)) << (p + 1)
        V = S.M._wrap(V + ext - (1 - 2 * z[j]) * (T + (cin << (p + 1))), (18 if j == 1 else 19 - j) + 1)
        z[j + 1] = (V < 0).astype(np.int64)
    P = -(z[1] << 18)
    for j in range(2, 20): P = P + ((1 - z[j]) << (19 - j))
    return P, V


for idx_x in (14, 2786, 3869, 432918):
    i = idx_x - 1
    q_i = qi[i:i+1]; dr_i = dri[i:i+1]; k_i = kr[i:i+1]; cx_i = cx[i:i+1]
    s_sk, _ = S.M.div1(q_i, dr_i)
    D_sk = S.M.div2_dividend(s_sk, k_i)
    z_sk, _ = S.M.div2(q_i, D_sk)
    P_sk = -(z_sk[1] << 18) + sum(((1 - z_sk[j]) << (19 - j)) for j in range(2, 20))
    U_sk = 2 * P_sk + h[(P_sk >> 7) + 2048]
    y_sk, _ = S.skip_main(q_i, U_sk & ~1)
    w_sk = endpoint_opt.observable(y_sk, k_i)
    D5 = div1_r17_local(q_i, dr_i, K=5, F1=6, cm="s", bu=0)
    for mu in (18, 17, 16):
        P5, V5 = div2_r17_local(q_i, D5 ^ cx_i, mu=mu)
        U5 = 2 * P5 + h[(P5 >> 7) + 2048]
        y5_0, _ = S.skip_main(q_i, U5 & ~1)
        y5_1, _ = S.skip_main(q_i, U5 | 1)
        w5_0 = endpoint_opt.observable(y5_0, k_i)
        w5_1 = endpoint_opt.observable(y5_1, k_i)
        print(f"x={idx_x:6d} k={k_i[0]} q={q_i[0]} mu={mu} | D={D_sk[0]}/{D5[0]} P={P_sk[0]}/{P5[0]} "
              f"U={U_sk[0]}/{U5[0]} | y_sk={y_sk[0]} y5=({y5_0[0]},{y5_1[0]}) | dw=({w5_0[0]-w_sk[0]},{w5_1[0]-w_sk[0]})")
