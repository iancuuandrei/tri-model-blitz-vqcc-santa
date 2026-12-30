# SPDX-License-Identifier: Apache-2.0
"""Quick 10s sign-fixed Phase 1.4 check for Q=35, m=6 DIV1_hyb(K=4,5,6) vs o35_front_v2."""
import os, sys, time
for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ARCH = HERE.parent
SKIP = ARCH / "council58" / "skip"
for _p in (HERE, SKIP, SKIP / "vendor"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import screen_phase1_3m as S

t0 = time.time()
x = np.arange(1, 3133453, dtype=np.int64)
n = x.copy(); kr = np.zeros_like(x)
for _ in range(11):
    sh = n < (1 << 20); n = np.where(sh, n << 2, n); kr += sh
npr = n >> 8; rem = ((npr >> 12) & 3) - 1; Q6 = np.ones_like(n)
for j in range(5, -1, -1):
    pair = (npr >> (2 * j)) & 3
    rem = np.where(rem < 0, 4 * rem + pair + 4 * Q6 + 3, 4 * rem + pair - 4 * Q6 - 1)
    Q6 = 2 * Q6 + (rem >= 0)
delta6 = n - (16 * Q6 + 8) ** 2; d6 = 2 * Q6 + 1
D_ex_f = -(1 << 15) * (np.sqrt(n.astype(np.float64)) - 8.0 * d6)
P_ex_f = (1 << 26) * (np.sqrt(n.astype(np.float64)) / (8.0 * d6) - 1.0)


def div1_m6_hyb(Q, delta, K=5, F1=5, cm="1ms"):
    U = delta.astype(np.int64) << F1
    s = {1: (U < 0).astype(np.int64)}; b_acc = np.zeros_like(Q)
    low = {1: 4, 2: 2, 3: 0, 4: 1, 5: 0, 6: -2}
    c_val = (16 * Q + 8).astype(np.float64)
    for j in range(1, K + 1):
        bj = 1 - s[j]; b_acc = (b_acc << 1) | bj; Bfull = (Q << j) | b_acc
        lsb_pos = 8 - 2 * j; p = low[j]; sh = p - lsb_pos
        T = ((Bfull >> sh) << (p + F1)) if sh >= 0 else (Bfull << (lsb_pos + F1))
        if j <= 3: T = T + ((1 + 2 * s[j]) << (lsb_pos - 2 + F1)); cin = 0
        else: cin = (Bfull >> (sh - 1)) & 1 if sh >= 1 else 0
        ext = 0
        if j == 6:
            ext = ((1 ^ s[5] ^ s[4]) << (F1 - 1)) + (1 << (F1 - 2))
        U = S.M._wrap(U + ext - (1 - 2 * s[j]) * (T + (cin << (p + F1))), 16 - j + F1)
        s[j + 1] = (U < 0).astype(np.int64)
        c_val = c_val + (2 * bj - 1) * (2.0 ** (3 - j))
    rem_exact = np.rint((n.astype(np.float64) - c_val * c_val) * (1 << F1)).astype(np.int64)
    U = U + (rem_exact - U)
    D_int = (Q << (K + 1)) | (b_acc << 1) | 1
    for j in range(K + 1, 19):
        t = 7 - K - j
        if t >= -F1: T = D_int << (t + F1); cin = 0
        elif t == -F1 - 1: T = D_int >> 1; cin = (1 - s[j]) if cm == "1ms" else s[j]
        else: sh = (-F1) - t; T = D_int >> sh; cin = (D_int >> (sh - 1)) & 1
        U = S.M._wrap(U - (1 - 2 * s[j]) * (T + cin), 16 - j + F1)
        s[j + 1] = (U < 0).astype(np.int64)
    D = (1 - s[1]) << 18
    for j in range(2, 20): D = D + (s[j] << (19 - j))
    return S.M._wrap(D, 19)


def div2_m6(Q, D_in, mux_upto=18):
    V = D_in.astype(np.int64) << 1
    z = {1: (V < 0).astype(np.int64)}; d = 2 * Q + 1
    for j in range(1, 20):
        t = 11 - j
        if j <= 11: p = t; cin = 0; ext = 0
        elif j == 12: p = 0; cin = z[12]; ext = 0
        elif j == 13: p = 0; cin = (d >> 1) & 1; ext = 0
        else:
            p = -1
            cin = np.where(z[j] == 1, (d >> (j - 13)) & 1, (d >> (j - 14)) & 1) if j <= mux_upto else (d >> (j - 13)) & 1
            ext = (z[13] ^ (Q & 1)) if j == 14 else 0
        T = (d >> (p - t)) << (p + 1)
        V = S.M._wrap(V + ext - (1 - 2 * z[j]) * (T + (cin << (p + 1))), (19 if j == 1 else 20 - j) + 1)
        z[j + 1] = (V < 0).astype(np.int64)
    P = -(z[1] << 19)
    for j in range(2, 21): P = P + ((1 - z[j]) << (20 - j))
    return P


print("=== Q=35, m=6 DIV1_hyb(K=4,5,6) Exact 3.13M 2*(P - P_ex) Span ===")
for K, F1, cm in [(4, 5, "1ms"), (5, 5, "1ms"), (5, 5, "s"), (5, 6, "s"), (6, 5, "s"), (6, 6, "s")]:
    D = div1_m6_hyb(Q6, delta6, K=K, F1=F1, cm=cm)
    P18 = div2_m6(Q6, D, mux_upto=18)
    # Note: P18 has opposite sign to P_ex_f -> check sign!
    s_sign = -1.0 if np.mean(P18 * P_ex_f) < 0 else 1.0
    eP18 = 2.0 * (s_sign * P18.astype(np.float64) - P_ex_f)
    # Also compute rspan = max |2*(P-P_ex)| / (tol_U) where tol_U ~ 2^27 * tol_rel ~ 8 * (d/129)
    # Exact o35_front_v2 metric: eP18 span (j6_1 + m18 is ~10.3 U, F1=4 fails at 16.28 U!)
    print(f"  m=6 K={K} F1={F1} {cm:3s} | 2*(P-P_ex) [+m18] = [{eP18.min():+6.2f}, {eP18.max():+6.2f}] (span = {eP18.max()-eP18.min():5.2f} U)", flush=True)
print(f"Done in {time.time()-t0:.1f}s!")
