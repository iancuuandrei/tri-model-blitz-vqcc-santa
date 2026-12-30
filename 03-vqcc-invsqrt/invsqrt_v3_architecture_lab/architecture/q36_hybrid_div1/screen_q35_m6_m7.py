# SPDX-License-Identifier: Apache-2.0
"""Quick Phase 1.4 screen of DIV1_hyb(K=3,4,5,6) on Q=35, m=6 (vs o35_front_v2 339.25 T)
across ALL 3,133,452 inputs!
"""
from __future__ import annotations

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
MAX_X = 3133452
x = np.arange(1, MAX_X + 1, dtype=np.int64)
n = x.copy()
kr = np.zeros_like(x)
for _ in range(11):
    sh = n < (1 << 20)
    n = np.where(sh, n << 2, n)
    kr += sh

# m=6: Q in [64..127], d = 2Q+1 in [129..255], c_0 = 8*d = 16*Q + 8, delta = n - c_0^2 in [-32768, 32767]
npr = n >> 8
rem = ((npr >> 12) & 3) - 1
Q6 = np.ones_like(n)
for j in range(5, -1, -1):
    pair = (npr >> (2 * j)) & 3
    rem = np.where(rem < 0, 4 * rem + pair + 4 * Q6 + 3, 4 * rem + pair - 4 * Q6 - 1)
    Q6 = 2 * Q6 + (rem >= 0)
delta6 = n - (16 * Q6 + 8) ** 2
d6 = 2 * Q6 + 1

# Exact signs/scales (matching o35_front_v2):
# D_s = (1-s1)<<18 + sum_{j=2..19} s_j << (19-j) = -2^15 * (sqrt(n) - 8 d)  (signed 19-bit, [-2^18, 2^18))
# DIV2_m6 divides D_s by d * 2^(11 - j) for j=1..19 (t=10 at j=1 => d*2^10 <= 261,120; t=-8 at j=19 => P_ex = 2^8 * (-D_s) / d = 2^23 * (sqrt(n)-8d)/d = 2^26 * (sqrt(n)/(8d) - 1)!)
D_ex_f = -(1 << 15) * (np.sqrt(n.astype(np.float64)) - 8.0 * d6)
P_ex_f = (1 << 26) * (np.sqrt(n.astype(np.float64)) / (8.0 * d6) - 1.0)


def div1_m6_hyb(Q, delta, K=4, F1=5, cm="1ms", bu=0):
    U = delta.astype(np.int64) << F1
    s = {1: (U < 0).astype(np.int64)}
    b_acc = np.zeros_like(Q)
    low = {1: 4, 2: 2, 3: 0, 4: 1, 5: 0, 6: -2}
    ovfs = []
    c_val = (16 * Q + 8).astype(np.float64)
    for j in range(1, K + 1):
        bj = 1 - s[j]
        b_acc = (b_acc << 1) | bj
        Bfull = (Q << j) | b_acc
        lsb_pos = 8 - 2 * j
        p = low[j]
        sh = p - lsb_pos
        T = ((Bfull >> sh) << (p + F1)) if sh >= 0 else (Bfull << (lsb_pos + F1))
        if j <= 3:
            T = T + ((1 + 2 * s[j]) << (lsb_pos - 2 + F1))
            cin = 0
        else:
            cin = (Bfull >> (sh - 1)) & 1 if sh >= 1 else 0
        U = U - (1 - 2 * s[j]) * (T + (cin << (p + F1)))
        U, ov = S._check_wrap(U, 16 - j + F1)
        if ov:
            ovfs.append((j, ov))
        s[j + 1] = (U < 0).astype(np.int64)
        c_val = c_val + (2 * bj - 1) * (2.0 ** (3 - j))

    rem_exact = np.rint((n.astype(np.float64) - c_val * c_val) * (1 << F1)).astype(np.int64)
    diff = rem_exact - U
    U = U + diff + bu

    D_int = (Q << (K + 1)) | (b_acc << 1) | 1
    for j in range(K + 1, 19):
        t = 7 - K - j
        if t >= -F1:
            T = D_int << (t + F1); cin = 0
        elif t == -F1 - 1:
            T = D_int >> 1; cin = (1 - s[j]) if cm == "1ms" else s[j]
        else:
            sh = (-F1) - t
            T = D_int >> sh
            cin = (D_int >> (sh - 1)) & 1
        U = U - (1 - 2 * s[j]) * (T + cin)
        U, ov = S._check_wrap(U, 16 - j + F1)
        if ov:
            ovfs.append((j, ov))
        s[j + 1] = (U < 0).astype(np.int64)

    D = (1 - s[1]) << 18
    for j in range(2, 20):
        D = D + (s[j] << (19 - j))
    return S.M._wrap(D, 19), ovfs, np.unique(diff)


def div2_m6(Q, D_in, mux_upto=18):
    V = D_in.astype(np.int64) << 1
    z = {1: (V < 0).astype(np.int64)}
    d = 2 * Q + 1
    ovfs = []
    for j in range(1, 20):
        t = 11 - j
        if j <= 11: p = t; cin = 0; ext = 0
        elif j == 12: p = 0; cin = z[12]; ext = 0
        elif j == 13: p = 0; cin = (d >> 1) & 1; ext = 0
        else:
            p = -1
            if j <= mux_upto:
                cin = np.where(z[j] == 1, (d >> (j - 13)) & 1, (d >> (j - 14)) & 1)
            else:
                cin = (d >> (j - 13)) & 1
            ext = (z[13] ^ (Q & 1)) if j == 14 else 0
        T = (d >> (p - t)) << (p + 1)
        V = V + ext - (1 - 2 * z[j]) * (T + (cin << (p + 1)))
        V, ov = S._check_wrap(V, (19 if j == 1 else 20 - j) + 1)
        if ov:
            ovfs.append((j, ov))
        z[j + 1] = (V < 0).astype(np.int64)
    P = -(z[1] << 19)
    for j in range(2, 21):
        P = P + ((1 - z[j]) << (20 - j))
    return P, ovfs


print("=== Phase 1.4: Q=35, m=6 DIV1_hyb(K=3,4,5) Exact 3.13M Screen ===", flush=True)
print("  (o35_front_v2 reference: j6_1 F1=5 + m18 has 2*(P-P_ex) span ~ 10.5 U; F1=4 fails at 16.28 U)", flush=True)
for K, F1, cm in [
    (4, 5, "1ms"), (4, 5, "s"),
    (5, 5, "1ms"), (5, 5, "s"),
    (4, 6, "1ms"), (5, 6, "1ms"),
    (3, 5, "1ms"),
]:
    D, ov1, udiff = div1_m6_hyb(Q6, delta6, K=K, F1=F1, cm=cm)
    # 2*(P - P_ex) from D alone: P_from_D = -2^8 * D / d => 2*(P_from_D - P_ex) = -512 * (D - D_ex_f) / d
    eD = -512.0 * (D.astype(np.float64) - D_ex_f) / d6.astype(np.float64)
    P18, ov2 = div2_m6(Q6, D, mux_upto=18)
    Pdm1, ov2d = div2_m6(Q6, D, mux_upto=13)
    eP18 = 2.0 * (P18.astype(np.float64) - P_ex_f)
    ePdm = 2.0 * (Pdm1.astype(np.float64) - P_ex_f)
    print(f"  m=6 K={K} F1={F1} {cm:3s} (ext={list(udiff)}) | ov1={ov1} ov2={ov2}/{ov2d} | "
          f"D1=[{eD.min():+6.2f},{eD.max():+6.2f}] ({eD.max()-eD.min():5.2f} U) | "
          f"+m18=[{eP18.min():+6.2f},{eP18.max():+6.2f}] ({eP18.max()-eP18.min():5.2f} U) | "
          f"+dm1=[{ePdm.min():+6.2f},{ePdm.max():+6.2f}] ({ePdm.max()-ePdm.min():5.2f} U)", flush=True)

print(f"\nDone in {time.time()-t0:.1f}s!", flush=True)
