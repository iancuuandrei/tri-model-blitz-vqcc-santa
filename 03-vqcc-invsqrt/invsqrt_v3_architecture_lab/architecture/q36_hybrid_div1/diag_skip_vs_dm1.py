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

# Check exact D_sk - D_exact vs D_k4_dm1 - D_exact vs D_k4_mux - D_exact vs D_k5_f6 - D_exact on ALL 3.13M!
x, kr, qi, dri, target, tol = S.load_domain_and_ref()
n_in = (8 * qi + 4) ** 2 + dri
t_exact = np.sqrt(n_in.astype(np.float64)) - (8 * qi + 4)
D_exact_f = -t_exact * (1 << 15)  # continuous float!
k7 = x >= 256

# 1. skip D18 error
s_sk, U_sk_end = S.M.div1(qi, dri)
D_sk = S.M.div2_dividend(s_sk, np.zeros_like(kr))
eD_sk = D_sk[k7] - D_exact_f[k7]
print(f"skip D18       : eD in [{eD_sk.min():+6.3f}, {eD_sk.max():+6.3f}] spanD={eD_sk.max()-eD_sk.min():.3f} | *4U = {(eD_sk.max()-eD_sk.min())*4:.2f} U")

# 2. Check K=4, 5, 6 with F1=5 dm1, F1=5 mux(15), F1=6 dm1!
def run_hyb(K, F1, mode="dm1", mu=0, cm="1ms"):
    U = dri.astype(np.int64) << F1
    s = {1: (U < 0).astype(np.int64)}
    b_acc = np.zeros_like(qi)
    low = {1: 2, 2: 0, 3: 1, 4: 0, 5: -2, 6: -3}
    for j in range(1, K + 1):
        bj = 1 - s[j]; b_acc = (b_acc << 1) | bj; Bfull = (qi << j) | b_acc
        lsb_pos = 6 - 2 * j; p = low[j]; sh = p - lsb_pos
        T = ((Bfull >> sh) << (p + F1)) if sh >= 0 else (Bfull << (lsb_pos + F1))
        if j <= 2: T = T + ((1 + 2 * s[j]) << (2 * (2 - j) + F1)); cin = 0
        elif j <= 5: cin = (Bfull >> (sh - 1)) & 1 if sh >= 1 else 0
        else: cin = s[6]
        ext = 0
        if j == 5: ext = ((1 ^ s[4] ^ s[3]) << (F1 - 1)) + (1 << (F1 - 2))
        elif j == 6: ext = (1 ^ s[5] ^ s[4]) << (F1 - 3)
        U = S.M._wrap(U + ext - (1 - 2 * s[j]) * (T + (cin << (p + F1))), 15 - j + F1)
        s[j + 1] = (U < 0).astype(np.int64)
    if K == 4: U = U + ((1 ^ s[4] ^ s[3]) << (F1 - 1)) + (7 << (F1 - 4))
    elif K == 5:
        if F1 == 5: U = U + ((1 ^ s[5] ^ s[4]) << 2) + 3
        else: U = U + ((1 ^ s[5] ^ s[4]) << (F1 - 3)) + (7 << (F1 - 6))
    elif K == 6:
        if F1 == 5: U = U + ((s[6] ^ s[4]) << 1) + (s[6] ^ s[5])
        else: U = U + ((s[6] ^ s[4]) << (F1 - 4)) + ((s[6] ^ s[5]) << (F1 - 5)) + (1 << (F1 - 6))
    D_int = (qi << (K + 1)) | (b_acc << 1) | 1
    s_ref = None
    for j in range(K + 1, 18):
        t = 5 - K - j
        if t >= -F1:
            T = D_int << (t + F1); cin = 0
        elif t == -F1 - 1:
            T = D_int >> 1; cin = (1 - s[j]) if cm == "1ms" else s[j]; s_ref = s[j]
        else:
            sh = (-F1) - t; T = D_int >> sh
            if mode == "mux" and j <= mu and s_ref is not None:
                cin = np.where(s[j] == s_ref, (D_int >> (sh - 2)) & 1, (D_int >> (sh - 1)) & 1)
            elif mode == "mux_s1" and j <= mu:
                # Standard DIV2/DIV1_lin mux: cin = dig(-F1-1) if s[j]==1 else dig(-F1-2)!!
                cin = np.where(s[j] == 1, (D_int >> (sh - 1)) & 1, (D_int >> (sh - 2)) & 1)
            elif mode == "dm1_s1":
                # Wait: what if cin = dig(-F1-1) ALWAYS (dm1) vs s[j] == 1?
                cin = (D_int >> (sh - 1)) & 1
            else:
                cin = (D_int >> (sh - 1)) & 1
        U = S.M._wrap(U - (1 - 2 * s[j]) * (T + cin), 15 - j + F1)
        s[j + 1] = (U < 0).astype(np.int64)
    D = (1 - s[1]) << 17
    for j in range(2, 19): D = D + (s[j] << (18 - j))
    D = S.M._wrap(D, 18)
    eD = D[k7] - D_exact_f[k7]
    print(f"K={K} F1={F1} {mode:6s} mu={mu:2d} {cm:3s}: eD in [{eD.min():+6.3f}, {eD.max():+6.3f}] spanD={eD.max()-eD.min():.3f} | U_end in [{U.min():+4d}, {U.max():+4d}]")

for K in (4, 5):
    run_hyb(K, 5, "dm1", 0, "1ms")
    run_hyb(K, 5, "dm1", 0, "s")
    run_hyb(K, 5, "mux", 15, "1ms")
    run_hyb(K, 5, "mux", 15, "s")
    run_hyb(K, 5, "mux_s1", 15, "1ms")
    run_hyb(K, 5, "mux_s1", 15, "s")
    run_hyb(K, 6, "dm1", 0, "s")
    run_hyb(K, 6, "dm1", 0, "1ms")
