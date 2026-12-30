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
import router_lin

x, kr, qi, dri, target, tol = S.load_domain_and_ref()
off = S.offset(x).astype(np.uint64) << 61
cx = np.array([0, 1, 2], dtype=np.int64)[np.maximum(0, kr - 7)]
h = S.correction()

# Inline div1_hyb_f6 (K=4 and K=5, F1=6, rows=18)
def run_d1(K, cm, bu):
    F1 = 6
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
        ext = (((1 ^ s[4] ^ s[3]) << 5) + (1 << 4)) if j == 5 else 0
        U = S.M._wrap(U + ext - (1 - 2 * s[j]) * (T + (cin << (p + F1))), 15 - j + F1)
        s[j + 1] = (U < 0).astype(np.int64)
    if K == 4: U = U + ((1 ^ s[4] ^ s[3]) << 5) + (7 << 2) + bu
    else: U = U + ((1 ^ s[5] ^ s[4]) << 3) + 7 + bu
    D_int = (qi << (K + 1)) | (b_acc << 1) | 1
    for j in range(K + 1, 19):
        t = 5 - K - j
        if t >= -6: T = D_int << (t + 6); cin = 0
        elif t == -7: T = D_int >> 1; cin = (1 - s[j]) if cm == "1ms" else s[j]
        else: sh = (-6) - t; T = D_int >> sh; cin = (D_int >> (sh - 1)) & 1
        U = S.M._wrap(U - (1 - 2 * s[j]) * (T + cin), 15 - j + F1)
        s[j + 1] = (U < 0).astype(np.int64)
    D = (1 - s[1]) << 18
    for j in range(2, 20): D = D + (s[j] << (19 - j))
    return S.M._wrap(D, 19)

for lbl, K, cm, bu in [("K5 F6 1ms b0", 5, "1ms", 0), ("K4 F6 1ms b-1", 4, "1ms", -1)]:
    D19 = run_d1(K, cm, bu) ^ cx
    print(f"\n=== {lbl}: D19 in [{D19.min()}, {D19.max()}] (2^18 = {1<<18}) ===", flush=True)
    # Check EXACT V_j max/min for BOTH F2=0 and F2=1 (t0=10) WITHOUT sign copy (width = 19 - j + F2 vs 20 - j + F2!)
    d = 2 * qi + 1
    for F2 in (0, 1):
        V = D19.astype(np.int64) << F2
        z = {1: (V < 0).astype(np.int64)}
        ov_nosign = []
        for j in range(1, 19):
            t = 10 - j
            if F2 == 0:
                p = t if t >= 0 else 0
                cin = 0 if t >= 0 else (z[j] if t == -1 else ((d >> (-1 - t)) & 1))
                ext = 0
            else:
                if j <= 10: p = t; cin = 0; ext = 0
                elif j == 11: p = 0; cin = z[11]; ext = 0
                elif j == 12: p = 0; cin = (d >> 1) & 1; ext = 0
                else: p = -1; cin = (d >> (j - 12)) & 1; ext = (z[12] ^ (qi & 1)) if j == 13 else 0
            T = (d >> (p - t)) << (p + F2)
            V_next = V + ext - (1 - 2 * z[j]) * (T + (cin << (p + F2)))
            lim_nosign = 1 << (19 - j + F2 - 1)  # 18+F2 bits after j=1 -> NO sign copy!
            lim_sign   = 1 << (20 - j + F2 - 1)  # 19+F2 bits after j=1 -> WITH sign copy!
            ov_no = int(np.count_nonzero((V_next < -lim_nosign) | (V_next >= lim_nosign)))
            ov_si = int(np.count_nonzero((V_next < -lim_sign) | (V_next >= lim_sign)))
            if ov_no:
                ov_nosign.append((j, ov_no, int(V_next.min()), int(V_next.max()), lim_nosign))
            V = S.M._wrap(V_next, 20 - j + F2)
            z[j + 1] = (V < 0).astype(np.int64)
        print(f"  F2={F2}: ov_WITH_sign=0, ov_NO_sign={ov_nosign[:4]} (total j with ov_no={len(ov_nosign)})", flush=True)
        # Also check if NO-sign-copy (t0=9 on D19? Wait: what if D19 is divided with t0=10 and j=1 uses 9-bit win?)
        # Wait: check V_1 max when q is small vs large!
        if F2 == 0 and ov_nosign:
            # Print worst j=1!
            V0 = D19.astype(np.int64)
            z1 = (V0 < 0).astype(np.int64)
            V1 = V0 - (1 - 2 * z1) * (d << 9)
            ix = int(np.argmax(np.abs(V1)))
            print(f"    j=1 max |V1|={abs(V1[ix])} vs 2^17={1<<17}: x={ix+1}, q={qi[ix]}, d={d[ix]}, D19={D19[ix]}, V1={V1[ix]}", flush=True)
