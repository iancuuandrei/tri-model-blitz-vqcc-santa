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

def div1_hyb_gen(Q, delta, K=4, F1=5, rows=17, mux_upto=0, cut_mode="1ms", bias_uK=0):
    U = delta.astype(np.int64) << F1
    s = {1: (U < 0).astype(np.int64)}
    b_acc = np.zeros_like(Q)
    low = {1: 2, 2: 0, 3: 1, 4: 0, 5: -2, 6: -3}
    ovfs = []
    for j in range(1, K + 1):
        bj = 1 - s[j]; b_acc = (b_acc << 1) | bj; Bfull = (Q << j) | b_acc
        lsb_pos = 6 - 2 * j; p = low[j]; sh = p - lsb_pos
        T = ((Bfull >> sh) << (p + F1)) if sh >= 0 else (Bfull << (lsb_pos + F1))
        if j <= 2: T = T + ((1 + 2 * s[j]) << (2 * (2 - j) + F1)); cin = 0
        elif j <= 5: cin = (Bfull >> (sh - 1)) & 1 if sh >= 1 else 0
        else: cin = s[6]
        ext = 0
        if j == 5: ext = ((1 ^ s[4] ^ s[3]) << (F1 - 1)) + (1 << (F1 - 2))
        elif j == 6: ext = (1 ^ s[5] ^ s[4]) << (F1 - 3)
        U = U + ext - (1 - 2 * s[j]) * (T + (cin << (p + F1)))
        U, ov = S._check_wrap(U, 15 - j + F1)
        if ov: ovfs.append((j, ov))
        s[j + 1] = (U < 0).astype(np.int64)
    if K == 3: U = U + (3 << (F1 - 2)) + bias_uK
    elif K == 4: U = U + ((1 ^ s[4] ^ s[3]) << (F1 - 1)) + (7 << (F1 - 4)) + bias_uK
    elif K == 5: U = U + ((1 ^ s[5] ^ s[4]) << (F1 - 3)) + ((1 << (F1 - 3)) - 1) - (1 << (F1 - 6)) * 0 + bias_uK
    # Exact check for K=5 F1>=6: bits -3..-6 are [1^s4^s5, 1, 1, 1], bits < -6 are 0!
    if K == 5 and F1 >= 6:
        U = U - (((1 << (F1 - 3)) - 1) - (7 << (F1 - 6)))
    D_int = (Q << (K + 1)) | (b_acc << 1) | 1
    for j in range(K + 1, rows + 1):
        t = 5 - K - j
        if t >= -F1: T = D_int << (t + F1); cin = 0
        elif t == -F1 - 1: T = D_int >> 1; cin = (1 - s[j]) if cut_mode == "1ms" else s[j]
        else: sh = (-F1) - t; T = D_int >> sh; cin = (D_int >> (sh - 1)) & 1
        U = U - (1 - 2 * s[j]) * (T + cin)
        U, ov = S._check_wrap(U, 15 - j + F1)
        if ov: ovfs.append((j, ov))
        s[j + 1] = (U < 0).astype(np.int64)
    D_bits = rows + 1
    D = (1 - s[1]) << (D_bits - 1)
    for j in range(2, D_bits + 1): D = D + (s[j] << (D_bits - j))
    D = S.M._wrap(D, D_bits)
    return s, D, ovfs

class _PM: pass
PM = _PM(); PM.div1_hyb_gen = div1_hyb_gen

x, kr, qi, dri, target, tol = S.load_domain_and_ref()
cx = np.array([0, 1, 2], dtype=np.int64)[np.maximum(0, kr - 7)]
h = S.correction()
n_in = (8 * qi + 4) ** 2 + dri
U_ideal = (1 << 27) * (4.0 * (2 * qi + 1) / np.sqrt(n_in.astype(np.float64)) - 1.0)
k7 = x >= 256

# 1. Exact baseline skip
s_sk, _ = S.M.div1(qi, dri)
D_sk = S.M.div2_dividend(s_sk, np.zeros_like(kr))
P_sk, _ = S.div2_hw(qi, D_sk ^ cx, mode="skip")
U_sk = 2 * P_sk + h[(P_sk >> 7) + 2048]
e_sk = U_sk[k7] - U_ideal[k7]
print(f"0. BASELINE skip        : eU(k<=7)=[{e_sk.min():+6.3f}, {e_sk.max():+6.3f}] span={e_sk.max()-e_sk.min():.3f} U")

# 2. Exact ideal continuous root t_exact -> D18_exact = round(-t_exact * 2^15) -> skip DIV2 + FIVE
t_exact = np.sqrt(n_in.astype(np.float64)) - (8 * qi + 4)
D_exact = np.rint(-t_exact * (1 << 15)).astype(np.int64)
P_ex, _ = S.div2_hw(qi, D_exact ^ cx, mode="skip")
U_ex = 2 * P_ex + h[(P_ex >> 7) + 2048]
e_ex = U_ex[k7] - U_ideal[k7]
print(f"1. EXACT D18 + skip D2  : eU(k<=7)=[{e_ex.min():+6.3f}, {e_ex.max():+6.3f}] span={e_ex.max()-e_ex.min():.3f} U")

# 3. Exact continuous K=4 linear (ZERO dm1 truncation: exact (n - c4^2)/(2*c4)!)
for K in (3, 4, 5):
    _, D_f10, _ = PM.div1_hyb_gen(qi, dri, K=K, F1=12, rows=17, mux_upto=0, cut_mode="1ms", bias_uK=0)
    P_f10, _ = S.div2_hw(qi, D_f10 ^ cx, mode="skip")
    U_f10 = 2 * P_f10 + h[(P_f10 >> 7) + 2048]
    e_f10 = U_f10[k7] - U_ideal[k7]
    dD = D_f10[k7] - D_exact[k7]
    print(f"2. K={K} EXACT (F1=12)    : eU(k<=7)=[{e_f10.min():+6.3f}, {e_f10.max():+6.3f}] span={e_f10.max()-e_f10.min():.3f} U | D-D_ex in [{dD.min():+d}, {dD.max():+d}]")

# 4. Now sweep F1 = 5, 6, 7, 8 for K = 4 and K = 5 with dm1!
for K in (4, 5):
    for F1 in (5, 6, 7):
        for cm in ("1ms", "s"):
            _, D_h, ov1 = PM.div1_hyb_gen(qi, dri, K=K, F1=F1, rows=17, mux_upto=0, cut_mode=cm, bias_uK=0)
            P_h, _ = S.div2_hw(qi, D_h ^ cx, mode="skip")
            U_h = 2 * P_h + h[(P_h >> 7) + 2048]
            e_h = U_h[k7] - U_ideal[k7]
            dD = D_h[k7] - D_exact[k7]
            print(f"3. K={K} F1={F1} dm1 {cm:3s} r=17: eU(k<=7)=[{e_h.min():+6.3f}, {e_h.max():+6.3f}] span={e_h.max()-e_h.min():.3f} U | D-D_ex in [{dD.min():+d}, {dD.max():+d}] | ov1={len(ov1)}")

# 5. WAIT A SECOND! Check WHY K=4 F1=5 dm1 had D - D_ex so wide! Print worst input of K=4 F1=5 dm1!
_, D45, _ = PM.div1_hyb_gen(qi, dri, K=4, F1=5, rows=17, mux_upto=0, cut_mode="1ms", bias_uK=0)
dD45 = D45 - D_exact
print(f"\nWorst D45 - D_exact: min={dD45.min()} at x={int(np.argmin(dD45))+1}, max={dD45.max()} at x={int(np.argmax(dD45))+1}")
# Check if `div1_hyb_gen` dm1 ACTUALLY MATCHES exact telescoping dm1 hardware!!
# WAIT A MINUTE!! CHECK THE TELESCOPING HARDWARE FORMULA FOR dm1!!
# In div1_lin.py:
#   V = V + ext - (1 - 2*s[j]) * (T + cin)
# where at t <= -F1 - 2, bit -F1 is VIRTUAL r[-F1] = ref ^ D_int[sh - 1], and cin = D_int[sh - 1]!
# WAIT A SECOND!! CHECK `U` AT BIT -F1 IN `div1_hyb_gen` WHEN `t == -F1 - 1` AND `t <= -F1 - 2`!!
for xi in (int(np.argmin(dD45)) + 1, int(np.argmax(dD45)) + 1):
    i = xi - 1
    q1 = qi[i:i+1]; dr1 = dri[i:i+1]
    print(f"\nTrace x={xi} (q={qi[i]}, dr={dri[i]}, D_ex={D_exact[i]}, D_sk={D_sk[i]}, D45={D45[i]}):")
    U = dr1 << 5; s = {1: (U < 0).astype(int)}; b_acc = np.zeros(1, dtype=int)
    low = {1: 2, 2: 0, 3: 1, 4: 0}
    for j in range(1, 5):
        bj = 1 - s[j]; b_acc = (b_acc << 1) | bj; Bfull = (q1 << j) | b_acc; sh = low[j] - (6 - 2*j)
        T = ((Bfull >> sh) << (low[j]+5)) if sh >= 0 else (Bfull << (6-2*j+5))
        if j <= 2: T += (1 + 2*s[j]) << (2*(2-j)+5); cin = 0
        else: cin = (Bfull >> (sh-1)) & 1
        U = S.M._wrap(U - (1-2*s[j])*(T + (cin << (low[j]+5))), 20-j)
        s[j+1] = (U < 0).astype(int)
    U = U + ((1 ^ s[4] ^ s[3]) << 4) + 14
    D_int = (q1 << 5) | (b_acc << 1) | 1
    U_exact_f = float(U[0])
    cum_err = 0.0
    for j in range(5, 18):
        t = 1 - j
        exact_term = float(D_int[0]) * (2.0 ** (t + 5))
        if t >= -5:
            T = D_int << (t + 5); cin = 0
        elif t == -6:
            T = D_int >> 1; cin = 1 - s[j]
        else:
            sh = -5 - t; T = D_int >> sh; cin = (D_int >> (sh - 1)) & 1
        hw_term = float(T[0] + cin[0] if isinstance(cin, np.ndarray) else T[0] + cin)
        step_err = -(1 - 2*int(s[j][0])) * (hw_term - exact_term)
        cum_err += step_err
        U = S.M._wrap(U - (1-2*s[j])*(T + cin), 20-j)
        U_exact_f -= (1 - 2*int(s[j][0])) * exact_term
        s[j+1] = (U < 0).astype(int)
        print(f"  j={j:2d} t={t:3d} s={int(s[j][0])} exact={exact_term:8.3f} hw={hw_term:7.1f} step_err={step_err:+6.3f} cum_err={cum_err:+7.3f} U_hw={int(U[0]):+7d} U_ex={U_exact_f:+9.3f} bit-5={int(U[0])&1}")
