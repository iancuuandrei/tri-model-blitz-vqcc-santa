# SPDX-License-Identifier: Apache-2.0
"""Test exact-weight bipolar cubics (keeping 0.5/0.25 fractional precision + optional 1-AND quartic/cap)
on FULL 3,133,452 inputs, checking both existing cfg['cnot'] and optimal U[0] parity!"""
import os, sys, json, time
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
from pathlib import Path
import numpy as np
from scipy.optimize import linprog

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "architecture" / "council58"))
sys.path.insert(0, str(ROOT / "architecture" / "council58" / "engine"))
sys.path.insert(0, str(ROOT / "architecture" / "neon58_short"))
import short_audit as SA
from round_lp import cache, batches, apply, objective, N
from short_end import inputs

t, sq, c3 = SA.formula(0)
c3c = np.minimum(c3, 60)
H_base = (sq + c3c + 1) >> 1
Z = [None, (t < 0).astype(np.int64)] + [((~t) >> (14 - i)) & 1 for i in range(2, 15)]
D = np.zeros_like(t)
for i in range(1, 15):
    for j in range(i + 1, 15):
        if i + j <= 16:
            D += (Z[i] ^ Z[j]) << (16 - i - j)

db = np.load(ROOT / "architecture" / "council58" / "p0.npy", mmap_mode="r")
ref = cache()
cfg = json.loads((ROOT / "architecture" / "council58" / "body_select0.json").read_text())
p = db["p"].astype(np.int64)
q = db["q"].astype(np.int64)
k = db["k"].astype(np.int64)
pt = p >> 6
idx = pt + 8192

# Exact real cubic+quartic in D-units (= -2 * c(T)):
# Wait: recall D has unit 1/4 of H, i.e., 1/2 of c(T)!
# Let's check exact difference between D_bip and (-2 * c3c)!!
def exact_bip_D(K_cut, include_q4=False, cap_mode="none"):
    # Work in 2*D units (so weight 1.5 in D is exact integer 3 in 2*D, weight 0.75 is 1.5 -> work in 4*D!)
    # 4*D has unit 1/16 of H (= 1/8 of c).
    # Exact linear weights in 4*D: 16 * lin_coeff[j]
    w_real = [None] + [2.0**(-i) for i in range(1, 15)]
    S2 = sum(w_real[i]**2 for i in range(1, 15))
    lin4 = [None] + [int(round(4 * 4 * 64.0 * (3*S2 - 2*w_real[j]**2) * w_real[j])) for j in range(1, 15)]
    # Exact: lin4[1]=256, lin4[2]=224, lin4[3]=124, lin4[4]=63.5->64, lin4[5]=32, lin4[6]=16, lin4[7]=8, lin4[8]=4, lin4[9]=2, lin4[10]=1
    Dc4 = np.zeros_like(t)
    wsum4 = 0
    for j in range(1, min(11, K_cut + 1)):
        if lin4[j]:
            Dc4 += lin4[j] * Z[j]; wsum4 += lin4[j]
    for i in range(1, 15):
        for j in range(i+1, 15):
            for kk in range(j+1, 15):
                s3 = i + j + kk
                if s3 <= K_cut:
                    wt4 = 3 << (11 - s3) if s3 <= 11 else (1 if s3 == 12 else 0)
                    if wt4:
                        Dc4 += wt4 * (Z[i] ^ Z[j] ^ Z[kk]); wsum4 += wt4
    if include_q4:
        # c4 = +1 when H==7 (Z1^Z2=Z1^Z3=Z1^Z4=0) -> -2 in D -> -8 in 4*D!
        q4 = ((Z[1] ^ Z[2] ^ 1) & (Z[1] ^ Z[3] ^ 1) & (Z[1] ^ Z[4] ^ 1))
        Dc4 -= 8 * q4
    if cap_mode == "pos4":
        # When Z1=Z2=Z3=Z4=Z5=0 (T >= 7680, positive top 5 bits 0), add +24 in 4*D (+6 in D, -3 in c)
        hi = (1 - Z[1]) & (1 - Z[2]) & (1 - Z[3]) & (1 - Z[4]) & (1 - Z[5])
        Dc4 += 24 * hi
    elif cap_mode == "pos3":
        # When Z1=Z2=Z3=Z4=0 (T >= 7168), add +16 in 4*D (+4 in D, -2 in c)
        hi = (1 - Z[1]) & (1 - Z[2]) & (1 - Z[3]) & (1 - Z[4])
        Dc4 += 16 * hi
    elif cap_mode == "cap60":
        # Compare exact cap at 60 (purely diagnostic)
        c_eq = (wsum4 // 2 - Dc4) // 8
        over = np.maximum(0, c_eq - 60)
        Dc4 += 8 * over
    return Dc4, wsum4

def full_test(name, H_arr, use_cnot=True):
    t0 = time.perf_counter()
    f = 2 * H_arr + (t & 1)
    dups = SA.all_pairs(f)
    u = 2 * p + f[idx]
    umin, umax = int(u.min()), int(u.max())
    ovf = int(np.sum((u < -(1 << 20)) | (u >= (1 << 20))))
    d = 2 * q + 1
    h_main = ((1 << 27) + u) // (d << 15)
    hmin, hmax = int(h_main.min()), int(h_main.max())
    if ovf > 0 or dups > 0 or hmin < 16 or hmax > 31:
        print(f"SKIP {name:34s}: dups={dups} ovf={ovf} U=[{umin},{umax}] H=[{hmin},{hmax}]", flush=True)
        return None
    w_all = np.empty(N, dtype=np.int64)
    err_all = np.empty(N, dtype=np.int64)
    for sl in batches():
        d_sl = db[sl]
        u_sl = u[sl]
        if use_cnot:
            keys, A = inputs(d_sl, u_sl & ~1)
            sel = [keys.index(tuple(bb)) for bb in cfg["cnot"]]
            act = u_sl ^ np.bitwise_xor.reduce(A[:, sel], 1)
        else:
            act = u_sl
        y_sl, _ = SA.E.main_m(d_sl["q"].astype(np.int64), act, 6)
        w_sl = SA.T.obs_standard(y_sl, d_sl["k"].astype(np.int64))
        w_all[sl] = w_sl
        err_all[sl] = ((w_sl.astype(np.uint64) << 28) - ref["ref"][sl]).view(np.int64)
    tol_all = ref["tol"]
    bits = np.arange(33, dtype=np.int64)
    S_sc = float(1 << 28)
    d_cur = np.array(cfg["phase_fit"]["delta"], dtype=np.int64)
    sl_cur = tol_all - np.abs(err_all + apply(w_all, d_cur))
    ix = np.unique(np.r_[np.arange(256), np.argpartition(sl_cur, 2000)[:2000]])
    best_m = int(sl_cur.min()); best_d = d_cur.copy(); ub = 1e18
    for it in range(25):
        A_m = ((w_all[ix, None] >> bits) & 1).astype(np.float64)
        a_ub = np.vstack([np.column_stack([A_m, np.ones(len(ix))]), np.column_stack([-A_m, np.ones(len(ix))])])
        b_ub = np.r_[(tol_all[ix] - err_all[ix]) / S_sc, (tol_all[ix] + err_all[ix]) / S_sc]
        lp = linprog([0]*33 + [-1], A_ub=a_ub, b_ub=b_ub, bounds=(None, None), options=dict(threads=1))
        if not lp.success:
            break
        ub = float(lp.x[-1] * S_sc)
        d_new = np.rint(lp.x[:-1] * S_sc).astype(np.int64)
        sl_cur = tol_all - np.abs(err_all + apply(w_all, d_new))
        m_now = int(sl_cur.min())
        if m_now > best_m:
            best_m = m_now; best_d = d_new.copy()
        if best_m >= ub - 100 or ub < 0:
            break
        ix_next = np.union1d(ix, np.argpartition(sl_cur, 1500)[:1500])
        if len(ix_next) == len(ix):
            break
        ix = ix_next
    dt = time.perf_counter() - t0
    ph = objective(best_m) if best_m > 0 else float("inf")
    fails = int(np.sum((tol_all - np.abs(err_all + apply(w_all, best_d))) <= 0))
    wx = int(np.argmin(tol_all - np.abs(err_all + apply(w_all, best_d)))) + 1
    print(f"3.13M | {name:34s} | U=[{umin:8d},{umax:8d}] | M={best_m:11d} (UB={ub:11.0f}) | fails={fails:5d} | C_ph={ph:8.4f} | wx={wx} ({dt:.1f}s)", flush=True)
    return dict(name=name, margin=best_m, ub=ub, fails=fails, phase=ph, worst_x=wx, u_range=[umin, umax], delta=best_d.tolist())

# Test exact-precision bipolar K10, K11, K12 with/without q4 and simple 1-AND pos cap!
for K_cut in (10, 11, 12):
    for q4 in (False, True):
        for cm in ("pos3", "pos4"):
            Dc4, ws4 = exact_bip_D(K_cut, include_q4=q4, cap_mode=cm)
            # H = 4095 - ((4*D + Dc4 - ws4//2 + rnd) >> 4)
            # Wait: check exact rounding: -H = ((D - 2*c) >> 2) - 4095 = ((4*D + Dc4 - off4) >> 4) - 4095
            off4 = ws4 // 2
            H_c = 4095 - ((4*D + Dc4 - off4 + 2) >> 4)
            full_test(f"exbip_K{K_cut}_q{int(q4)}_{cm}", H_c)

# ALSO TEST: What about a TINY 4-bit / 5-bit / 6-bit algebraic cubic with exact quartic?!
# Wait: earlier neon58_short saw 6-bit binom FAILED by -22M, 7-bit PASSED by +33M.
# What about HYBRID 6-bit + 1-term 7th bit (only when H>=6: (h2 & h1) * r0)?!
M = np.where(t < 0, ~t, t) >> 6   # 7 bits: H (3b), R (4b)
sgn = np.where(t < 0, -1, 1)
H3 = M >> 4
R4 = M & 15
# Test: 6-bit M6 = M >> 1, PLUS r0 = M & 1 ONLY when H3 >= 6 (or H3 >= 5)!
for h_thresh in (4, 5, 6, 7):
    M_eff = (M & ~1) | np.where(H3 >= h_thresh, M & 1, 0)
    # Wait: if H3 < h_thresh, center the dropped bit as 0.5 -> r = 2*(M_eff & 15) + (1 if H3>=h_thresh else 2)
    r_eff = np.where(H3 >= h_thresh, 2*(M & 15) + 1, 2*(M & 14) + 2)
    c3_num = 32*(H3**3) + 3*(H3**2)*r_eff + ((3*H3*(r_eff**2) + 16) >> 5)
    c3_m = (c3_num + 128) >> 8
    c4_m = (H3 == 7).astype(np.int64)
    c_hyb = np.minimum(sgn * c3_m + c4_m, 60)
    H_hyb = (sq + c_hyb + 1) >> 1
    full_test(f"hyb6_r0_Hge{h_thresh}", H_hyb)
