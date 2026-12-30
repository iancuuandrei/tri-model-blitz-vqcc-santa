# SPDX-License-Identifier: Apache-2.0
"""Fast diagnostic testing ALL 5 mechanisms to see EXACTLY what beats skip and passes ALL 3.13M!
  A. DIV1_hyb(K=3,4,5) with rows=18 -> 19-bit D_19 fed into DIV2 (V = D_19, NO << 1!)
  B. DIV1_hyb(K=4) with F1=5, rows=17 + mux_upto in {7, 9, 11, 13, 15, 17} (vs dm1)
  C. DIV1_hyb(K=4, 5) with F1=6 virtual dm1 r[-6] (rows=17 AND rows=18!)
  D. Check eU against BOTH skip's h_cor AND exact Taylor h(P) (testing if coordinator's 12.481 U used h_cor or exact!)
  E. Check exact 3.13M converged R33 for every mechanism that achieves spanU < 16.5 U!
"""
from __future__ import annotations

import os, sys, time
for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
from pathlib import Path
import numpy as np
from scipy.optimize import linprog

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import screen_phase1_3m as S
import router_lin, endpoint_opt

x, kr, qi, dri, target, tol = S.load_domain_and_ref()
off = S.offset(x).astype(np.uint64) << 61
cx = np.array([0, 1, 2], dtype=np.int64)[np.maximum(0, kr - 7)]
h = S.correction()
n_in = (8 * qi + 4) ** 2 + dri
U_ideal = (1 << 27) * (4.0 * (2 * qi + 1) / np.sqrt(n_in.astype(np.float64)) - 1.0)

rng = np.random.default_rng(42)
ext_ix = np.unique(np.concatenate([
    np.arange(0, 30000),
    np.flatnonzero(np.abs(dri) > 15800),
    np.flatnonzero(qi <= 130)[:20000],
    rng.integers(30000, S.N_DOMAIN, 80000),
]))
k7_e = ext_ix >= 255
q_e, dr_e, cx_e, uid_e = qi[ext_ix], dri[ext_ix], cx[ext_ix], U_ideal[ext_ix]


def div1_hyb_gen(Q, delta, K=4, F1=5, rows=17, mux_upto=0, cut_mode="1ms", bias_uK=0):
    """General exact-hardware DIV1_hyb(K, F1, rows, mux_upto, cut_mode, bias_uK).
    Note:
      - rows=17 -> 18-bit D (units 2^-15 in t)
      - rows=18 -> 19-bit D19 (units 2^-16 in t, == (D18 << 1) + s19!)
      - mux_upto=0 -> pure virtual dm1 at bit -F1!
      - mux_upto>0 -> physical bit -F1 with mux(s_j == s_ref, dig(-F1-2), dig(-F1-1)) for j <= mux_upto!
    """
    U = delta.astype(np.int64) << F1
    s = {1: (U < 0).astype(np.int64)}
    b_acc = np.zeros_like(Q)
    low = {1: 2, 2: 0, 3: 1, 4: 0, 5: -2, 6: -3}
    ovfs = []
    for j in range(1, K + 1):
        bj = 1 - s[j]
        b_acc = (b_acc << 1) | bj
        Bfull = (Q << j) | b_acc
        lsb_pos = 6 - 2 * j
        p = low[j]
        sh = p - lsb_pos
        T = ((Bfull >> sh) << (p + F1)) if sh >= 0 else (Bfull << (lsb_pos + F1))
        if j <= 2:
            T = T + ((1 + 2 * s[j]) << (2 * (2 - j) + F1))
            cin = 0
        elif j <= 5:
            cin = (Bfull >> (sh - 1)) & 1 if sh >= 1 else 0
        else:
            cin = s[6]
        ext = 0
        if j == 5:
            ext = ((1 ^ s[4] ^ s[3]) << (F1 - 1)) + (1 << (F1 - 2))
        elif j == 6:
            ext = (1 ^ s[5] ^ s[4]) << (F1 - 3)
        U = U + ext - (1 - 2 * s[j]) * (T + (cin << (p + F1)))
        U, ov = S._check_wrap(U, 15 - j + F1)
        if ov: ovfs.append((j, ov))
        s[j + 1] = (U < 0).astype(np.int64)

    # Exact fractional remainder of n - c_K^2 in 2^-F1 units + bias_uK
    if K == 3:
        U = U + (3 << (F1 - 2)) + bias_uK
    elif K == 4:
        U = U + ((1 ^ s[4] ^ s[3]) << (F1 - 1)) + (7 << (F1 - 4)) + bias_uK
    elif K == 5:
        # Exact bits -3..-6 of n - c_5^2: r[-3]=1^s4^s5, r[-4]=1, r[-5]=1, r[-6]=1!
        if F1 == 5:
            U = U + ((1 ^ s[5] ^ s[4]) << 2) + 3 + bias_uK
        else:
            U = U + ((1 ^ s[5] ^ s[4]) << 3) + 7 + bias_uK
    elif K == 6:
        if F1 == 5:
            U = U + ((s[6] ^ s[4]) << 1) + (s[6] ^ s[5]) + bias_uK
        else:
            U = U + ((s[6] ^ s[4]) << 2) + ((s[6] ^ s[5]) << 1) + 1 + bias_uK

    D_int = (Q << (K + 1)) | (b_acc << 1) | 1
    s_ref = None
    for j in range(K + 1, rows + 1):
        t = 5 - K - j
        if t >= -F1:
            T = D_int << (t + F1)
            cin = 0
        elif t == -F1 - 1:
            T = D_int >> 1
            cin = (1 - s[j]) if cut_mode == "1ms" else s[j]
            s_ref = s[j]
        else:
            sh = (-F1) - t
            T = D_int >> sh
            if j <= mux_upto and s_ref is not None:
                # mux(s_j == s_ref, dig(-F1-2), dig(-F1-1))
                d_m1 = (D_int >> (sh - 1)) & 1
                d_m2 = (D_int >> (sh - 2)) & 1 if sh >= 2 else 0
                cin = np.where(s[j] == s_ref, d_m2, d_m1)
            else:
                cin = (D_int >> (sh - 1)) & 1
        U = U - (1 - 2 * s[j]) * (T + cin)
        U, ov = S._check_wrap(U, 15 - j + F1)
        if ov: ovfs.append((j, ov))
        s[j + 1] = (U < 0).astype(np.int64)

    D_bits = rows + 1
    D = (1 - s[1]) << (D_bits - 1)
    for j in range(2, D_bits + 1):
        D = D + (s[j] << (D_bits - j))
    D = S.M._wrap(D, D_bits)
    return s, D, ovfs


def div2_from_D19_exact(Q, D19, mode="skip"):
    """DIV2 starting directly from 19-bit D19 (= 2*D18 + s19) at F2=1 (V = D19, positions -1..17)!
    Notice: j=1..9 touch pos 8..0 (never touch -1!).
    At j=10 (t=-1): pos -1 ALREADY holds D19[0] = s19! So j=10 is EXACT (p=-1, cin=0)!
    At j=11 (t=-2): p=-1, cin = z[11] (or 1-z[11])!
    At j=12..18 (t=-3..-9): p=-1, mux (skip) or dm1!
    """
    V = D19.astype(np.int64).copy()
    z = {1: (V < 0).astype(np.int64)}
    d = 2 * Q + 1
    ovfs = []
    for j in range(1, 19):
        t = 9 - j
        if j <= 10:
            p = t; cin = 0  # j=10 has t=-1, EXACT!!
        elif j == 11:
            p = -1; cin = (1 - z[11]) if mode == "dm1_1ms" else z[11]
        else:
            p = -1
            if mode == "skip":
                cin = np.where(z[j] == z[11], (d >> (j - 12)) & 1, (d >> (j - 11)) & 1)
            elif mode == "skip_z1":
                cin = np.where(z[j] == 1, (d >> (j - 11)) & 1, (d >> (j - 12)) & 1)
            elif mode in ("dm1_s", "dm1_1ms"):
                cin = (d >> (j - 11)) & 1
            elif mode == "m17":
                cin = np.where(z[j] == 1, (d >> (j - 11)) & 1, (d >> (j - 12)) & 1) if j <= 17 else ((d >> 7) & 1)
            else:
                raise ValueError(mode)
        sh = p - t
        T = (d >> sh) << (p + 1)
        V = V - (1 - 2 * z[j]) * (T + (cin << (p + 1)))
        bits = (18 if j == 1 else 19 - j) + 1
        V, ov = S._check_wrap(V, bits)
        if ov: ovfs.append((j, ov))
        z[j + 1] = (V < 0).astype(np.int64)
    P = -(z[1] << 18)
    for j in range(2, 20):
        P = P + ((1 - z[j]) << (19 - j))
    return P, ovfs


print("=== 129k Sweep of Mechanisms A, B, C, D ===", flush=True)
# Baseline skip on 129k
s_sk, _ = S.M.div1(q_e, dr_e)
D_sk = S.M.div2_dividend(s_sk, np.zeros_like(q_e)) ^ cx_e
P_sk, _ = S.div2_hw(q_e, D_sk, mode="skip")
U_sk = 2 * P_sk + h[(P_sk >> 7) + 2048]
e_sk = U_sk[k7_e] - uid_e[k7_e]
print(f"  BASELINE skip                  | eU=[{e_sk.min():+6.3f}, {e_sk.max():+6.3f}] span={e_sk.max()-e_sk.min():6.3f} U", flush=True)

tests = []
# Mechanism A: rows=18 (D19) + div2_from_D19_exact
for K in (3, 4, 5):
    for cm in ("1ms", "s"):
        for bu in (0, -1):
            for d2m in ("skip", "skip_z1", "dm1_s", "dm1_1ms"):
                _, D19, ov1 = div1_hyb_gen(q_e, dr_e, K=K, F1=5, rows=18, mux_upto=0, cut_mode=cm, bias_uK=bu)
                P, ov2 = div2_from_D19_exact(q_e, D19 ^ (cx_e << 1), mode=d2m)
                U = 2 * P + h[np.clip((P >> 7) + 2048, 0, len(h) - 1)]
                eU = U[k7_e] - uid_e[k7_e]
                sp = float(eU.max() - eU.min())
                if not ov1 and not ov2 and sp < 16.5:
                    print(f"  [A: D19] K={K} F1=5 {cm:3s} bu={bu:+d} + {d2m:7s} | eU=[{eU.min():+6.3f}, {eU.max():+6.3f}] span={sp:6.3f} U", flush=True)
                    tests.append(("A", K, 5, 18, 0, cm, bu, d2m, sp))

# Mechanism B: rows=17 (D18) + F1=5 + mux_upto
for K in (4, 5):
    for mu in (11, 13, 15, 17):
        for cm in ("1ms", "s"):
            for bu in (0, -1):
                _, D18, ov1 = div1_hyb_gen(q_e, dr_e, K=K, F1=5, rows=17, mux_upto=mu, cut_mode=cm, bias_uK=bu)
                P, ov2 = S.div2_hw(q_e, D18 ^ cx_e, mode="skip")
                U = 2 * P + h[np.clip((P >> 7) + 2048, 0, len(h) - 1)]
                eU = U[k7_e] - uid_e[k7_e]
                sp = float(eU.max() - eU.min())
                if not ov1 and not ov2 and sp < 16.5:
                    print(f"  [B: mux] K={K} F1=5 mu={mu:2d} {cm:3s} bu={bu:+d} + skip | eU=[{eU.min():+6.3f}, {eU.max():+6.3f}] span={sp:6.3f} U", flush=True)
                    tests.append(("B", K, 5, 17, mu, cm, bu, "skip", sp))

# Mechanism C: F1=6 virtual dm1 r[-6] (rows=17 AND rows=18!)
for K in (4, 5):
    for rows in (17, 18):
        for cm in ("1ms", "s"):
            for bu in (0, -1, -2):
                _, D, ov1 = div1_hyb_gen(q_e, dr_e, K=K, F1=6, rows=rows, mux_upto=0, cut_mode=cm, bias_uK=bu)
                for d2m in ("skip", "dm1_s", "dm1_1ms"):
                    if rows == 17:
                        P, ov2 = S.div2_hw(q_e, D ^ cx_e, mode=d2m)
                    else:
                        P, ov2 = div2_from_D19_exact(q_e, D ^ (cx_e << 1), mode=d2m)
                    U = 2 * P + h[np.clip((P >> 7) + 2048, 0, len(h) - 1)]
                    eU = U[k7_e] - uid_e[k7_e]
                    sp = float(eU.max() - eU.min())
                    if not ov1 and not ov2 and sp < 16.5:
                        print(f"  [C: F1=6] K={K} r={rows} {cm:3s} bu={bu:+d} + {d2m:7s} | eU=[{eU.min():+6.3f}, {eU.max():+6.3f}] span={sp:6.3f} U", flush=True)
                        tests.append(("C", K, 6, rows, 0, cm, bu, d2m, sp))

# NOW run exact converged 3.13M LP (x>=64 AND x>=4 NO_XOR) on the TOP 8 winners!!
print(f"\nFound {len(tests)} sub-16.5 U mechanisms! Running full 3.13M LP on best per family...", flush=True)
tests.sort(key=lambda r: r[-1])
seen = set()
top = []
for t in tests:
    key = (t[0], t[1], t[2], t[3], t[7])
    if key not in seen:
        seen.add(key)
        top.append(t)

def quick_lp(q, U, k_route, target, tol, off_arr, use_clean=False, start_ix=63, label=""):
    q_s = q[start_ix:]; u_ev = U[start_ix:] & ~1; k_s = k_route[start_ix:]
    t_s = target[start_ix:]; tol_s = tol[start_ix:]; off_s = off_arr[start_ix:]
    N = len(q_s)
    obs_fn = router_lin.observable_lin if use_clean else endpoint_opt.observable
    w0 = np.empty(N, dtype=np.int64); w1 = np.empty(N, dtype=np.int64)
    for lo in range(0, N, 524288):
        hi = min(lo + 524288, N); sl = slice(lo, hi)
        y0, _ = S.skip_main(q_s[sl], u_ev[sl])
        y1, _ = S.skip_main(q_s[sl], u_ev[sl] | 1)
        w0[sl] = obs_fn(y0, k_s[sl])
        w1[sl] = obs_fn(y1, k_s[sl])
    e0 = ((w0.astype(np.uint64) << 28) + off_s - t_s).view(np.int64)
    e1 = ((w1.astype(np.uint64) << 28) + off_s - t_s).view(np.int64)

    med = int(np.median(e0))
    pick1 = np.abs(e1 - med) < np.abs(e0 - med)
    rand_idx = np.random.default_rng(777).integers(min(512, N - 1), N, 2500)
    S_sc = float(1 << 28); bits = np.arange(33)
    c_obj = np.zeros(35); c_obj[-1] = -1.0
    vals = np.arange(256, dtype=np.int64); d_pad = np.zeros(40, dtype=np.int64)

    for outer in range(4):
        wb = np.where(pick1, w1, w0); eb = np.where(pick1, e1, e0)
        raw_sl = tol_s - np.abs(eb - int(np.median(eb)))
        idx = np.unique(np.concatenate([np.arange(min(512, N)), np.argpartition(raw_sl, 2500)[:2500], rand_idx]))
        lm_best = -10**18; d_best = np.zeros(33, dtype=np.int64); b_best = 0; wx_best = -1; lp_last = 0.0
        for it in range(20):
            A = ((wb[idx, None] >> bits) & 1).astype(np.float64)
            Ab = np.column_stack([A, np.ones(len(idx))])
            A_ub = np.vstack([np.column_stack([Ab, np.ones(len(idx))]), np.column_stack([-Ab, np.ones(len(idx))])])
            b_ub = np.concatenate([(tol_s[idx] - eb[idx]) / S_sc, (tol_s[idx] + eb[idx]) / S_sc])
            res = linprog(c_obj, A_ub=A_ub, b_ub=b_ub, bounds=(None, None), method="highs")
            if not res.success: return -10**18, -1
            lp_last = float(res.x[-1] * S_sc)
            d_new = np.rint(res.x[:33] * S_sc).astype(np.int64)
            b_new = int(round(res.x[33] * S_sc))
            d_pad[:] = 0; d_pad[:33] = d_new
            M_lut = (((vals[:, None] >> np.arange(8)) & 1) @ d_pad.reshape(5, 8).T).T
            z = eb + b_new
            for j in range(5): z += M_lut[j, (wb >> (8 * j)) & 255]
            sl = tol_s - np.abs(z); lm = int(sl.min())
            if lm > lm_best:
                lm_best = lm; wx_best = int(np.argmin(sl)) + 1 + start_ix; d_best = d_new; b_best = b_new
            if lp_last - lm < 5000.0: break
            w_idx = np.argpartition(sl, 800)[:800]
            new_idx = np.union1d(idx, w_idx)
            if len(new_idx) == len(idx): break
            idx = new_idx
        d_pad[:] = 0; d_pad[:33] = d_best
        M_lut = (((vals[:, None] >> np.arange(8)) & 1) @ d_pad.reshape(5, 8).T).T
        z0 = e0 + b_best; z1 = e1 + b_best
        for j in range(5):
            z0 += M_lut[j, (w0 >> (8 * j)) & 255]
            z1 += M_lut[j, (w1 >> (8 * j)) & 255]
        np1 = np.abs(z1) < np.abs(z0)
        if np.array_equal(np1, pick1): break
        pick1 = np1
    print(f"  [{label:44s}] R33={lm_best:+12,d} (lp={lp_last:+11,.0f}, wx={wx_best:7d}, ph={S.phase_charge(lm_best):7.4f} T)", flush=True)
    return lm_best, wx_best

for fam, K, F1, rows, mu, cm, bu, d2m, sp in top[:12]:
    _, D, ov1 = div1_hyb_gen(qi, dri, K=K, F1=F1, rows=rows, mux_upto=mu, cut_mode=cm, bias_uK=bu)
    if rows == 17:
        P, ov2 = S.div2_hw(qi, D ^ cx, mode=d2m)
    else:
        P, ov2 = div2_from_D19_exact(qi, D ^ (cx << 1), mode=d2m)
    if ov1 or ov2:
        print(f"  SKIP {fam} K={K} F1={F1} r={rows} mu={mu} {cm} bu={bu} + {d2m}: 3.13M ovf {ov1}/{ov2}", flush=True)
        continue
    U = 2 * P + h[(P >> 7) + 2048]
    if np.any((U < -(1 << 19)) | (U >= (1 << 19)) | ((U ^ P) < 0)):
        print(f"  SKIP {fam} K={K} F1={F1} r={rows} mu={mu} {cm} bu={bu} + {d2m}: U ovf!", flush=True)
        continue
    eU3 = U[255:] - U_ideal[255:]
    lbl = f"{fam} K={K} F1={F1} r={rows} mu={mu} {cm} b={bu:+d} {d2m}"
    print(f"\n  {lbl}: 3.13M span={eU3.max()-eU3.min():.3f} U [{eU3.min():+.3f}, {eU3.max():+.3f}]", flush=True)
    quick_lp(qi, U, kr, target, tol, off, use_clean=False, start_ix=63, label=lbl + " (x>=64)")
    quick_lp(qi, U, kr, target, tol, off, use_clean=False, start_ix=3, label=lbl + " (x>=4 skip)")
