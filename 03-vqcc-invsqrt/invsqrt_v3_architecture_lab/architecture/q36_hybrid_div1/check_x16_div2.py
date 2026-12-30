# SPDX-License-Identifier: Apache-2.0
"""URGENT 15s CHECK: What is R33(x >= 16) for K5 F6 + DIV2 in {skip, m17, m16, m15, m14, dm1_s}?!
Did m16/m15/dm1_s ONLY fail on x=14 (k=9 CODE/alias)?! Also check ALL 24 CODE perms on x=4..15!"""
import os, sys, time, math
for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ARCH = HERE.parent
SKIP = ARCH / "council58" / "skip"
Q36BE = ARCH / "q36_back_end"
Q36LIN = ARCH / "q36_lin_sub58"
U19 = ARCH / "q35_q36_u19"
for _p in (HERE, U19, Q36BE, Q36LIN, SKIP, SKIP / "vendor"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import screen_phase1_3m as S
from exact_lp_3m import solve_lp_3m_exact
import router_lin, endpoint_opt

t0 = time.time()
x, kr, qi, dri, target, tol = S.load_domain_and_ref()
off = S.offset(x).astype(np.uint64) << 61
cx = np.array([0, 1, 2], dtype=np.int64)[np.maximum(0, kr - 7)]
h = S.correction()


def div1_r17(Q, delta, K=5, F1=6, cm="s", bu=0):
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


def div2_r17(Q, D_in, mu=18, j10_1ms=False, bu2=0):
    V = D_in.astype(np.int64) << 1
    z = {1: (V < 0).astype(np.int64)}
    d = 2 * Q + 1
    for j in range(1, 19):
        t = 9 - j
        if j <= 9: p = t; cin = 0; ext = 0
        elif j == 10: p = 0; cin = (1 - z[10]) if j10_1ms else z[10]; ext = 0
        elif j == 11: p = 0; cin = (d >> 1) & 1; ext = 0
        else:
            p = -1
            if j <= mu: cin = np.where(z[j] == 1, (d >> (j - 11)) & 1, (d >> (j - 12)) & 1)
            else: cin = (d >> (j - 11)) & 1
            ext = ((z[11] ^ (Q & 1)) + bu2) if j == 12 else 0
        T = (d >> (p - t)) << (p + 1)
        V = S.M._wrap(V + ext - (1 - 2 * z[j]) * (T + (cin << (p + 1))), (18 if j == 1 else 19 - j) + 1)
        z[j + 1] = (V < 0).astype(np.int64)
    P = -(z[1] << 18)
    for j in range(2, 20): P = P + ((1 - z[j]) << (19 - j))
    return P


def check_lp(U, start_ix=15, use_clean=False):
    q_s = qi[start_ix:]; u_ev = U[start_ix:] & ~1; k_s = kr[start_ix:]
    t_s = target[start_ix:]; tol_s = tol[start_ix:]; off_s = off[start_ix:]
    N = len(q_s)
    obs_fn = router_lin.observable_lin if use_clean else endpoint_opt.observable
    w0 = np.empty(N, dtype=np.int64); w1 = np.empty(N, dtype=np.int64)
    for lo in range(0, N, 524288):
        hi = min(lo + 524288, N); sl = slice(lo, hi)
        y0, _ = S.skip_main(q_s[sl], u_ev[sl])
        y1, _ = S.skip_main(q_s[sl], u_ev[sl] | 1)
        w0[sl] = obs_fn(y0, k_s[sl]); w1[sl] = obs_fn(y1, k_s[sl])
    e0 = ((w0.astype(np.uint64) << 28) + off_s - t_s).view(np.int64)
    e1 = ((w1.astype(np.uint64) << 28) + off_s - t_s).view(np.int64)
    med = int(np.median(e0))
    pick1 = np.abs(e1 - med) < np.abs(e0 - med)
    lut_bits = ((np.arange(2048, dtype=np.int64)[:, None] >> np.arange(11, dtype=np.int64)[None, :]) & 1)
    c0_0 = (w0 & 0x7FF).astype(np.int32); c1_0 = ((w0 >> 11) & 0x7FF).astype(np.int32); c2_0 = ((w0 >> 22) & 0x7FF).astype(np.int32)
    c0_1 = (w1 & 0x7FF).astype(np.int32); c1_1 = ((w1 >> 11) & 0x7FF).astype(np.int32); c2_1 = ((w1 >> 22) & 0x7FF).astype(np.int32)
    m_best = -10**18; wx_best = -1
    for _ in range(3):
        wb = np.where(pick1, w1, w0)
        m, wx, d_full, b_int, lp_ub, it = solve_lp_3m_exact(wb, k_s, t_s, tol_s, off_units=off_s)
        m_best, wx_best = m, wx + 1 + start_ix
        L0 = lut_bits @ d_full[0:11]; L1 = lut_bits @ d_full[11:22]; L2 = lut_bits @ d_full[22:33]
        z0 = e0 + b_int + L0[c0_0] + L1[c1_0] + L2[c2_0]
        z1 = e1 + b_int + L0[c0_1] + L1[c1_1] + L2[c2_1]
        np1 = np.abs(z1) < np.abs(z0)
        if np.array_equal(np1, pick1): break
        pick1 = np1
    return m_best, wx_best


D5_s = div1_r17(qi, dri, K=5, F1=6, cm="s", bu=0)
D5_1 = div1_r17(qi, dri, K=5, F1=6, cm="1ms", bu=0)
print("=== Exact 3.13M R33(x >= 16) AND x >= 4 (clean vs skip_obs) ===", flush=True)
for dname, D5 in [("K5_F6_s", D5_s), ("K5_F6_1ms", D5_1)]:
    for d2lbl, mu, j10 in [
        ("m17", 17, False), ("m16", 16, False), ("m15", 15, False),
        ("m14", 14, False), ("dm1_s", 11, False), ("dm1_1ms", 11, True),
    ]:
        P = div2_r17(qi, D5 ^ cx, mu=mu, j10_1ms=j10)
        U = 2 * P + h[(P >> 7) + 2048]
        m16, wx16 = check_lp(U, start_ix=15, use_clean=True)
        m16_sk, wx16_sk = check_lp(U, start_ix=15, use_clean=False)
        print(f"  {dname:9s} + {d2lbl:7s} | x>=16 clean={m16:+12,d} (wx={wx16:7d}) | x>=16 skip={m16_sk:+12,d} (wx={wx16_sk:7d})", flush=True)

print(f"Done in {time.time()-t0:.1f}s!", flush=True)
