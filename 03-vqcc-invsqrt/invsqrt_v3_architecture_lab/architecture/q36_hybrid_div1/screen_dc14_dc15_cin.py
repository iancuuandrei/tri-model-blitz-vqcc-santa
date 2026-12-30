# SPDX-License-Identifier: Apache-2.0
"""Quick 30s exact 3.13M screen of 0-T tail cin choices for K5_F6_{s,1ms} at dc=14 and dc=15
(plus DIV2_skip and DIV2_m17) — checks if dc=14 (313.50 T, -6.50 T!) or dc=15+m17 (557.50 T, -5.50 T!)
jumps to high margin!"""
import os, sys, time
for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ARCH = HERE.parent
SKIP = ARCH / "council58" / "skip"
Q36BE = ARCH / "q36_back_end"
U19 = ARCH / "q35_q36_u19"
for _p in (HERE, U19, Q36BE, SKIP, SKIP / "vendor"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import screen_phase1_3m as S
from exact_lp_3m import solve_lp_3m_exact
import endpoint_opt

t0 = time.time()
x, kr, qi, dri, target, tol = S.load_domain_and_ref()
off = S.offset(x).astype(np.uint64) << 61
cx = np.array([0, 1, 2], dtype=np.int64)[np.maximum(0, kr - 7)]
h = S.correction()


def div1_prefix_14(Q, delta, cm="s"):
    """Run K=5, F1=6 up through j=14 (returns U14, s dict, D_int)."""
    F1 = 6; K = 5
    U = delta.astype(np.int64) << F1
    s = {1: (U < 0).astype(np.int64)}; b_acc = np.zeros_like(Q)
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
    U = U + ((1 ^ s[5] ^ s[4]) << 3) + 7
    D_int = (Q << (K + 1)) | (b_acc << 1) | 1
    for j in range(K + 1, 15):
        t = 5 - K - j
        if t >= -F1: T = D_int << (t + F1); cin = 0
        elif t == -F1 - 1: T = D_int >> 1; cin = (1 - s[j]) if cm == "1ms" else s[j]
        else: sh = (-F1) - t; T = D_int >> sh; cin = (D_int >> (sh - 1)) & 1
        U = S.M._wrap(U - (1 - 2 * s[j]) * (T + cin), 15 - j + F1)
        s[j + 1] = (U < 0).astype(np.int64)
    return U, s, D_int


def finish_tail(U14, s_in, D_int, dc=14, c15="d1", c16="d1", c17="d1"):
    """Run j=15, 16, 17 with 0-T cin rules after j > dc.
    Rules for j > dc (at cur_F1 = 5, physical r[-5]):
      'd1' : D_int[sh-1] (nearest 1/2 bit, default)
      'd2' : D_int[sh-2] (1/4 bit)
      's'  : s[j]
      '1ms': 1 - s[j]
      '0'  : 0
      '1'  : 1
    """
    U = U14.copy()
    s = dict(s_in)
    cur_F1 = 6
    ovfs = []
    rules = {15: c15, 16: c16, 17: c17}
    for j in (15, 16, 17):
        if j == dc + 1:
            U = U >> 1; cur_F1 = 5
        t = -j
        sh = (-cur_F1) - t
        T = D_int >> sh
        if j <= dc:
            cin = (D_int >> (sh - 1)) & 1
        else:
            r = rules[j]
            if r == "d1": cin = (D_int >> (sh - 1)) & 1
            elif r == "d2": cin = (D_int >> (sh - 2)) & 1
            elif r == "s": cin = s[j]
            elif r == "1ms": cin = 1 - s[j]
            elif r == "0": cin = 0
            else: cin = 1
        U = U - (1 - 2 * s[j]) * (T + cin)
        U, ov = S._check_wrap(U, 15 - j + cur_F1)
        if ov: ovfs.append((j, ov))
        s[j + 1] = (U < 0).astype(np.int64)
    D = (1 - s[1]) << 17
    for j in range(2, 19): D = D + (s[j] << (18 - j))
    return S.M._wrap(D, 18), ovfs


def div2_mu(Q, D_in, mu=18):
    V = D_in.astype(np.int64) << 1
    z = {1: (V < 0).astype(np.int64)}; d = 2 * Q + 1; v0 = Q & 1
    for j in range(1, 19):
        t = 9 - j
        if j <= 9: p = t; cin = 0; ext = 0
        elif j == 10: p = 0; cin = z[10]; ext = 0
        elif j == 11: p = 0; cin = v0; ext = 0
        else:
            p = -1
            cin = np.where(z[j] == 1, (d >> (j - 11)) & 1, (d >> (j - 12)) & 1) if j <= mu else (d >> (j - 11)) & 1
            ext = (z[11] ^ v0) if j == 12 else 0
        T = (d >> (p - t)) << (p + 1)
        V = S.M._wrap(V + ext - (1 - 2 * z[j]) * (T + (cin << (p + 1))), (18 if j == 1 else 19 - j) + 1)
        z[j + 1] = (V < 0).astype(np.int64)
    P = -(z[1] << 18)
    for j in range(2, 20): P = P + ((1 - z[j]) << (19 - j))
    return P


def check_lp(U, start_ix=3):
    q_s = qi[start_ix:]; u_ev = U[start_ix:] & ~1; k_s = kr[start_ix:]
    t_s = target[start_ix:]; tol_s = tol[start_ix:]; off_s = off[start_ix:]
    N = len(q_s)
    w0 = np.empty(N, dtype=np.int64); w1 = np.empty(N, dtype=np.int64)
    for lo in range(0, N, 524288):
        hi = min(lo + 524288, N); sl = slice(lo, hi)
        y0, _ = S.skip_main(q_s[sl], u_ev[sl])
        y1, _ = S.skip_main(q_s[sl], u_ev[sl] | 1)
        w0[sl] = endpoint_opt.observable(y0, k_s[sl]); w1[sl] = endpoint_opt.observable(y1, k_s[sl])
    e0 = ((w0.astype(np.uint64) << 28) + off_s - t_s).view(np.int64)
    e1 = ((w1.astype(np.uint64) << 28) + off_s - t_s).view(np.int64)
    med = int(np.median(e0)); pick1 = np.abs(e1 - med) < np.abs(e0 - med)
    lut_bits = ((np.arange(2048, dtype=np.int64)[:, None] >> np.arange(11, dtype=np.int64)[None, :]) & 1)
    c0_0 = (w0 & 0x7FF).astype(np.int32); c1_0 = ((w0 >> 11) & 0x7FF).astype(np.int32); c2_0 = ((w0 >> 22) & 0x7FF).astype(np.int32)
    c0_1 = (w1 & 0x7FF).astype(np.int32); c1_1 = ((w1 >> 11) & 0x7FF).astype(np.int32); c2_1 = ((w1 >> 22) & 0x7FF).astype(np.int32)
    m_best = -10**18; wx_best = -1
    for _ in range(3):
        wb = np.where(pick1, w1, w0)
        m, wx, d_full, b_int, _, _ = solve_lp_3m_exact(wb, k_s, t_s, tol_s, off_units=off_s)
        m_best, wx_best = m, wx + 1 + start_ix
        L0 = lut_bits @ d_full[0:11]; L1 = lut_bits @ d_full[11:22]; L2 = lut_bits @ d_full[22:33]
        z0 = e0 + b_int + L0[c0_0] + L1[c1_0] + L2[c2_0]
        z1 = e1 + b_int + L0[c0_1] + L1[c1_1] + L2[c2_1]
        np1 = np.abs(z1) < np.abs(z0)
        if np.array_equal(np1, pick1): break
        pick1 = np1
    return m_best, wx_best


print("=== 0-T Tail cin Screen for K5_F6 dc=14 (313.5 T!) & dc=15 (316.5 T!) ===", flush=True)
for cm in ("s", "1ms"):
    U14, s14, D_int = div1_prefix_14(qi, dri, cm=cm)
    # Test dc=14 with c15 in {d1, s, 1ms}, c16=d1, c17=d1 (+ skip DIV2)
    for c15 in ("d1", "s", "1ms", "d2"):
        for c16 in ("d1", "s", "1ms"):
            if c15 != "d1" and c16 != "d1": continue
            D, ov = finish_tail(U14, s14, D_int, dc=14, c15=c15, c16=c16, c17="d1")
            if ov: continue
            P = div2_mu(qi, D ^ cx, mu=18)
            U = 2 * P + h[(P >> 7) + 2048]
            m4, wx4 = check_lp(U, start_ix=3)
            print(f"  {cm:3s} dc=14 c15={c15:3s} c16={c16:3s} + skip | R33(x>=4)={m4:+12,d} (wx={wx4:7d})", flush=True)
    # Also test dc=15 with c16 in {d1, s, 1ms, d2} (+ skip & m17!)
    for c16 in ("d1", "s", "1ms", "d2"):
        for c17 in ("d1", "s", "1ms"):
            if c16 != "d1" and c17 != "d1": continue
            D, ov = finish_tail(U14, s14, D_int, dc=15, c16=c16, c17=c17)
            if ov: continue
            for mu_lbl, mu in [("skip", 18), ("m17", 17)]:
                P = div2_mu(qi, D ^ cx, mu=mu)
                U = 2 * P + h[(P >> 7) + 2048]
                m4, wx4 = check_lp(U, start_ix=3)
                if m4 > 25_000_000 or (c16 == "d1" and c17 == "d1"):
                    print(f"  {cm:3s} dc=15 c16={c16:3s} c17={c17:3s} + {mu_lbl:4s} | R33(x>=4)={m4:+12,d} (wx={wx4:7d})", flush=True)

print(f"Done in {time.time()-t0:.1f}s!", flush=True)
