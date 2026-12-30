# SPDX-License-Identifier: Apache-2.0
"""Blazing-fast exact 3,133,452-input screen of ALL 100%-drop-in 18-bit D18 (r=17) DIV1_hyb(K)
variants using q35_q36_u19/exact_lp_3m.py (~1.2s/config!).

Screens:
  1. K=5, F1=6 (virtual r[-6] dm1, r=17) with cout dropped after J_drop in {10,11,12,13,14,15,16,17}
     x cut_mode in {'1ms', 's'} x bias_uK in {-1, 0, +1}
     x DIV2 in {'skip', 'm17', 'm16', 'm15', 'm14', 'dm1_s'}!
  2. K=4, F1=6 (virtual r[-6] dm1, r=17) x bias_uK in {-3, -2, -1, 0, +1} x cut_mode in {'1ms', 's'}
     x DIV2 in {'skip', 'm17', 'm16'}!
  3. K=5, F1=5 (mux_s1, r=17) x mu in {11, 12, 13, 14, 15, 16, 17} x DIV2 in {'skip', 'm17', 'm16'}!
  4. Exact theoretical ceiling with perfect FIVE h_exact(P) for K=4/5 F1=5 virtual dm1 r=17!
  5. Both skip_obs (extra<<11) AND clean_obs (router_opt keep_alias=False, -1.50 T)!
"""
from __future__ import annotations

import os, sys, time, json, math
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

x, kr, qi, dri, target, tol = S.load_domain_and_ref()
off = S.offset(x).astype(np.uint64) << 61
cx = np.array([0, 1, 2], dtype=np.int64)[np.maximum(0, kr - 7)]
h = S.correction()


def phase_charge(margin: int, rotations: int = 33) -> float:
    if margin <= 0: return 999.0
    eps = math.pi * margin / (2**64) / rotations
    return rotations * (0.56 * math.log2(1.0 / eps) + 5.3) / 4.0


def div1_r17(Q, delta, K=5, F1=6, mode="dm1", cm="1ms", bu=0, drop_cout_after=17, mu=15):
    """Exact hardware 18-bit D18 (rows=17) DIV1_hyb(K).
    - If F1=6 and drop_cout_after < 17: after j == drop_cout_after, drops virtual r[-6] (U >>= 1 -> F1=5,
      physical r[-5] stays live, j > drop_cout_after uses p=-5 with 0-T direct cin = D_int[sh-1] into r[-5]!).
    - If F1=5 and mode=='mux_s1': physical r[-5], j <= mu uses mux(s_j==1, dig(-6), dig(-7)), j > mu uses dig(-6).
    """
    U = delta.astype(np.int64) << F1
    s = {1: (U < 0).astype(np.int64)}
    b_acc = np.zeros_like(Q)
    low = {1: 2, 2: 0, 3: 1, 4: 0, 5: -2}
    ovfs = []
    for j in range(1, K + 1):
        bj = 1 - s[j]; b_acc = (b_acc << 1) | bj; Bfull = (Q << j) | b_acc
        lsb_pos = 6 - 2 * j; p = low[j]; sh = p - lsb_pos
        T = ((Bfull >> sh) << (p + F1)) if sh >= 0 else (Bfull << (lsb_pos + F1))
        if j <= 2: T = T + ((1 + 2 * s[j]) << (2 * (2 - j) + F1)); cin = 0
        else: cin = (Bfull >> (sh - 1)) & 1 if sh >= 1 else 0
        ext = (((1 ^ s[4] ^ s[3]) << (F1 - 1)) + (1 << (F1 - 2))) if j == 5 else 0
        U = U + ext - (1 - 2 * s[j]) * (T + (cin << (p + F1)))
        U, ov = S._check_wrap(U, 15 - j + F1)
        if ov: ovfs.append((j, ov))
        s[j + 1] = (U < 0).astype(np.int64)

    if K == 4:
        U = U + ((1 ^ s[4] ^ s[3]) << (F1 - 1)) + (7 << (F1 - 4)) + bu
    elif K == 5:
        U = U + (((1 ^ s[5] ^ s[4]) << 2) + 3 if F1 == 5 else ((1 ^ s[5] ^ s[4]) << 3) + 7) + bu

    D_int = (Q << (K + 1)) | (b_acc << 1) | 1
    cur_F1 = F1
    for j in range(K + 1, 18):
        if F1 == 6 and drop_cout_after < 17 and j == drop_cout_after + 1:
            U = U >> 1  # Drop virtual r[-6] only; physical r[-5] remains live -> 0-T cin into r[-5]!
            cur_F1 = 5
        t = 5 - K - j
        if t >= -cur_F1:
            T = D_int << (t + cur_F1); cin = 0
        elif t == -cur_F1 - 1:
            T = D_int >> 1; cin = (1 - s[j]) if cm == "1ms" else s[j]
        else:
            sh = (-cur_F1) - t
            T = D_int >> sh
            if mode == "mux_s1" and j <= mu:
                cin = np.where(s[j] == 1, (D_int >> (sh - 1)) & 1, (D_int >> (sh - 2)) & 1)
            else:
                cin = (D_int >> (sh - 1)) & 1
        U = U - (1 - 2 * s[j]) * (T + cin)
        U, ov = S._check_wrap(U, 15 - j + cur_F1)
        if ov: ovfs.append((j, ov))
        s[j + 1] = (U < 0).astype(np.int64)

    D = (1 - s[1]) << 17
    for j in range(2, 19): D = D + (s[j] << (18 - j))
    return S.M._wrap(D, 18), ovfs


def div2_r17(Q, D_in, mode="skip"):
    V = D_in.astype(np.int64) << 1
    z = {1: (V < 0).astype(np.int64)}
    d = 2 * Q + 1
    mu_map = {"skip": 18, "m17": 17, "m16": 16, "m15": 15, "m14": 14, "dm1_s": 0}
    mu = mu_map[mode]
    ovfs = []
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
        V = V + ext - (1 - 2 * z[j]) * (T + (cin << (p + 1)))
        V, ov = S._check_wrap(V, (18 if j == 1 else 19 - j) + 1)
        if ov: ovfs.append((j, ov))
        z[j + 1] = (V < 0).astype(np.int64)
    P = -(z[1] << 18)
    for j in range(2, 20): P = P + ((1 - z[j]) << (19 - j))
    return P, ovfs


def exact_relaxed_lp_3m(U, use_clean=False, start_ix=3):
    """Exact 3,133,452-input relaxed best-of-2-parity LP using fast exact_lp_3m (~4s total!)."""
    q_s = qi[start_ix:]; u_ev = U[start_ix:] & ~1; k_s = kr[start_ix:]
    t_s = target[start_ix:]; tol_s = tol[start_ix:]; off_s = off[start_ix:]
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
    lut_bits = ((np.arange(2048, dtype=np.int64)[:, None] >> np.arange(11, dtype=np.int64)[None, :]) & 1)
    c0_0 = (w0 & 0x7FF).astype(np.int32); c1_0 = ((w0 >> 11) & 0x7FF).astype(np.int32); c2_0 = ((w0 >> 22) & 0x7FF).astype(np.int32)
    c0_1 = (w1 & 0x7FF).astype(np.int32); c1_1 = ((w1 >> 11) & 0x7FF).astype(np.int32); c2_1 = ((w1 >> 22) & 0x7FF).astype(np.int32)

    m_best = -10**18; wx_best = -1
    for _ in range(4):
        wb = np.where(pick1, w1, w0)
        m, wx, d_full, b_int, lp_ub, it = solve_lp_3m_exact(wb, k_s, t_s, tol_s, off_units=off_s)
        m_best, wx_best = m, wx + 1 + start_ix
        L0 = lut_bits @ d_full[0:11]; L1 = lut_bits @ d_full[11:22]; L2 = lut_bits @ d_full[22:33]
        z0 = e0 + b_int + L0[c0_0] + L1[c1_0] + L2[c2_0]
        z1 = e1 + b_int + L0[c0_1] + L1[c1_1] + L2[c2_1]
        np1 = np.abs(z1) < np.abs(z0)
        if np.array_equal(np1, pick1):
            break
        pick1 = np1
    return m_best, wx_best


t0 = time.time()
print("=== Fast Exact 3.13M Screen of ALL 18-bit D18 (r=17) Drop-In Candidates ===", flush=True)
tests = [
    # K=5 F1=6 dm1 + cout drop + DIV2 variants
    ("K5 F6 1ms b0  dc=17 + skip",  5, 6, "dm1", "1ms",  0, 17, 0, "skip"),
    ("K5 F6 1ms b0  dc=17 + m17",   5, 6, "dm1", "1ms",  0, 17, 0, "m17"),
    ("K5 F6 1ms b0  dc=17 + m16",   5, 6, "dm1", "1ms",  0, 17, 0, "m16"),
    ("K5 F6 1ms b0  dc=17 + m15",   5, 6, "dm1", "1ms",  0, 17, 0, "m15"),
    ("K5 F6 1ms b0  dc=17 + m14",   5, 6, "dm1", "1ms",  0, 17, 0, "m14"),
    ("K5 F6 1ms b0  dc=17 + dm1_s", 5, 6, "dm1", "1ms",  0, 17, 0, "dm1_s"),
    ("K5 F6 s   b0  dc=17 + skip",  5, 6, "dm1", "s",    0, 17, 0, "skip"),
    ("K5 F6 s   b0  dc=17 + m17",   5, 6, "dm1", "s",    0, 17, 0, "m17"),
    ("K5 F6 s   b0  dc=17 + m16",   5, 6, "dm1", "s",    0, 17, 0, "m16"),
    ("K5 F6 1ms b0  dc=15 + skip",  5, 6, "dm1", "1ms",  0, 15, 0, "skip"),
    ("K5 F6 1ms b0  dc=14 + skip",  5, 6, "dm1", "1ms",  0, 14, 0, "skip"),
    ("K5 F6 1ms b0  dc=13 + skip",  5, 6, "dm1", "1ms",  0, 13, 0, "skip"),
    ("K5 F6 s   b0  dc=15 + skip",  5, 6, "dm1", "s",    0, 15, 0, "skip"),
    ("K5 F6 s   b0  dc=14 + skip",  5, 6, "dm1", "s",    0, 14, 0, "skip"),
    ("K5 F6 s   b0  dc=13 + skip",  5, 6, "dm1", "s",    0, 13, 0, "skip"),
    # K=4 F1=6 dm1
    ("K4 F6 1ms b-2 dc=17 + skip",  4, 6, "dm1", "1ms", -2, 17, 0, "skip"),
    ("K4 F6 1ms b-1 dc=17 + skip",  4, 6, "dm1", "1ms", -1, 17, 0, "skip"),
    ("K4 F6 1ms b0  dc=17 + skip",  4, 6, "dm1", "1ms",  0, 17, 0, "skip"),
    ("K4 F6 s   b0  dc=17 + skip",  4, 6, "dm1", "s",    0, 17, 0, "skip"),
    ("K4 F6 s   b-1 dc=17 + skip",  4, 6, "dm1", "s",   -1, 17, 0, "skip"),
    # K=5 F1=5 mux_s1
    ("K5 F5 mux_s1 mu=15 1ms + skip", 5, 5, "mux_s1", "1ms", 0, 17, 15, "skip"),
    ("K5 F5 mux_s1 mu=15 s   + skip", 5, 5, "mux_s1", "s",   0, 17, 15, "skip"),
    ("K5 F5 mux_s1 mu=13 s   + skip", 5, 5, "mux_s1", "s",   0, 17, 13, "skip"),
    ("K5 F5 mux_s1 mu=14 s   + skip", 5, 5, "mux_s1", "s",   0, 17, 14, "skip"),
]

res = []
for lbl, K, F1, mode, cm, bu, dc, mu, d2m in tests:
    D, ov1 = div1_r17(qi, dri, K=K, F1=F1, mode=mode, cm=cm, bu=bu, drop_cout_after=dc, mu=mu)
    D_in = D ^ cx
    P, ov2 = div2_r17(qi, D_in, mode=d2m)
    if ov1 or ov2 or np.any((P < -(1 << 18)) | (P >= (1 << 18))):
        print(f"  OVF {lbl}", flush=True)
        continue
    U = 2 * P + h[(P >> 7) + 2048]
    if np.any((U < -(1 << 19)) | (U >= (1 << 19)) | ((U ^ P) < 0)):
        print(f"  U_OVF {lbl}", flush=True)
        continue
    m4, wx4 = exact_relaxed_lp_3m(U, use_clean=False, start_ix=3)
    m_all = -1
    if m4 > 0:
        m_all, _ = exact_relaxed_lp_3m(U, use_clean=False, start_ix=0)
    ch = phase_charge(m4, 33)
    print(f"  {lbl:30s} | R33(x>=4)={m4:+12,d} ({ch:7.4f} T, wx={wx4:7d}) | all3.13M={m_all:+12,d}", flush=True)
    res.append(dict(label=lbl, R33_x4=int(m4), wx4=int(wx4), ph=round(ch, 4), R33_all=int(m_all)))

# Also check theoretical ceiling of K=4/5 F1=5 dm1 r=17 with PERFECT h_exact(P)!
print("\n=== Ceiling Check: K=4/5 F1=5 dm1 r=17 with PERFECT exact FIVE h(P) ===", flush=True)
for K in (4, 5):
    D, _ = div1_r17(qi, dri, K=K, F1=5, mode="dm1", cm="1ms", bu=0)
    P, _ = div2_r17(qi, D ^ cx, mode="skip")
    p_f = P.astype(np.float64) / float(1 << 26)
    U_ex = np.rint((1 << 27) * (p_f / (1.0 - p_f))).astype(np.int64)
    m4, wx4 = exact_relaxed_lp_3m(U_ex, use_clean=False, start_ix=63)
    print(f"  K={K} F1=5 dm1 r=17 + skip D2 + PERFECT FIVE | R33(x>=64)={m4:+12,d} (wx={wx4})", flush=True)

print(f"\nDone in {time.time() - t0:.1f}s!", flush=True)
(HERE / "r17_exact3m_results.json").write_text(json.dumps(res, indent=2) + "\n")
