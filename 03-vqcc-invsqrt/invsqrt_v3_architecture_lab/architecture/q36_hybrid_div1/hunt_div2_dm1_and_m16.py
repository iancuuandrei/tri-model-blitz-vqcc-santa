# SPDX-License-Identifier: Apache-2.0
"""Ultra-fast (~60s total!) 3.13M sweep of:
  1. ALL 0-T DIV2_dm1 centering variants (j10, j11, ext_mode) paired with K5_F6_{s, 1ms} (pre-runs j=1..9 -> 15s!).
  2. Exact 3.13M LP on top 8 DIV2_dm1 configs (with du in {-2, 0, +2})!
  3. Exact ALL-3.13M CODE & clean_obs vs skip_obs check for K5_F6_s + {skip, m17, m16} and K5_F6_1ms + {dc=15+skip, dc=15+m17, dc=16+skip, dc=16+m17}!
"""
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
d_arr = 2 * qi + 1
n_arr = (x << (2 * kr)).astype(np.float64)
P_ex_pos = (1 << 26) * (np.sqrt(n_arr) / (4.0 * d_arr) - 1.0)
p_f = P_ex_pos / float(1 << 26)
# Exact 1/sqrt(n) = (1/(4d)) * (1/(1+p)) = (1/(4d)) * (1 - p/(1+p)), and U_skip ~ -2^27 * p/(1+p)!
U_ex = -(1 << 27) * (p_f / (1.0 + p_f))


def div1_k5f6(Q, delta, cm="s", bu=0, dc=17):
    F1 = 6; K = 5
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
    cur_F1 = F1
    for j in range(K + 1, 18):
        if dc < 17 and j == dc + 1:
            U = U >> 1
            cur_F1 = 5
        t = 5 - K - j
        if t >= -cur_F1: T = D_int << (t + cur_F1); cin = 0
        elif t == -cur_F1 - 1: T = D_int >> 1; cin = (1 - s[j]) if cm == "1ms" else s[j]
        else:
            sh = (-cur_F1) - t; T = D_int >> sh; cin = (D_int >> (sh - 1)) & 1
        U = S.M._wrap(U - (1 - 2 * s[j]) * (T + cin), 15 - j + cur_F1)
        s[j + 1] = (U < 0).astype(np.int64)
    D = (1 - s[1]) << 17
    for j in range(2, 19): D = D + (s[j] << (18 - j))
    return S.M._wrap(D, 18)


def div2_prefix_1_9(Q, D_in):
    V = D_in.astype(np.int64) << 1
    z = {1: (V < 0).astype(np.int64)}
    d = 2 * Q + 1
    for j in range(1, 10):
        t = 9 - j
        T = d << (t + 1)
        V = S.M._wrap(V - (1 - 2 * z[j]) * T, (18 if j == 1 else 19 - j) + 1)
        z[j + 1] = (V < 0).astype(np.int64)
    P_hi = -(z[1] << 18)
    for j in range(2, 11):
        P_hi = P_hi + ((1 - z[j]) << (19 - j))
    return V, z[10], P_hi


def div2_tail_10_18(Q, V9, z10, P_hi, mu=11, j10="z", j11="v0", ext_mode="z11_v0"):
    V = V9.copy()
    d = 2 * Q + 1
    v0 = Q & 1
    z = {10: z10}
    ovfs = []
    for j in range(10, 19):
        t = 9 - j
        if j == 10:
            p = 0; ext = 0
            cin = z[10] if j10 == "z" else (1 - z[10] if j10 == "1mz" else (0 if j10 == "0" else 1))
        elif j == 11:
            p = 0; ext = 0
            if j11 == "v0": cin = v0
            elif j11 == "1mv0": cin = 1 - v0
            elif j11 == "z": cin = z[11]
            else: cin = 1 - z[11]
        else:
            p = -1
            if j <= mu:
                cin = np.where(z[j] == 1, (d >> (j - 11)) & 1, (d >> (j - 12)) & 1)
            else:
                cin = (d >> (j - 11)) & 1
            if j == 12:
                if ext_mode == "z11_v0": ext = z[11] ^ v0
                elif ext_mode == "1_z11_v0": ext = 1 ^ z[11] ^ v0
                elif ext_mode == "z11": ext = z[11]
                elif ext_mode == "1mz11": ext = 1 - z[11]
                elif ext_mode == "0": ext = 0
                else: ext = 1
            else:
                ext = 0
        T = (d >> (p - t)) << (p + 1)
        V = V + ext - (1 - 2 * z[j]) * (T + (cin << (p + 1)))
        V, ov = S._check_wrap(V, (19 - j) + 1)
        if ov: ovfs.append((j, ov))
        z[j + 1] = (V < 0).astype(np.int64)
    P = P_hi.copy()
    for j in range(11, 20):
        P = P + ((1 - z[j]) << (19 - j))
    return P, ovfs


def check_lp_fast(U, start_ix=15, use_clean=False, max_it=3):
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
    for _ in range(max_it):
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


print("=== Step 1: Fast 3.13M Span Screen of 0-T DIV2_dm1 Centering Variants ===", flush=True)
D_s = div1_k5f6(qi, dri, cm="s", bu=0, dc=17)
D_1 = div1_k5f6(qi, dri, cm="1ms", bu=0, dc=17)

# Verify sign of U vs U_ex_pos once!
V9_s, z10_s, Phi_s = div2_prefix_1_9(qi, D_s ^ cx)
P_test, _ = div2_tail_10_18(qi, V9_s, z10_s, Phi_s, mu=18)
U_test = 2 * P_test + h[(P_test >> 7) + 2048]
sl16 = slice(15, None)
e_ref = U_test[sl16] - U_ex[sl16]
print(f"  Sanity check K5F6_s + skip: eU in [{e_ref.min():+.2f}, {e_ref.max():+.2f}], span = {e_ref.max()-e_ref.min():.2f} U", flush=True)

V9_1, z10_1, Phi_1 = div2_prefix_1_9(qi, D_1 ^ cx)
cands = []
for dname, V9, z10, Phi in [("K5F6_s", V9_s, z10_s, Phi_s), ("K5F6_1ms", V9_1, z10_1, Phi_1)]:
    for j10 in ("z", "1mz"):
        for j11 in ("v0", "1mv0", "z", "1mz"):
            for em in ("z11_v0", "1_z11_v0", "z11", "1mz11", "0", "1"):
                P, ov2 = div2_tail_10_18(qi, V9, z10, Phi, mu=11, j10=j10, j11=j11, ext_mode=em)
                if ov2 or np.any((P < -(1 << 18)) | (P >= (1 << 18))):
                    continue
                U = 2 * P + h[(P >> 7) + 2048]
                if np.any((U < -(1 << 19)) | (U >= (1 << 19)) | ((U ^ P) < 0)):
                    continue
                eU = U[sl16].astype(np.float64) - U_ex[sl16]
                ew = eU * (257.0 / d_arr[sl16].astype(np.float64))
                cands.append((float(ew.max() - ew.min()), float(eU.max() - eU.min()), dname, j10, j11, em, float(eU.min()), float(eU.max())))

cands.sort(key=lambda r: r[0])
print(f"Found {len(cands)} zero-wrap DIV2_dm1 configs in {time.time()-t0:.1f}s! Top 12 by weighted span:", flush=True)
for r in cands[:12]:
    print(f"  spw={r[0]:5.2f} sp={r[1]:5.2f} [{r[6]:+6.2f},{r[7]:+6.2f}] | {r[2]:8s} j10={r[3]:3s} j11={r[4]:4s} ext={r[5]:8s}", flush=True)

print("\n=== Step 2: Exact 3.13M LP on Top 6 DIV2_dm1 Configs (x >= 16) ===", flush=True)
for r in cands[:6]:
    _, _, dname, j10, j11, em, _, _ = r
    V9, z10, Phi = (V9_s, z10_s, Phi_s) if dname == "K5F6_s" else (V9_1, z10_1, Phi_1)
    P, _ = div2_tail_10_18(qi, V9, z10, Phi, mu=11, j10=j10, j11=j11, ext_mode=em)
    U = 2 * P + h[(P >> 7) + 2048]
    m16, wx16 = check_lp_fast(U, start_ix=15, use_clean=False)
    print(f"  dm1 {dname:8s} j10={j10:3s} j11={j11:4s} ext={em:8s} | R33(x>=16)={m16:+12,d} (wx={wx16:7d})", flush=True)

print("\n=== Step 3: Exact ALL-3.13M Check for K5F6_s + {m16, m17} CODE perms & K5F6 dc=16 ===", flush=True)
# Check dc=16 first!
for cm in ("s", "1ms"):
    D16 = div1_k5f6(qi, dri, cm=cm, bu=0, dc=16)
    V9, z10, Phi = div2_prefix_1_9(qi, D16 ^ cx)
    for mu_lbl, mu in [("skip", 18), ("m17", 17)]:
        P, ov2 = div2_tail_10_18(qi, V9, z10, Phi, mu=mu)
        if ov2: continue
        U = 2 * P + h[(P >> 7) + 2048]
        m4, wx4 = check_lp_fast(U, start_ix=3, use_clean=False)
        print(f"  K5F6_{cm:3s} dc=16 + {mu_lbl:4s} | R33(x>=4)={m4:+12,d} (wx={wx4:7d})", flush=True)

# Check K5F6_s dc=17 + m16 across ALL 6 CODE perms & clean_obs vs skip_obs on ALL 3.13M!
for code in [(0, 1, 2), (0, 1, 3), (0, 2, 1), (0, 2, 3), (0, 3, 1), (0, 3, 2)]:
    cx_c = np.array(code, dtype=np.int64)[np.maximum(0, kr - 7)]
    D_255 = (D_s[:255] ^ cx_c[:255])
    if len(set(zip(D_255.tolist(), qi[:255].tolist()))) != 255:
        continue
    V9c, z10c, Phic = div2_prefix_1_9(qi, D_s ^ cx_c)
    P, ov2 = div2_tail_10_18(qi, V9c, z10c, Phic, mu=16)
    if ov2: continue
    U = 2 * P + h[(P >> 7) + 2048]
    for use_cl in (False, True):
        m4, wx4 = check_lp_fast(U, start_ix=3, use_clean=use_cl)
        if m4 > 0 or code == (0, 1, 2):
            m_all = -1
            if m4 > 0:
                m_all, _ = check_lp_fast(U, start_ix=0, use_clean=use_cl)
            print(f"  K5F6_s + m16 CODE={code} clean={str(use_cl):5s} | R33(x>=4)={m4:+12,d} (wx={wx4:7d}) | all3.13M={m_all:+12,d}", flush=True)

print(f"\nDone in {time.time() - t0:.1f}s!", flush=True)
