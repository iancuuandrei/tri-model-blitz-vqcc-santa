# SPDX-License-Identifier: Apache-2.0
"""Self-contained 25s check:
  1. Exact ANF & symplectic rank of (rm5_post8, rm4_post8) for restore_bundle (-1 T check!)
  2. Exact 3.13M R33 of K5_F6_{s,1ms} dc=15 + DIV2_{skip, m17, m16}!
"""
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

t0 = time.time()

# 1. Symplectic rank of rm4_post8 after 1 cubic!
def maj(a, b, c): return (a & b) ^ (a & c) ^ (b & c)
names = ["s2", "s3", "s4", "s5", "s6", "s7", "s8"]
tt4_q = []
for m in range(128):
    s = {i + 2: (m >> i) & 1 for i in range(7)}
    b = {i: 1 ^ s[i] for i in range(2, 6)}
    rm5_p7 = s[4] ^ s[6]
    rm4_p7 = s[3] ^ s[4] ^ s[5] ^ s[6] ^ ((s[4] ^ s[5]) & (s[6] ^ s[7]))
    c1_8 = 1 ^ s[4] ^ ((s[4] ^ s[5]) & (s[7] ^ s[8]))
    c2_8 = maj(rm5_p7 ^ (1 ^ s[8]), b[3], c1_8)
    rm4_p8 = rm4_p7 ^ b[2] ^ c2_8
    ccz = (s[4] ^ s[5]) & (s[7] ^ s[8]) & (s[3] ^ s[4] ^ s[6] ^ s[7])
    tt4_q.append(rm4_p8 ^ ccz)
aq = np.array(tt4_q, dtype=np.int64)
for i in range(7):
    st = 1 << i
    for j in range(0, 128, st * 2):
        aq[j + st : j + 2 * st] ^= aq[j : j + st]
tq = ["1" if m == 0 else "*".join(names[i] for i in range(7) if (m >> i) & 1) for m in range(128) if aq[m]]
M_sym = np.zeros((6, 6), dtype=np.int64)
for t in tq:
    if "*" in t:
        u, v = t.split("*"); iu, iv = int(u[1]) - 3, int(v[1]) - 3
        M_sym[iu, iv] ^= 1; M_sym[iv, iu] ^= 1
A = M_sym.copy(); r = 0
for col in range(6):
    piv = [i for i in range(r, 6) if A[i, col]]
    if not piv: continue
    A[[r, piv[0]]] = A[[piv[0], r]]
    for i in range(6):
        if i != r and A[i, col]: A[i] ^= A[r]
    r += 1
print(f"=== 1. rm4_post8 quad remainder ({len(tq)} terms): {tq}")
print(f"  Symplectic rank = {r // 2} => quad needs {r // 2} ANDs + 1 cubic = {r//2 + 1} ANDs (plus 1 for p = rm5_post8 => {r//2 + 2} vs current 3)", flush=True)

# 2. Exact 3.13M LP for K5_F6_{s,1ms} dc=15 + DIV2_{skip, m17, m16}!
import screen_phase1_3m as S
from exact_lp_3m import solve_lp_3m_exact
import endpoint_opt

x, kr, qi, dri, target, tol = S.load_domain_and_ref()
off = S.offset(x).astype(np.uint64) << 61
cx = np.array([0, 1, 2], dtype=np.int64)[np.maximum(0, kr - 7)]
h = S.correction()


def div1_dc15(Q, delta, cm="s"):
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
    cur_F1 = F1
    for j in range(K + 1, 18):
        if j == 16:
            U = U >> 1; cur_F1 = 5
        t = 5 - K - j
        if t >= -cur_F1: T = D_int << (t + cur_F1); cin = 0
        elif t == -cur_F1 - 1: T = D_int >> 1; cin = (1 - s[j]) if cm == "1ms" else s[j]
        else: sh = (-cur_F1) - t; T = D_int >> sh; cin = (D_int >> (sh - 1)) & 1
        U = S.M._wrap(U - (1 - 2 * s[j]) * (T + cin), 15 - j + cur_F1)
        s[j + 1] = (U < 0).astype(np.int64)
    D = (1 - s[1]) << 17
    for j in range(2, 19): D = D + (s[j] << (18 - j))
    return S.M._wrap(D, 18)


def div2_mu(Q, D_in, mu=17):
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


print("\n=== 2. Exact 3.13M LP: K5_F6_{s,1ms} dc=15 + DIV2_{m17, m16} ===", flush=True)
for cm in ("s", "1ms"):
    D15 = div1_dc15(qi, dri, cm=cm)
    for mu_lbl, mu in [("m17", 17), ("m16", 16)]:
        P = div2_mu(qi, D15 ^ cx, mu=mu)
        U = 2 * P + h[(P >> 7) + 2048]
        m4, wx4 = check_lp(U, start_ix=3)
        m_all = -1
        if m4 > 0:
            m_all, _ = check_lp(U, start_ix=0)
        print(f"  K5F6_{cm:3s} dc=15 + {mu_lbl:4s} | R33(x>=4)={m4:+12,d} (wx={wx4:7d}) | all3.13M={m_all:+12,d}", flush=True)
print(f"Done in {time.time()-t0:.1f}s!", flush=True)
