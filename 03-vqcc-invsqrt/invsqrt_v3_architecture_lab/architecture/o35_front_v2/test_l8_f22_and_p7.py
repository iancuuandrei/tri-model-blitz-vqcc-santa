# SPDX-License-Identifier: Apache-2.0
"""Fast 20s test of PURE L=8 (B=12, C in [0, 16]) on f5_aall_f22 and f5_aall with FULL round_lp + physical CNOT taps!
Tests:
  1. f5_aall_f22 with exact f_ex + ub (ub in {0, +1, +2})
  2. f5_aall_f22 with 8q_odd_LP, 4q_odd_LP, and hardware 2-AND/3-AND cubics (including binom7 & custom 4q/8q!)
  3. f5_aall (F2=1, 763.75 T!) with exact f_ex + ub (testing if round_lp rescues the -0.359 U frozen-delta slack!)
  4. f5_aall (F2=1, 763.75 T!) with 1-AND p7 term (sgn * m10 * p7 -> +2*sgn*m10*p7 in U, checking exact bijectivity!)
"""
from __future__ import annotations
import os
for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
import sys, time, warnings
from pathlib import Path
import numpy as np
from scipy.optimize import linprog

warnings.filterwarnings("ignore", message="Unrecognized options detected:")

HERE = Path(__file__).resolve().parent
ARCH = HERE.parent
for _p in (ARCH/"council58", ARCH/"council58/engine", ARCH/"council58/engine/vendor",
           ARCH/"neon58_short", ARCH/"o35_curve", HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import explore_short as E, test_centered as T
from short_parity import lp, apply, N
from round_lp import fit as round_lp_fit, analyze
from short_body import inputs as body_inputs
from screen_v2 import z_bits, folded_square_trunc
from verify_full_domain_taps import eval_cubic_unclamped, check_backend_scale, batches, BASE_CFG

ref = np.load(ARCH / "council58/base.npy", mmap_mode="r")
L = 8; B = 12; half_n = 1 << 11; so = 11
tg = np.arange(-half_n, half_n, dtype=np.int64)
Zg = z_bits(tg, B)
sq_g, _, _ = folded_square_trunc(Zg, B, so, 16, keep_half=True)
tf = (2.0 * tg + 1.0) * (2.0 ** (L - 27))
f_ex = (1 << 27) * (tf**2 / (1.0 - tf))
c3_ex = np.rint((1 << 27) * (tf**3 / (1.0 - tf))).astype(np.int64)


def run_l8_test(label, db_arr, fe_table, p7_delta=None):
    t0 = time.time()
    p = db_arr["p"].astype(np.int64); q = db_arr["q"].astype(np.int64); k = db_arr["k"].astype(np.int64)
    t_all = (p >> L) + half_n
    fe_in = fe_table[t_all].copy()
    if p7_delta is not None:
        fe_in += p7_delta(p)
    # Check overflow and cap top bins if needed
    u_raw = 2 * p + fe_in
    ovf_hi = u_raw > ((1 << 20) - 2)
    if np.any(ovf_hi):
        fe_in = np.where(ovf_hi, (((1 << 20) - 2) - 2 * p) & ~1, fe_in)
        u_raw = 2 * p + fe_in
    ovf = int(np.sum((u_raw < -(1 << 20)) | (u_raw > (1 << 20) - 2)))
    old = (p >> L) & 1
    H_real = fe_in >> 1
    C_real = ((p & ((1 << L) - 1)) + H_real) >> L
    w0 = np.empty(N, np.int64); w1 = np.empty(N, np.int64)
    for sl in batches():
        qs = q[sl]; ks = k[sl]; us = u_raw[sl]
        y0, _ = E.main_m(qs, us, 6); w0[sl] = T.obs_standard(y0, ks)
        y1, _ = E.main_m(qs, us | 1, 6); w1[sl] = T.obs_standard(y1, ks)
    e0 = ((w0.astype(np.uint64) << 28) - ref["ref"]).view(np.int64)
    e1 = ((w1.astype(np.uint64) << 28) - ref["ref"]).view(np.int64)
    sol, both = round_lp_fit([w0, w1], [e0, e1], ref["tol"], BASE_CFG, allow=True, mask=0)
    m_rel = int(sol["margin"])
    if m_rel <= 0:
        print(f"  [REL_FAIL] {label:36s} | ovf={ovf} H=[{int(H_real.min())},{int(H_real.max())}] C=[{int(C_real.min())},{int(C_real.max())}] | rel={m_rel:+12,d} ({time.time()-t0:.1f}s)", flush=True)
        return
    mins = both.min(0); lim = int(both.max(0).min())
    ix = np.flatnonzero(mins < lim)
    order_all = np.argsort(mins[ix])
    if len(order_all) > 4000:
        ix = ix[order_all[:4000]]; order = np.arange(len(ix))
    else:
        order = order_all
    keys, A_mat = body_inputs(db_arr[ix], u_raw[ix])
    target = both[:, ix].argmax(0) ^ old[ix]
    lo_b = 0; hi_b = len(order) + 1
    while hi_b - lo_b > 1:
        mid = (lo_b + hi_b) // 2
        if analyze(A_mat[order[:mid]], target[order[:mid]])[1] is not None: lo_b = mid
        else: hi_b = mid
    lim_adj = int(mins[ix[order[lo_b]]]) if lo_b < len(order) else lim
    t0_sub = order[mins[ix[order]] < lim_adj]
    rank, s_mask, null = analyze(A_mat[t0_sub], target[t0_sub])
    for nv in sorted(null, key=lambda z: z.bit_count()):
        if (s_mask ^ nv).bit_count() < s_mask.bit_count(): s_mask ^= nv
    used_idx = [i for i in range(len(keys)) if (s_mask >> i) & 1]
    decision = old.copy()
    if used_idx:
        for sl in batches():
            _, A1 = body_inputs(db_arr[sl], u_raw[sl])
            decision[sl] ^= np.bitwise_xor.reduce(A1[:, used_idx], 1)
    w_fin = np.where(decision, w1, w0)
    final_fit = lp(w_fin, sol, ref, 0)
    m_fin = final_fit.get("margin", -1)
    if m_fin > 0 and final_fit.get("failures", 1) == 0:
        ph = float(final_fit["phase"])
        y255, r255 = E.main_m(q[:255], u_raw[:255] | decision[:255], 6)
        sc_rank, _ = check_backend_scale(q[:255], k[:255], y255, r255)
        # Check exact bijectivity of P -> u_raw (on ALL 2^20 possible P values!)
        p_all20 = np.arange(-(1 << 19), 1 << 19, dtype=np.int64)
        fe_all20 = fe_table[(p_all20 >> L) + half_n].copy()
        if p7_delta is not None:
            fe_all20 += p7_delta(p_all20)
        u_all20 = 2 * p_all20 + fe_all20
        u_sorted = np.sort(u_all20)
        bij = bool(np.all(u_sorted[1:] > u_sorted[:-1]))
        # Also check strict monotonicity in P:
        mono = bool(np.all(u_all20[1:] > u_all20[:-1]))
        print(f"  [PASS_L8!] {label:36s} | H=[{int(H_real.min())},{int(H_real.max())}] C=[{int(C_real.min())},{int(C_real.max())}] | rel={m_rel/1e6:+.2f}M fin={m_fin/1e6:+.2f}M | ph={ph:.3f} T | bij={bij} mono={mono} sc={sc_rank} ({time.time()-t0:.1f}s)", flush=True)
    else:
        print(f"  [TAP_FAIL] {label:36s} | rel={m_rel/1e6:+.2f}M fin={final_fit.get('negative_screen', m_fin)} ({time.time()-t0:.1f}s)", flush=True)


# Load DBs
db_aall = np.load(HERE / "p_f5_aall_d2base.npy", mmap_mode="r")
db_f22  = np.load(HERE / "p_f5_aall_f22.npy", mmap_mode="r")

print("=== 1. PURE L=8 ON f5_aall_f22 (F2=2) ===", flush=True)
for ub in (2, 3, 4, 5):
    fe_ex = (np.rint(f_ex).astype(np.int64) + ub) & ~1
    run_l8_test(f"f22_f_ex_ub{ub:+d}", db_f22, fe_ex)
c3_4q = np.minimum(eval_cubic_unclamped(Zg, "4q_2and"), 60)
for ub in (3, 4, 5):
    fe = (sq_g + c3_4q + ub) & ~1
    run_l8_test(f"f22_4q_2and_ub{ub:+d}", db_f22, fe)

print("\n=== 2. PURE L=8 ON f5_aall (F2=1, 763.75 T!) ===", flush=True)
for ub in (-1, 0, 1, 2):
    fe_ex = (np.rint(f_ex).astype(np.int64) + ub) & ~1
    run_l8_test(f"aall_f_ex_ub{ub:+d}", db_aall, fe_ex)

print("\n=== 3. L=8 + 1-AND p7 TERM ON f5_aall (F2=1, 763.75 T!) ===", flush=True)
# Exact p7 cross term: 2*t*(r - 127.5) ~ 2*t*128*(p7 - 0.5) = sgn * (|T8| >> 10) * (2*p7 - 1) -> even delta = 2*sgn*m10*(p7) or 2*sgn*m10*(p7-1)
# Notice: if we add +2*p7 when T8 >= 1024 and -2*(1-p7) when T8 < -1024 (OR +2*p7 for T8>=1024 and -2*p7 for T8<-1024):
# Check strict monotonicity!
# When T8 >= 1024: p7 jumps 0->1 at P = 256*T8+128 -> delta jumps 0 -> +2 (INCREASES U! strictly monotonic!)
# When T8 < -1024: p7 jumps 0->1 at P = 256*T8+128 -> if delta jumps 0 -> -2, U stays SAME (256->256+2-2 = collision!).
# WAIT! So for T8 < -1024, delta = -2*p7 collides at r=127->128 (2*127 + 0 = 254, 2*128 - 2 = 254)!
# UNLESS we check if it's even needed OR use +2*(p7) only? Wait: for T8 < -1024, 2*t < 0, so f(256*T8 + r) DECREASES with r!
# At r=127->128, exact U = 2*P + f(P) increases by 2 - 0.013*2 = +1.974, NOT 0!
# Wait: U(r=127) = 2*127 + H0 = 254 + H0, U(r=128) = 2*128 + H0 - 2 = 254 + H0 -> EXACT COLLISION on U_even!
# That's why earlier `inj` was False for 2*sgn*m10*(2*p7-1)!
# Wait: what if the p7 step is +2 on T8 >= 512 (ONLY positive T8, ZERO negative collision!)? Check!
def p7_pos_only(p):
    T8 = p >> 8
    p7 = (p >> 7) & 1
    return np.where(T8 >= 1024, 2 * p7, 0)

def p7_pos_512(p):
    T8 = p >> 8
    p7 = (p >> 7) & 1
    return np.where(T8 >= 512, 2 * p7, 0)

c3_4q = np.minimum(eval_cubic_unclamped(Zg, "4q_2and"), 60)
for nm, fn in [("p7_ge1024", p7_pos_only), ("p7_ge512", p7_pos_512)]:
    for ub in (-1, 0, 1):
        run_l8_test(f"aall_4q2and_{nm}_ub{ub:+d}", db_aall, (sq_g + c3_4q + ub) & ~1, p7_delta=fn)
        run_l8_test(f"aall_fex_{nm}_ub{ub:+d}", db_aall, (np.rint(f_ex).astype(np.int64) + ub) & ~1, p7_delta=fn)
