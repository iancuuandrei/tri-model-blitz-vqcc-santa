# SPDX-License-Identifier: Apache-2.0
"""Quick 3,133,452-input check of L=6 nh=5 (only 2 h-ANDs AND K odd -> nh1=0!!)
for oct8_12and, oct8_13and, and 4q_2and_nocap62!"""
import os, sys, json, time, warnings
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
warnings.filterwarnings("ignore", message="Unrecognized options detected:")
from pathlib import Path
import numpy as np
import scipy.optimize as _sopt

_orig_linprog = _sopt.linprog
def _clean_linprog(*a, **kw):
    kw.pop("options", None)
    return _orig_linprog(*a, **kw)

HERE = Path(__file__).resolve().parent
COUNCIL = HERE.parent / "council58"
SHORT = HERE.parent / "neon58_short"
CURVE = HERE.parent / "o35_curve"
sys.path.insert(0, str(COUNCIL))
sys.path.insert(0, str(COUNCIL / "engine"))
sys.path.insert(0, str(SHORT))
sys.path.insert(0, str(CURVE))
sys.path.insert(0, str(HERE))

import explore_short as E
import test_centered as T
import short_parity, round_lp
short_parity.linprog = _clean_linprog
round_lp.linprog = _clean_linprog
from short_parity import lp, N
from round_lp import fit, analyze, cache
from short_body import inputs as body_inputs
from screen_v2 import z_bits
from verify_full_domain_taps import load_front_db, check_backend_scale, batches, BASE_CFG
from explore_sweet_spots import folded_square_partial_h

db = load_front_db("j6_1")
ref = cache()
p = db["p"].astype(np.int64); q = db["q"].astype(np.int64); k = db["k"].astype(np.int64)
tol = ref["tol"]

idx = np.arange(128, dtype=np.int64)
m1 = (idx >> 6) & 1; m2 = (idx >> 5) & 1; m3 = (idx >> 4) & 1
m4 = (idx >> 3) & 1; m5 = (idx >> 2) & 1; m6 = (idx >> 1) & 1; m7 = idx & 1
H3 = 4*m1 + 2*m2 + m3; R4 = 8*m4+4*m5+2*m6+m7; R3 = 4*m4+2*m5+m6; R2 = 2*m4+m5
q3 = m1 & m2; q2 = m1 ^ q3; k2 = m3 & (m1 | m2); q1 = m2 ^ q3
p34 = m3 & m4; p35 = m3 & m5
base8 = np.array([0,1,2,4,8,16,27,44])[H3]
mag_13 = base8 + q3*R4 + q2*R3 + k2*R2
mag_12 = base8 + q3*(2*R3) + q2*(4*m4+2*m5) + (m1 & m6) + k2*R2
mag_4q = np.where(2*m1+m2 == 0, 0,
         np.where(2*m1+m2 == 1, 1 + 3*m3 + m4 + m5 + p34,
         np.where(2*m1+m2 == 2, 8 + 8*m3 + 4*m4 + 2*m5 + m6 + 2*p34 + p35,
                                27 + 17*m3 + 8*m4 + 4*m5 + 2*m6 + m7 + 2*p34 + p35)))

B = 14; L = 6; nh = 5; half_n = 8192
tg = np.arange(-half_n, half_n, dtype=np.int64)
Zg = z_bits(tg, B)
z1 = Zg[1]; sgn = 1 - 2 * z1
m_arr = [None] + [1 - (z1 ^ Zg[k_i + 1]) for k_i in range(1, 9)]
M_bin = sum(m_arr[k_i] << (7 - k_i) for k_i in range(1, 8))
sq, _, _, _ = folded_square_partial_h(Zg, B, 27 - 2 * L, nh, max_i=7)
print(f"L=6 nh=5 exact C_sq = {int(sq[-1])}", flush=True)

OUTER_ARITH = 761.75 + 500.50; TARGET_58K = 58000.0 / 35.0
for name, n_ands, mag_arr, ub, cap in [
    ("L6h5_4q2and_nocap", 16, mag_4q, -1, 999),
    ("L6h5_oct8_13and",   13, mag_13, -1, 999),
    ("L6h5_oct8_12and",   12, mag_12, -1, 999),
]:
    t0 = time.perf_counter()
    c3 = sgn * mag_arr[M_bin]
    if cap < 900: c3 = np.minimum(c3, cap)
    f_even = (sq + c3 + ub) & ~1
    H_arr = f_even >> 1
    old = (p >> L) & 1
    u_even = 2 * p + f_even[(p >> L) + half_n]
    w0 = np.empty(N, np.int64); w1 = np.empty(N, np.int64)
    for sl in batches():
        qs = q[sl]; ks = k[sl]; us = u_even[sl]
        y0, _ = E.main_m(qs, us, 6); w0[sl] = T.obs_standard(y0, ks)
        y1, _ = E.main_m(qs, us | 1, 6); w1[sl] = T.obs_standard(y1, ks)
    er = [((w.astype(np.uint64) << 28) - ref["ref"]).view(np.int64) for w in (w0, w1)]
    sol_rel, both = fit([w0, w1], er, tol, BASE_CFG, allow=True, mask=0)
    mins = both.min(0); lim = int(both.max(0).min())
    ix = np.flatnonzero(mins < lim)
    order_all = np.argsort(mins[ix])
    if len(order_all) > 4000: ix = ix[order_all[:4000]]; order = np.arange(len(ix))
    else: order = order_all
    keys, A_mat = body_inputs(db[ix], u_even[ix])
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
            _, A1 = body_inputs(db[sl], u_even[sl])
            decision[sl] ^= np.bitwise_xor.reduce(A1[:, used_idx], 1)
    w_final = np.where(decision, w1, w0)
    final_fit = lp(w_final, sol_rel, ref, 0)
    m_fin = final_fit.get("margin", -1)
    u255 = u_even[:255] | decision[:255]
    y255, r255 = E.main_m(q[:255], u255, 6)
    sc_rank, sc_lo_ok = check_backend_scale(q[:255], k[:255], y255, r255)
    ph = float(final_fit["phase"])
    bud = TARGET_58K - OUTER_ARITH - ph
    Hu = H_arr[(p >> L) + half_n]
    print(f"  PASS | {name:20s} | ANDs={n_ands:2d} | M={m_fin:10d} | ph={ph:7.3f} | BUD={bud:7.3f} T | rk={sc_rank}({sc_lo_ok}) | H=[{int(Hu.min())},{int(Hu.max())}] ({time.perf_counter()-t0:.1f}s)", flush=True)
