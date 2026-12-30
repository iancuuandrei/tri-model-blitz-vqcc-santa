# SPDX-License-Identifier: Apache-2.0
"""15s deep-dive on PURE L=8 (B=12, C in [0, 16]) for f5_aall_f22 (rel=+48.13M!!):
  1. Diagnose WHY f22_f_ex_ub+4 (rel=+48.13M!) failed TAP with -6.77M!
  2. Test ALL L=8 cubic variants (f_ex + shift, sq + exact_c3 + shift, sq + 4q_L8, sq + 8q_L8, sq + quad_L8)!
  3. Test alternative base parities `old` (e.g. (p>>8)&1, (p>>7)&1, (p>>6)&1, (p>>9)&1, 0, 1) —
     REMEMBER: `old` is just the default bit before 0-T CNOT taps, and `old` doesn't need to be `(p>>L)&1`
     if `taps` XORs linear bits of P/U! Wait: `body_inputs` ALREADY includes P[0..19], so ANY linear
     combination of P bits is in `body_inputs`! Why did `TAP_FAIL` happen at `-6.77M`?! Print exact failing points!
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
from verify_full_domain_taps import check_backend_scale, batches, BASE_CFG

ref = np.load(ARCH / "council58/base.npy", mmap_mode="r")
db = np.load(HERE / "p_f5_aall_f22.npy", mmap_mode="r")
p = db["p"].astype(np.int64); q = db["q"].astype(np.int64); k = db["k"].astype(np.int64)
L = 8; B = 12; half_n = 1 << 11; so = 11
tg = np.arange(-half_n, half_n, dtype=np.int64)
Zg = z_bits(tg, B)
sq_g, _, _ = folded_square_trunc(Zg, B, so, 16, keep_half=True)
tf = (2.0 * tg + 1.0) * (2.0 ** (L - 27))
f_ex = (1 << 27) * (tf**2 / (1.0 - tf))
c3_ex = (1 << 27) * (tf**3 / (1.0 - tf))

def eval_fe(label, fe):
    fe = fe.copy()
    t_idx = (p >> L) + half_n
    # Cap top bins so 2*p + fe <= 2^20 - 2 (same as c3_cap=60!)
    pmax_b = np.full(1 << B, -(1 << 30), dtype=np.int64)
    np.maximum.at(pmax_b, t_idx, p)
    cap_b = (((1 << 20) - 2) - 2 * pmax_b) & ~1
    fe = np.minimum(fe, cap_b)
    u_even = 2 * p + fe[t_idx]
    ovf = int(np.sum((u_even < -(1 << 20)) | (u_even > (1 << 20) - 2)))
    if ovf > 0:
        print(f"  [OVF] {label:32s} ovf={ovf}", flush=True)
        return
    w0 = np.empty(N, np.int64); w1 = np.empty(N, np.int64)
    for sl in batches():
        qs = q[sl]; ks = k[sl]; us = u_even[sl]
        y0, _ = E.main_m(qs, us, 6); w0[sl] = T.obs_standard(y0, ks)
        y1, _ = E.main_m(qs, us | 1, 6); w1[sl] = T.obs_standard(y1, ks)
    e0 = ((w0.astype(np.uint64) << 28) - ref["ref"]).view(np.int64)
    e1 = ((w1.astype(np.uint64) << 28) - ref["ref"]).view(np.int64)
    sol, both = round_lp_fit([w0, w1], [e0, e1], ref["tol"], BASE_CFG, allow=True, mask=0)
    m_rel = int(sol["margin"])
    mins = both.min(0)
    n_mand0 = int(np.sum(mins < 0))
    if m_rel <= 0:
        print(f"  [REL_FAIL] {label:32s} | rel={m_rel/1e6:+.2f}M | mand(<0)={n_mand0}", flush=True)
        return
    old = (p >> L) & 1
    lim = int(both.max(0).min())
    ix = np.flatnonzero(mins < lim)
    order_all = np.argsort(mins[ix])
    if len(order_all) > 4000:
        ix = ix[order_all[:4000]]; order = np.arange(len(ix))
    else:
        order = order_all
    keys, A_mat = body_inputs(db[ix], u_even[ix])
    target = both[:, ix].argmax(0) ^ old[ix]
    # Check feasibility of mand(<0) specifically!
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
    w_fin = np.where(decision, w1, w0)
    final_fit = lp(w_fin, sol, ref, 0)
    m_fin = final_fit.get("margin", -1)
    H_r = (fe >> 1)[t_idx]; C_r = ((p & 255) + H_r) >> 8
    if m_fin > 0 and final_fit.get("failures", 1) == 0:
        ph = float(final_fit["phase"])
        y255, r255 = E.main_m(q[:255], u_even[:255] | decision[:255], 6)
        sc_rank, _ = check_backend_scale(q[:255], k[:255], y255, r255)
        print(f"  [PASS_L8!!] {label:32s} | rel={m_rel/1e6:+.2f}M fin={m_fin/1e6:+.2f}M | ph={ph:.3f}T | mand0={n_mand0:3d} lo_b={lo_b:3d} | H=[{int(H_r.min())},{int(H_r.max())}] C=[{int(C_r.min())},{int(C_r.max())}] sc={sc_rank}", flush=True)
    else:
        print(f"  [TAP_FAIL ] {label:32s} | rel={m_rel/1e6:+.2f}M fin={m_fin/1e6 if isinstance(m_fin,(int,float)) else -99:+.2f}M | mand0={n_mand0:3d} lo_b={lo_b:3d} lim_adj={lim_adj/1e6:+.2f}M", flush=True)

# Sweep fine fractional shifts of f_ex and sq_g + c3_ex!
print("=== f5_aall_f22 L=8: fine shifts of f_ex and sq + c3_ex ===", flush=True)
for sh in [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0]:
    fe = (np.rint(f_ex + sh).astype(np.int64)) & ~1
    eval_fe(f"f_ex_sh{sh:+.1f}", fe)
for sh in [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5]:
    fe = (sq_g + np.rint(c3_ex + sh).astype(np.int64)) & ~1
    eval_fe(f"sq_c3ex_sh{sh:+.1f}", fe)

# Also check simple hardware 4-quarter cubic with exact cubic slopes for f22 (fitted directly to c3_ex + 2.0!):
m_abs = np.where(tg >= 0, tg, -1 - tg)
sgn = np.where(tg >= 0, 1, -1)
q_idx = m_abs >> 9; rem = m_abs & 511
# True c3(Z) at quarter edges m=0,512,1024,1536,2048: c3 = 64*(m/2048)^3 = 0, 1, 8, 27, 64!
# Linear interp per quarter:
#   Q0 (0..512):    0 + 1*(rem/512)      (slope 1/512, b=0)
#   Q1 (512..1024): 1 + 7*(rem/512)      (slope 7/512, b=1)
#   Q2 (1024..1536):8 + 19*(rem/512)     (slope 19/512, b=8)
#   Q3 (1536..2048):27 + 37*(rem/512)    (slope 37/512, b=27)
# Compare against 8-octant linear interp (m/256):
#   O0..O7 edges: 0, 0.125, 1, 3.375, 8, 15.625, 27, 42.875, 64!
o_idx = m_abs >> 8; o_rem = m_abs & 255
o_b = np.array([0, 0, 1, 3, 8, 16, 27, 43], dtype=np.int64)
o_a = np.array([0, 1, 2, 5, 8, 11, 16, 21], dtype=np.int64)
c3_8q = sgn * (o_b[o_idx] + ((o_a[o_idx] * o_rem + 128) >> 8))
# Also include t^4 = 0.5*(m/2048)^4 (~1 in O7!) -> 0 for O0..O6, 1 for O7!
c3_8q_t4 = c3_8q + (o_idx == 7).astype(np.int64)
for sh in [1, 2, 3]:
    eval_fe(f"sq_c3_8q_sh{sh:+d}", (sq_g + c3_8q + sh) & ~1)
    eval_fe(f"sq_c3_8q_t4_sh{sh:+d}", (sq_g + c3_8q_t4 + sh) & ~1)
