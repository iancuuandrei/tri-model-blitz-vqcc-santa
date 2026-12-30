# SPDX-License-Identifier: Apache-2.0
"""Verify EVEN-U (ZERO col -1 cubic bits!!) algebraic cubics on all 3,133,452 j6_1 inputs:
  - 4qP_2and_nocap62 (already on disk for L6h6 BUD=148.44 T; check L6h5, L7h5, ub=+1!)
  - oct8_even11..13 (11-12 AND EVEN-U cubics: base_P + q3*R3 + q2*(2m4+m5+m6) + k2*m4 + ...)"""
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
H3 = 4*m1 + 2*m2 + m3; R3 = 4*m4+2*m5+m6; R2 = 2*m4+m5
q3 = m1 & m2; q2 = m1 ^ q3; q1 = m2 ^ q3; k2 = m3 & (m1 | m2)
p34 = m3 & m4; p35 = m3 & m5
qv = 2*m1 + m2

# 1. Exact on-disk 4qP_2and_nocap62 (mag_P in 0..31 -> mag_U = 2*mag_P in 0..62):
magP_4qP = np.where(qv == 0, 0,
           np.where(qv == 1, 1 + m3 + p34 + p35,
           np.where(qv == 2, 4 + 4*m3 + 2*m4 + m5 + m6 + p34,
                             14 + 8*m3 + 4*m4 + 2*m5 + m6 + p34 + p35)))
# Check 4qP_2and exact max_err vs 32*u^3:
u128 = (2.0 * idx + 1.0) / 256.0
tgt32 = 32.0 * (u128 ** 3)

# 2. Construct optimal oct8_evenP (mag_P in 0..31, ZERO m7, ZERO col -1!):
#    Look at 32*u^3 on H = 0..7:
#      H=0: 0..0.06   -> 0
#      H=1: 0.06..0.5 -> 0
#      H=2: 0.5..1.7  -> 1
#      H=3: 1.7..4.0  -> 2 + m4 + m5? (1.7..4.0 -> 2 + m4 + (m4&m5) or 2 + R2/2!)
#      H=4: 4.0..7.8  -> 4 + 2*m4 + m5 + m6? (4..7.8 -> 4 + R2 + ... -> 4+2m4+m5 is 4..7, err 0.8!)
#      H=5: 7.8..13.5 -> 8 + 2*m4 + m5 + m4 + (m5&m6)? slope = 5.7/16 -> 8 + 3*m4 + 2*m5 + m6?
#      H=6: 13.5..21.4-> 14 + 4*m4 + 2*m5 + m6 (14..21, err 0.5!)
#      H=7: 21.4..32.0-> 22 + 4*m4 + 2*m5 + m6 + 2*m4 + m5 (22..32 -> cap at 31: 21+4m4+2m5+m6 + 2m4+m5 = 21..31!!)
#    CHECK `oct8_even11`: base_P=[0,0,1,2,4,8,14,21] + q3*R3 + q2*(2*m4+m5) + k2*(2*m4+m5)!!
#    Wait: on H=5: 8 + 2*m4+m5 + 2*m4+m5 = 8 + 4*m4 + 2*m5 (8..14, exact to 0.5!!)
#          on H=7: 21 + 4*m4+2*m5+m6 + 2*m4+m5 = 21 + 6*m4 + 3*m5 + m6 (21..31, exact to 0.6!!)
#          on H=3: 2 + 2*m4+m5 (2..5, at R=15: 5 vs 4 -> err 1.0! Or base[3]=1 -> 1..4 -> at R=0: 1 vs 1.7, err 0.7!!)
#    WAIT A SECOND!! STOP EVERYTHING!! CHECK THAT FORMULA!!
#      magP_oct11 = [0, 0, 1, 2, 4, 8, 14, 21][H3] + q3*R3 + q2*R2 + k2*R2  (OR base[3]=1 -> err <= 0.8 in P = 1.6 in U!!)
#      COUNT THE ANDs!!
#        - H3: p12, p13, p23, p123 (4)
#        - q3*R3 + q2*R2 = 4*(q3&m4) + 2*((m1&m4)^(q3&(m4^m5))) + ((m1&m5)^(q3&(m5^m6)))  (ONLY 5 ANDs!!)
#        - k2*R2 = 2*(k2&m4) + (k2&m5)  (ONLY 2 ANDs!!)
#        TOTAL = ONLY **11 ANDs**!! ZERO COL -1 BITS!! ZERO m7!! MAX = 31 (62 in U -> ZERO CAP!!)!!
magP_oct11a = np.array([0, 0, 1, 2, 4, 8, 14, 21])[H3] + q3 * R3 + q2 * R2 + k2 * R2
magP_oct11b = np.array([0, 0, 1, 1, 4, 8, 14, 21])[H3] + q3 * R3 + q2 * R2 + k2 * R2
# Check `oct8_even11c`: drop m4 on H=3 (use p13 = H5,7 for 2*m4+m5, and e3 for m4 only -> base=[0,0,1,2,4,8,14,22]):
#   Wait: `p13 * R2 + e3 * m4` = `(p13 & m4)` (2) + `(p13 & m5)` (1) + `(e3 & m4)` (1) -> STILL 11 ANDs,
#   and on H=3: 2 + m4 = 2..3 (err 0.9), H=5: 8 + 4m4 + 2m5 = 8..14, H=7: 21 + 6m4 + 3m5 + m6 = 21..31!
magP_oct11c = np.array([0, 0, 1, 2, 4, 8, 14, 21])[H3] + q3 * R3 + q2 * R2 + (m1 & m3) * R2 + (m2 & m3 & (1 - m1)) * m4
# Also check `oct8_even10_p13`: ONLY `p13 * R2` (NO e3*m4 at all -> 10 ANDs!!):
magP_oct10_p13 = np.array([0, 0, 1, 3, 4, 8, 14, 21])[H3] + q3 * R3 + q2 * R2 + (m1 & m3) * R2
# Also check `oct8_even12_cap30` (max=30 -> 60 in U -> ZERO CAP EVEN AT ub=+1!!):
magP_oct11_cap30 = np.minimum(magP_oct11c, 30)

for nm, mp in [("4qP_2and", magP_4qP), ("oct11a", magP_oct11a), ("oct11b", magP_oct11b),
               ("oct11c", magP_oct11c), ("oct10_p13", magP_oct10_p13)]:
    print(f"  {nm:12s}: max_P={mp.max()} (U={2*mp.max()}), max_err_U={2*np.max(np.abs(mp - tgt32)):.2f}", flush=True)

OUTER_ARITH = 761.75 + 500.50; TARGET_58K = 58000.0 / 35.0

def test_one(L, nh, name, n_ands, magP, ub=-1):
    t0 = time.perf_counter()
    B = 20 - L; half_n = 1 << (B - 1)
    tg = np.arange(-half_n, half_n, dtype=np.int64)
    Zg = z_bits(tg, B)
    z1 = Zg[1]; sgn = 1 - 2 * z1
    m_arr = [None] + [1 - (z1 ^ Zg[k_i + 1]) for k_i in range(1, 9)]
    M_bin = sum(m_arr[k_i] << (7 - k_i) for k_i in range(1, 8))
    sq, _, _, _ = folded_square_partial_h(Zg, B, 27 - 2 * L, nh, max_i=7)
    c3 = 2 * sgn * magP[M_bin]
    f_even = (sq + c3 + ub) & ~1
    H_arr = f_even >> 1
    old = (p >> L) & 1
    u_even = 2 * p + f_even[(p >> L) + half_n]
    u_act = u_even | old
    if int(u_act.min()) < -(1 << 20) or int(u_act.max()) >= (1 << 20):
        print(f"  OVF  | L{L}h{nh} {name:14s} ub={ub:+d} | U=[{int(u_act.min())},{int(u_act.max())}]", flush=True)
        return None
    w0 = np.empty(N, np.int64); w1 = np.empty(N, np.int64)
    for sl in batches():
        qs = q[sl]; ks = k[sl]; us = u_even[sl]
        y0, _ = E.main_m(qs, us, 6); w0[sl] = T.obs_standard(y0, ks)
        y1, _ = E.main_m(qs, us | 1, 6); w1[sl] = T.obs_standard(y1, ks)
    er = [((w.astype(np.uint64) << 28) - ref["ref"]).view(np.int64) for w in (w0, w1)]
    sol_rel, both = fit([w0, w1], er, tol, BASE_CFG, allow=True, mask=0)
    m_rel = int(sol_rel["margin"])
    if m_rel <= 0:
        print(f"  FAIL | L{L}h{nh} {name:14s} ub={ub:+d} | rel={m_rel:,}", flush=True)
        return None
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
    dt = time.perf_counter() - t0
    if m_fin <= 0 or final_fit.get("failures", 1) != 0:
        print(f"  TFAIL| L{L}h{nh} {name:14s} ub={ub:+d} | rel={m_rel:,} fin={m_fin} ({dt:.1f}s)", flush=True)
        return None
    u255 = u_even[:255] | decision[:255]
    y255, r255 = E.main_m(q[:255], u255, 6)
    sc_rank, sc_lo_ok = check_backend_scale(q[:255], k[:255], y255, r255)
    ph = float(final_fit["phase"])
    bud = TARGET_58K - OUTER_ARITH - ph
    Hu = H_arr[(p >> L) + half_n]
    print(f"  PASS | L{L}h{nh} {name:14s} ub={ub:+d} | ANDs={n_ands:2d} | M={m_fin:10d} | ph={ph:7.3f} | BUD={bud:7.3f} T | rk={sc_rank}({sc_lo_ok}) | H=[{int(Hu.min())},{int(Hu.max())}] ({dt:.1f}s)", flush=True)
    return dict(L=L, nh=nh, name=name, n_ands=n_ands, ub=ub, margin=int(m_fin), phase=ph, bud=bud,
                sc_rank=sc_rank, sc_lo_ok=bool(sc_lo_ok), H_min=int(Hu.min()), H_max=int(Hu.max()))

res = []
for args in [
    (6, 6, "oct11a",    11, magP_oct11a, -1),
    (6, 6, "oct11b",    11, magP_oct11b, -1),
    (6, 6, "oct11c",    11, magP_oct11c, -1),
    (6, 6, "oct10_p13", 10, magP_oct10_p13, -1),
    (6, 5, "oct11b",    11, magP_oct11b, -1),
    (6, 5, "oct11c",    11, magP_oct11c, -1),
    (6, 5, "4qP_2and",  14, magP_4qP, -1),
    (7, 5, "oct11b",    11, magP_oct11b, -1),
    (7, 5, "oct11c",    11, magP_oct11c, -1),
    (7, 5, "4qP_2and",  14, magP_4qP, -1),
]:
    r = test_one(*args)
    if r: res.append(r)
(HERE / "_verify_evenU_pareto.json").write_text(json.dumps(res, indent=2))
print("DONE!", flush=True)
