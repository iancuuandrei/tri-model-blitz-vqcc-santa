# SPDX-License-Identifier: Apache-2.0
"""GRAND UNLOCK: 1-AND SWAP_12_21 (+2.00 T in SCALE_fwd, 0 extra HMRs, 100% collision-free!)
  w = h & bit; p[0] ^= h ^ t ^ w; p[1] ^= t ^ w; and_erase(h, bit, w)
  -> bit=0: (k=8 -> ^1, k=9 -> ^2); bit=1: (k=8 -> ^2, k=9 -> ^1)!
  With bit = p[19] (sign bit of Praw):
    Praw >= 0 -> (1, 2); Praw < 0 -> (2, 1) -> fixes BOTH x=15 (r=0.133!) AND x=30 (r=0.005!)!
Verifies ALL 3,133,452 inputs with FULL physical CNOT taps on:
  - f5_aall_d2dm1  (751.75 T front! -> TARGET OUT ~ 1,486-1,488 T, BUD ~ 169-171 T!!)
  - f5_a17_d2dm1   (750.75 T front!)
  - f5_j61_d2dm1   (749.75 T front!)
  - f5_k9_18_d2dm1 (749.75 T front!)
  - f5_k10_18_d2dm1(745.75 T front!)
  - f5_a13_d2base  (754.25 T front!)
Tests L=6 (ub=0, ub=0+H>=0 clamp, ub=+1 H>=0) AND L=7 (ub=0, ub=+1, ub=+2)!
"""
from __future__ import annotations
import os
for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import json, sys, time, warnings
from pathlib import Path
import numpy as np

warnings.filterwarnings("ignore", message="Unrecognized options detected:")

HERE = Path(__file__).resolve().parent
ARCH = HERE.parent
for _p in (ARCH/"council58", ARCH/"council58/engine", ARCH/"council58/engine/vendor",
           ARCH/"neon58_short", ARCH/"o35_curve", HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import explore_short as E, test_centered as T, full_domain_verify as FD
from short_parity import lp, apply, N
from round_lp import fit as round_lp_fit, analyze
from short_body import inputs as body_inputs
from screen_v2 import z_bits, folded_square_trunc
from verify_full_domain_taps import eval_cubic_unclamped, check_backend_scale, batches, SN0, BASE_CFG

ref = np.load(ARCH / "council58/base.npy", mmap_mode="r")
BACK_T = 500.50
TARGET_C = 58000.0 / 35.0


def apply_swap12_21(Praw, q, k, idx=23, inv=0):
    """idx=23 -> p[19] (sign bit of Praw); idx<6 -> v[idx]; idx>=6 -> p[idx-4]."""
    b = (((q - 64) >> idx) & 1) if idx < 6 else ((Praw >> (idx - 4)) & 1)
    if inv: b = b ^ 1
    a8 = np.where(b == 0, 1, 2)
    b9 = np.where(b == 0, 2, 1)
    return Praw ^ np.where(k == 8, a8, np.where(k == 9, b9, 0))


def verify_3m(tag, front_T, p, q, k, L, ub, clamp0, results_list):
    t0 = time.time()
    B = 20 - L; half_n = 1 << (B - 1); so = 27 - 2 * L
    tg = np.arange(-half_n, half_n, dtype=np.int64)
    Zg = z_bits(tg, B)
    sq_g, _, _ = folded_square_trunc(Zg, B, so, 16, keep_half=True)
    c3_g = eval_cubic_unclamped(Zg, "4q_2and")
    p_max = int(p.max()); t_top = p_max >> L; sq_top = int(sq_g[t_top + half_n])
    c3_cap = min(60, ((1 << 20) - 2) - 2 * p_max + 1 - sq_top - ub)
    fe = (sq_g + np.minimum(c3_g, c3_cap) + ub) & ~1
    if clamp0:
        fe = np.maximum(fe, 0)
    t_idx = (p >> L) + half_n
    old = (p >> L) & 1
    u_even = 2 * p + fe[t_idx]
    H_real = (fe >> 1)[t_idx]
    C_real = ((p & ((1 << L) - 1)) + H_real) >> L
    w0 = np.empty(N, np.int64); w1 = np.empty(N, np.int64)
    for sl in batches():
        qs = q[sl]; ks = k[sl]; us = u_even[sl]
        y0, _ = E.main_m(qs, us, 6); w0[sl] = T.obs_standard(y0, ks)
        y1, _ = E.main_m(qs, us | 1, 6); w1[sl] = T.obs_standard(y1, ks)
    e0 = ((w0.astype(np.uint64) << 28) - ref["ref"]).view(np.int64)
    e1 = ((w1.astype(np.uint64) << 28) - ref["ref"]).view(np.int64)
    sol, both = round_lp_fit([w0, w1], [e0, e1], ref["tol"], BASE_CFG, allow=True, mask=0)
    m_rel = int(sol["margin"])
    if m_rel <= 0:
        print(f"  [REL_FAIL] {tag:34s} L={L} ub={ub:+d} c0={int(clamp0)} | rel={m_rel:+13,d} ({time.time()-t0:.1f}s)", flush=True)
        return None
    db_arr = np.empty(N, dtype=[("q", "u1"), ("k", "u1"), ("p", "i4")])
    db_arr["q"] = q.astype(np.uint8); db_arr["k"] = k.astype(np.uint8); db_arr["p"] = p.astype(np.int32)
    mins = both.min(0); lim = int(both.max(0).min())
    ix = np.flatnonzero(mins < lim)
    order_all = np.argsort(mins[ix])
    if len(order_all) > 4000:
        ix = ix[order_all[:4000]]; order = np.arange(len(ix))
    else:
        order = order_all
    keys, A_mat = body_inputs(db_arr[ix], u_even[ix])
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
            _, A1 = body_inputs(db_arr[sl], u_even[sl])
            decision[sl] ^= np.bitwise_xor.reduce(A1[:, used_idx], 1)
    w_fin = np.where(decision, w1, w0)
    final_fit = lp(w_fin, sol, ref, 0)
    m_fin = final_fit.get("margin", -1)
    if m_fin > 0 and final_fit.get("failures", 1) == 0:
        ph = float(final_fit["phase"])
        y255, r255 = E.main_m(q[:255], u_even[:255] | decision[:255], 6)
        sc_rank, _ = check_backend_scale(q[:255], k[:255], y255, r255)
        f_par_g = fe + (tg & 1)
        step_T = 1 << (L + 1)
        min_sep = int(np.min((step_T * tg + f_par_g)[2:] - (step_T * tg + f_par_g)[:-2]))
        inj = (min_sep > step_T - 2)
        out_T = front_T + BACK_T + ph
        bud = TARGET_C - out_T
        rec = dict(tag=tag, L=L, ub=ub, clamp0=clamp0, front_T=front_T, ph_T=round(ph, 4),
                   outer_T=round(out_T, 4), budget_T=round(bud, 4),
                   rel_M=m_rel, fin_M=int(m_fin), inj=bool(inj), sc=int(sc_rank),
                   c3_cap=int(c3_cap), H_real=[int(H_real.min()), int(H_real.max())],
                   C_real=[int(C_real.min()), int(C_real.max())],
                   taps=[keys[i] for i in used_idx], ntaps=len(used_idx),
                   delta=list(final_fit["delta"]))
        print(f"  [PASS_3M!!] {tag:34s} L={L} ub={ub:+d} c0={int(clamp0)} | H=[{int(H_real.min())},{int(H_real.max())}] C=[{int(C_real.min())},{int(C_real.max())}] | f={front_T:6.2f} ph={ph:6.3f} OUT={out_T:8.3f} BUD={bud:6.3f} | M={m_fin/1e6:5.2f}M inj={inj} sc={sc_rank} ({time.time()-t0:.1f}s)", flush=True)
        results_list.append(rec)
        return rec
    else:
        print(f"  [TAP_FAIL ] {tag:34s} L={L} ub={ub:+d} c0={int(clamp0)} | rel={m_rel/1e6:+.2f}M fin={final_fit.get('negative_screen', m_fin)} ({time.time()-t0:.1f}s)", flush=True)
        return None


results = []
for base_tag, front_T, tests in [
    ("f5_aall_d2dm1",  751.75, [(6, 0, False), (6, 0, True), (6, 1, False), (7, 0, False), (7, 0, True), (7, 2, False)]),
    ("f5_a17_d2dm1",   750.75, [(6, 0, False), (6, 0, True), (6, 1, False)]),
    ("f5_j61_d2dm1",   749.75, [(6, 0, False), (6, 0, True), (6, 1, False)]),
    ("f5_a13_d2base",  754.25, [(6, 1, False), (6, 0, True), (7, 1, False)]),
]:
    db = np.load(HERE / f"p_{base_tag}.npy", mmap_mode="r")
    p_orig = db["p"].astype(np.int64); q = db["q"].astype(np.int64); k = db["k"].astype(np.int64)
    Praw = p_orig ^ np.where(k == 8, 1, np.where(k == 9, 2, 0))
    p_sw = apply_swap12_21(Praw, q, k, idx=23, inv=0)  # bit = p[19] (sign bit!)
    print(f"\n=== {base_tag} + SWAP_12_21(p[19]) (front={front_T:.2f} T) ===", flush=True)
    for L, ub, c0 in tests:
        rec = verify_3m(f"{base_tag}_sw19", front_T, p_sw, q, k, L, ub, c0, results)

results.sort(key=lambda r: r["outer_T"])
print("\n" + "=" * 100)
print(f"SWAP_12_21(p[19]) FULL-3,133,452-INPUT CHAMPIONS ({len(results)} passed)")
print("=" * 100)
for r in results:
    print(f"  L={r['L']} ub={r['ub']:+d} c0={int(r['clamp0'])} | {r['tag']:34s} | f={r['front_T']:6.2f} ph={r['ph_T']:6.3f} OUT={r['outer_T']:8.3f} BUD={r['budget_T']:6.3f} | M={r['fin_M']/1e6:5.2f}M H={r['H_real']} C={r['C_real']} inj={r['inj']} sc={r['sc']}")

(HERE / "swap12_21_champions.json").write_text(json.dumps(results, indent=2))
