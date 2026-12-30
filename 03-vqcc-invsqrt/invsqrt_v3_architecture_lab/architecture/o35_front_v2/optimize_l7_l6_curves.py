# SPDX-License-Identifier: Apache-2.0
"""45-second curve-family sweep (`nh_keep`, `keep_half`, `D`, `c3_cap`, `ub`, plus exact `mid/rel` delta)
on our TOP 5 exact wire-counted frontends to maximize margin and smash < 1,493 T (L=6) AND < 1,499 T (L=7)!"""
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

import explore_short as E, test_centered as T
from short_parity import lp, apply, N
from round_lp import fit as round_lp_fit, analyze
from short_body import inputs as body_inputs
from screen_v2 import z_bits, folded_square_trunc
from explore_sweet_spots import folded_square_partial_h
from verify_full_domain_taps import eval_cubic_unclamped, check_backend_scale, batches, BASE_CFG

ref = np.load(ARCH / "council58/base.npy", mmap_mode="r")
BACK_T = 500.50
TARGET_C = 58000.0 / 35.0


def test_curve(tag, db, front_T, L, sq_spec, ub, results_list):
    p = db["p"].astype(np.int64); q = db["q"].astype(np.int64); k = db["k"].astype(np.int64)
    B = 20 - L; half_n = 1 << (B - 1); so = 27 - 2 * L
    tg = np.arange(-half_n, half_n, dtype=np.int64); Zg = z_bits(tg, B)
    kind = sq_spec[0]
    if kind == "trunc":
        _, D, kh = sq_spec
        sq_g, _, _ = folded_square_trunc(Zg, B, so, D, keep_half=kh)
        sname = f"D{D}_{'kh' if kh else 'nk'}"
    else:
        _, nhk, mi = sq_spec
        sq_g, _, _, _ = folded_square_partial_h(Zg, B, so, nhk, max_i=mi)
        sname = f"h{nhk}_m{mi}"
    c3_g = eval_cubic_unclamped(Zg, "4q_2and")
    p_max = int(p.max()); t_top = p_max >> L; sq_top = int(sq_g[t_top + half_n])
    c3_cap = min(60, ((1 << 20) - 2) - 2 * p_max + 1 - sq_top - ub)
    fe = (sq_g + np.minimum(c3_g, c3_cap) + ub) & ~1
    t_idx = (p >> L) + half_n; old = (p >> L) & 1
    u_even = 2 * p + fe[t_idx]
    if int(u_even.min()) < -(1 << 20) or int((u_even | 1).max()) >= (1 << 20):
        return None
    H_r = (fe >> 1)[t_idx]; C_r = ((p & ((1 << L) - 1)) + H_r) >> L
    if int(H_r.min()) < 0:
        return None
    w0 = np.empty(N, np.int64); w1 = np.empty(N, np.int64)
    for sl in batches():
        qs = q[sl]; ks = k[sl]; us = u_even[sl]
        y0, _ = E.main_m(qs, us, 6); w0[sl] = T.obs_standard(y0, ks)
        y1, _ = E.main_m(qs, us | 1, 6); w1[sl] = T.obs_standard(y1, ks)
    e0 = ((w0.astype(np.uint64) << 28) - ref["ref"]).view(np.int64)
    e1 = ((w1.astype(np.uint64) << 28) - ref["ref"]).view(np.int64)
    tol = ref["tol"]
    sol_rel, _ = round_lp_fit([w0, w1], [e0, e1], tol, BASE_CFG, allow=True, mask=0)
    m_rel = int(sol_rel["margin"])
    if m_rel <= 0:
        return None
    sol_min, _ = round_lp_fit([w0, w1], [e0, e1], tol, BASE_CFG, allow=False, mask=0)
    d_mid = [int(round(0.5 * (a + b))) for a, b in zip(sol_rel["delta"], sol_min["delta"])]
    best = (-1 << 62, None, None, None, None)
    for dname, delt in [("rel", sol_rel["delta"]), ("mid", d_mid)]:
        both = np.array([tol - np.abs(e + apply(w, delt)) for w, e in ((w0, e0), (w1, e1))])
        mins = both.min(0); lim = int(both.max(0).min())
        ix = np.flatnonzero(mins < max(lim, 40_000_000))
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
        w_fin = np.where(decision, w1, w0)
        ff = lp(w_fin, dict(delta=delt, bias=0, mask=0), ref, 0)
        mf = ff.get("margin", -1 << 62) if ff.get("failures", 1) == 0 else -1 << 62
        if mf > best[0]:
            best = (mf, dname, [keys[i] for i in used_idx], ff, decision)

    mf, dname, taps, ff, decision = best
    if mf > 0:
        ph = float(ff["phase"]); out_T = front_T + BACK_T + ph; bud = TARGET_C - out_T
        y255, r255 = E.main_m(q[:255], u_even[:255] | decision[:255], 6)
        sc_rank, _ = check_backend_scale(q[:255], k[:255], y255, r255)
        f_par_g = fe + (tg & 1); step_T = 1 << (L + 1)
        inj = bool(int(np.min((step_T * tg + f_par_g)[2:] - (step_T * tg + f_par_g)[:-2])) > step_T - 2)
        rec = dict(tag=tag, sq=sname, L=L, ub=ub, dname=dname, front_T=front_T, ph_T=round(ph, 4),
                   outer_T=round(out_T, 4), budget_T=round(bud, 4), rel_M=m_rel, fin_M=int(mf),
                   H_real=[int(H_r.min()), int(H_r.max())], C_real=[int(C_r.min()), int(C_r.max())],
                   inj=inj, sc=int(sc_rank), c3_cap=int(c3_cap), taps=taps, delta=list(ff["delta"]),
                   sq_spec=list(sq_spec))
        print(f"  [PASS] {tag:14s} L={L} {sname:8s} ub={ub:+d} ({dname:3s}) | f={front_T:6.2f} ph={ph:6.3f} OUT={out_T:8.3f} BUD={bud:6.3f} | rel={m_rel/1e6:5.2f}M fin={mf/1e6:5.2f}M sc={sc_rank}", flush=True)
        results_list.append(rec)
        return rec
    return None


results = []
SQ_L7 = [("ph", 5, 11), ("ph", 6, 11), ("ph", 4, 11), ("trunc", 16, False), ("trunc", 15, True)]
SQ_L6 = [("ph", 6, 12), ("ph", 5, 12), ("trunc", 16, False), ("trunc", 15, True)]

print("=== L=7 CURVE OPTIMIZATION (TARGET: BEAT j6_1 L=7 1,501.182 T!) ===", flush=True)
for tag, path, fT in [
    ("a15_d2base", HERE / "p_f5_a15_d2base.npy", 758.75),
    ("j61_d2m18",  HERE / "p_j61_d2m18.npy",     759.75),
    ("a14_d2base", HERE / "p_f5_a14_d2base.npy", 755.25),
]:
    db = np.load(path, mmap_mode="r")
    for sp in SQ_L7:
        for ub in (1, 2):
            test_curve(tag, db, fT, 7, sp, ub, results)

print("\n=== L=6 CURVE OPTIMIZATION (TARGET: BEAT 1,494.437 T!) ===", flush=True)
for tag, path, fT in [
    ("a14_d2m18",  HERE / "p_a14_d2m18.npy",     753.25),
    ("a14_d2base", HERE / "p_f5_a14_d2base.npy", 755.25),
    ("j61_d2m17",  HERE / "p_j61_d2m17.npy",     756.25),
]:
    db = np.load(path, mmap_mode="r")
    for sp in SQ_L6:
        for ub in (1, 2):
            test_curve(tag, db, fT, 6, sp, ub, results)

results.sort(key=lambda r: (r["L"], r["outer_T"]))
print("\n" + "=" * 95)
print("BEST BY L (ALL EXACT WIRE-COUNTED FRONTENDS, H >= 0, UNCHANGED SCALE_FWD!):")
print("=" * 95)
for L_cur in (6, 7):
    sub = [r for r in results if r["L"] == L_cur]
    for r in sub[:8]:
        print(f"  L={r['L']} | {r['tag']:12s} {r['sq']:8s} ub={r['ub']:+d} ({r['dname']:3s}) | f={r['front_T']:6.2f} ph={r['ph_T']:6.3f} OUT={r['outer_T']:8.3f} BUD={r['budget_T']:6.3f} | M={r['fin_M']/1e6:5.2f}M H={r['H_real']} C={r['C_real']} sc={r['sc']}")

(HERE / "opt_l6_l7_curves.json").write_text(json.dumps(results, indent=2))
