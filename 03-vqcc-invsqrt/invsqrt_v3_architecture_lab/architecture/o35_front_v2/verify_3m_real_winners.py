# SPDX-License-Identifier: Apache-2.0
"""EXHAUSTIVE 3,133,452-INPUT PHYSICAL CNOT TAP + 33-ANGLE LP VERIFICATION
for ALL exact low-rspan Track A winners and Track B PURE L=8 (F2=2) winners!
No probe skipping — tests exact ub choices directly on ALL 3,133,452 inputs!
"""
from __future__ import annotations

import os
for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import json
import sys
import time
import warnings
from pathlib import Path
import numpy as np

warnings.filterwarnings("ignore", message="Unrecognized options detected:")

HERE = Path(__file__).resolve().parent
ARCH = HERE.parent
COUNCIL = ARCH / "council58"
SHORT = ARCH / "neon58_short"
O35_CURVE = ARCH / "o35_curve"
for _p in (COUNCIL, COUNCIL / "engine", COUNCIL / "engine/vendor", SHORT, O35_CURVE, HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import explore_short as E
import test_centered as T
import full_domain_verify as FD
from short_parity import lp, apply, objective, N
from round_lp import fit, analyze
from short_body import inputs as body_inputs
from screen_v2 import z_bits, folded_square_trunc
from verify_full_domain_taps import eval_cubic_unclamped, check_backend_scale, batches, SN0, BASE_CFG
from screen_winners import div1_ext
from diag_and_pareto import div2_partial
from screen_track_ab import div2_gen, p_from_z2


def get_db(tag, f1, j6m, j7m, tm, f2, d2_mode):
    path = HERE / f"p_{tag}.npy"
    if path.exists():
        return np.load(path, mmap_mode="r")
    t0 = time.perf_counter()
    db = np.empty(N, dtype=[("q", "u1"), ("k", "u1"), ("p", "i4")])
    w1_t = w2_t = 0
    for sl in batches(N, 262144):
        xs = np.arange(sl.start + 1, sl.stop + 1, dtype=np.int64)
        k, _, q, dr = FD.norm_root_full_m(xs, 6, small_n=SN0)
        s1, _, w1 = div1_ext(q, dr, F1=f1, j6_mode=j6m, j7_mode=j7m, tail_mode=tm)
        D = E.div2_dividend_m(s1, 18)
        if isinstance(d2_mode, int):
            z2, _, w2 = div2_partial(q, D, F2=f2, mux_upto=d2_mode)
        else:
            z2, _, w2 = div2_gen(q, D, F2=f2, mode=d2_mode)
        w1_t += w1; w2_t += w2
        p = p_from_z2(z2, k)
        db[sl]["k"] = k; db[sl]["q"] = q; db[sl]["p"] = p
    assert w1_t == 0 and w2_t == 0, (tag, w1_t, w2_t)
    np.save(path, db)
    print(f"  [DB] {tag:22s}: w=0,0 P=[{int(db['p'].min())},{int(db['p'].max())}] ({time.perf_counter()-t0:.1f}s)", flush=True)
    return np.load(path, mmap_mode="r")


def verify_exact_3m(name, db, front_tag, front_cost, L, cubic_mode, ub_try, ref):
    t0 = time.perf_counter()
    p = db["p"].astype(np.int64); q = db["q"].astype(np.int64); k = db["k"].astype(np.int64)
    B = 20 - L; half_n = 1 << (B - 1); so = 27 - 2 * L
    t_grid = np.arange(-half_n, half_n, dtype=np.int64)
    Zg = z_bits(t_grid, B)
    sq_g, ni, nh = folded_square_trunc(Zg, B, so, 16, keep_half=True)
    if cubic_mode == "exact":
        tfg = (2.0 * t_grid + 1.0) * (2.0 ** (L - 27))
        c3_g = np.rint((1 << 27) * (tfg ** 3 / (1.0 - tfg))).astype(np.int64)
    else:
        c3_g = eval_cubic_unclamped(Zg, cubic_mode)

    p_max_all = int(p.max())
    t_top = p_max_all >> L
    sq_top = int(sq_g[t_top + half_n])
    max_allow = ((1 << 20) - 2) - 2 * p_max_all
    c3_cap = min(60, max_allow + 1 - sq_top - ub_try)

    f_even_g = (sq_g + np.minimum(c3_g, c3_cap) + ub_try) & ~1
    f_par_g = f_even_g + (t_grid & 1)
    t_idx = (p >> L) + half_n
    old = (p >> L) & 1
    u_even = 2 * p + f_even_g[t_idx]
    umin = int((u_even | old).min()); umax = int((u_even | old).max())
    if not (umin >= -(1 << 20) and umax < (1 << 20)):
        print(f"  [OVF]  {name:34s} | ub={ub_try:+d} U=[{umin},{umax}]", flush=True)
        return None

    H_tab = f_even_g >> 1
    H_real = H_tab[t_idx]
    C_real = ((p & ((1 << L) - 1)) + H_real) >> L
    H_min_r, H_max_r = int(H_real.min()), int(H_real.max())
    C_min_r, C_max_r = int(C_real.min()), int(C_real.max())

    w0 = np.empty(N, np.int64); w1 = np.empty(N, np.int64)
    for sl in batches():
        qs = q[sl]; ks = k[sl]; us = u_even[sl]
        y0, _ = E.main_m(qs, us, 6); w0[sl] = T.obs_standard(y0, ks)
        y1, _ = E.main_m(qs, us | 1, 6); w1[sl] = T.obs_standard(y1, ks)
        ds = 2 * qs + 1
        for uu, yy in ((us, y0), (us | 1, y1)):
            h_true = ((1 << 27) + uu) // (ds << 15)
            ell = (yy >> 20) & 1
            if not (np.all((h_true >= 16) & (h_true <= 31)) and np.array_equal(h_true, ((1 << 14) + ds * (1 - 2 * ell)) // (4 * ds))):
                print(f"  [H_ERR] {name:34s}", flush=True)
                return None

    er = [((w.astype(np.uint64) << 28) - ref["ref"]).view(np.int64) for w in (w0, w1)]
    tol = ref["tol"]
    sol_rel, both = fit([w0, w1], er, tol, BASE_CFG, allow=True, mask=0)
    m_rel = int(sol_rel["margin"])
    if m_rel <= 0:
        print(f"  [FAIL_REL] {name:30s} | ub={ub_try:+d} cap={c3_cap:2d} rel={m_rel:,}", flush=True)
        return None

    mins = both.min(0); lim = int(both.max(0).min())
    ix = np.flatnonzero(mins < lim)
    order_all = np.argsort(mins[ix])
    if len(order_all) > 4000:
        ix = ix[order_all[:4000]]; order = np.arange(len(ix))
    else:
        order = order_all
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
    used = [keys[i] for i in range(len(keys)) if (s_mask >> i) & 1]
    used_idx = [i for i in range(len(keys)) if (s_mask >> i) & 1]
    decision = old.copy()
    if used_idx:
        for sl in batches():
            _, A1 = body_inputs(db[sl], u_even[sl])
            decision[sl] ^= np.bitwise_xor.reduce(A1[:, used_idx], 1)
    w_fin = np.where(decision, w1, w0)
    final_fit = lp(w_fin, sol_rel, ref, 0)
    m_fin = final_fit.get("margin", -1)
    if m_fin <= 0 or final_fit.get("failures", 1) != 0:
        print(f"  [TAP_FAIL] {name:30s} | ub={ub_try:+d} rel={m_rel:,} fin={final_fit.get('negative_screen', m_fin)}", flush=True)
        return None

    e_fin = ((w_fin.astype(np.uint64) << 28) - ref["ref"]).view(np.int64) + apply(w_fin, final_fit["delta"]) + final_fit["bias"]
    assert int((tol - np.abs(e_fin)).min()) == m_fin and final_fit["bias"] == 0
    max_ratio = float(np.max(np.abs(e_fin) / tol))
    y255, r255 = E.main_m(q[:255], u_even[:255] | decision[:255], 6)
    sc_rank, sc_lo = check_backend_scale(q[:255], k[:255], y255, r255)

    step_T = 1 << (L + 1)
    intervals = step_T * t_grid + f_par_g
    min_sep = int(np.min(intervals[2:] - intervals[:-2]))
    inj = (min_sep > step_T - 2)

    ph = float(final_fit["phase"])
    outer = front_cost + 500.50 + ph
    bud = 58000.0 / 35.0 - outer
    print(
        f"  [PASS 3.13M] {name:30s} | ub={ub_try:+d} cap={c3_cap:2d} | H=[{H_min_r:+d},{H_max_r}] C=[{C_min_r},{C_max_r}] | "
        f"M={m_fin:10,d} | ph={ph:7.3f} | OUT={outer:7.2f} BUD={bud:6.2f} T | inj={inj} sc={sc_rank} ({time.perf_counter()-t0:.1f}s)",
        flush=True,
    )
    return dict(
        name=name, front_tag=front_tag, front_cost=front_cost,
        L=L, B=B, cubic_mode=cubic_mode, ub=ub_try, c3_cap=c3_cap,
        u_range=[umin, umax], H_real_range=[H_min_r, H_max_r], C_real_range=[C_min_r, C_max_r],
        injective=inj, min_sep=min_sep,
        relaxed_margin=m_rel, physical_margin=m_fin, worst_x=final_fit["worst_x"],
        max_error_ratio=max_ratio, phase=ph, outer_total=outer, budget_P_to_U=bud,
        cnot_count=sum(tag != "const" for tag, _ in used),
        x_count=sum(tag == "const" for tag, _ in used),
        cnot=[[tag, int(b)] for tag, b in used],
        backend_scale_hi_rank=sc_rank, backend_scale_lo_rank1=sc_lo,
        phase_fit=final_fit,
    )


def main():
    t0 = time.perf_counter()
    ref = np.load(COUNCIL / "base.npy", mmap_mode="r")

    specs = [
        ("f5_aall_d2dm1",  5, "1", "s", "adapt_all",  1, 13, 749.75),  # +2.0 D1 - 14.0 D2 = -12.0 T!
        ("f5_a17_d2dm1",   5, "1", "s", "adapt_to17", 1, 13, 748.75),  # +1.0 D1 - 14.0 D2 = -13.0 T!
        ("f5_a14_d2base",  5, "1", "s", "adapt_to14", 1, 19, 755.25),  # -6.5 D1!
        ("f5_a15_d2base",  5, "1", "s", "adapt_to15", 1, 19, 758.75),  # -3.0 D1!
        ("f5_a13_d2base",  5, "1", "s", "adapt_to13", 1, 19, 751.75),  # -10.0 D1!
        ("f5_aall_f20",    5, "1", "s", "adapt_all",  0, "s_mux", 740.0),
        ("f5_aall_f22",    5, "1", "s", "adapt_all",  2, "baseline", 775.0),
        ("f5_j61_f22",     5, "1", "s", "adapt",      2, "baseline", 773.0),
        ("f5_a17_d2base",  5, "1", "s", "adapt_to17", 1, 19, 762.75),
    ]
    dbs = {}; costs = {}
    for tag, f1, j6, j7, tm, f2, d2m, fc in specs:
        dbs[tag] = get_db(tag, f1, j6, j7, tm, f2, d2m)
        costs[tag] = fc

    tests = [
        # 1. D1_adapt_all + D2_dm1 (-12 T, 0-T D2_LOW, rspan=1.540!)
        ("aall_d2dm1_L7_ub1",    "f5_aall_d2dm1",  7, "4q_2and",    +1),
        ("aall_d2dm1_L7_ub0",    "f5_aall_d2dm1",  7, "4q_2and",     0),
        ("aall_d2dm1_L6_ub1",    "f5_aall_d2dm1",  6, "4q_2and",    +1),
        ("aall_d2dm1_L6_ub0",    "f5_aall_d2dm1",  6, "4q_2and",     0),
        # 2. D1_adapt_to17 + D2_dm1 (-13 T, 0-T D2_LOW!)
        ("a17_d2dm1_L7_ub1",     "f5_a17_d2dm1",   7, "4q_2and",    +1),
        ("a17_d2dm1_L7_ub0",     "f5_a17_d2dm1",   7, "4q_2and",     0),
        ("a17_d2dm1_L6_ub1",     "f5_a17_d2dm1",   6, "4q_2and",    +1),
        # 3. D1_adapt_to14/15/13 + D2_base (-3 to -10 T in DIV1!)
        ("a15_d2base_L7_ub1",    "f5_a15_d2base",  7, "4q_2and",    +1),
        ("a15_d2base_L6_ub1",    "f5_a15_d2base",  6, "4q_2and",    +1),
        ("a14_d2base_L7_ub1",    "f5_a14_d2base",  7, "4q_2and",    +1),
        ("a14_d2base_L7_ub0",    "f5_a14_d2base",  7, "4q_2and",     0),
        ("a14_d2base_L6_ub1",    "f5_a14_d2base",  6, "4q_2and",    +1),
        ("a13_d2base_L7_ub1",    "f5_a13_d2base",  7, "4q_2and",    +1),
        ("a13_d2base_L6_ub1",    "f5_a13_d2base",  6, "4q_2and",    +1),
        # 4. D1_adapt_all + F2=0 (-22 T in DIV2!)
        ("aall_f20_L6_ub1",      "f5_aall_f20",    6, "4q_2and",    +1),
        ("aall_f20_L7_ub1",      "f5_aall_f20",    7, "4q_2and",    +1),
        # 5. TRACK B: PURE L=8 (B=12, C in [0,16]!) on F2=2 (m6_1) + adapt_all / j6_1!!
        ("aall_f22_L8_4q2_ub1",  "f5_aall_f22",    8, "4q_2and",    +1),
        ("aall_f22_L8_4q2_ub0",  "f5_aall_f22",    8, "4q_2and",     0),
        ("aall_f22_L8_4q2q4_ub1","f5_aall_f22",    8, "4q_2and_q4", +1),
        ("aall_f22_L8_exact_ub1","f5_aall_f22",    8, "exact",      +1),
        ("j61_f22_L8_4q2_ub1",   "f5_j61_f22",     8, "4q_2and",    +1),
        ("j61_f22_L8_4q2q4_ub1", "f5_j61_f22",     8, "4q_2and_q4", +1),
        ("j61_f22_L8_exact_ub1", "f5_j61_f22",     8, "exact",      +1),
        # 6. Bonus: D1_adapt_to17 + D2_base on L=7 (extra margin -> lower phase?!)
        ("a17_d2base_L7_ub1",    "f5_a17_d2base",  7, "4q_2and",    +1),
    ]

    verified = []
    out_p = HERE / "verified_3m_winners.json"
    for name, ftag, L, cmode, ubv in tests:
        res = verify_exact_3m(name, dbs[ftag], ftag, costs[ftag], L, cmode, ubv, ref)
        if res is not None:
            verified.append(res)
            out_p.write_text(json.dumps(verified, indent=2) + "\n")
    print(f"\n=== DONE: {len(verified)} / {len(tests)} PASSED EXHAUSTIVE 3.13M PHYSICAL TAPS in {time.perf_counter()-t0:.1f}s! ===", flush=True)


if __name__ == "__main__":
    main()
