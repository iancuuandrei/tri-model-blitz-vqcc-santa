# SPDX-License-Identifier: Apache-2.0
"""1. Test `ub in {0, +1, +2, +3}` AND `min(m0, m1)`-centered `delta` tap-solving on ALL
   `d2m18` (-2.0 T) and `d2m17` (-5.5 T with j=15 bundling!) frontends (`aall`, `a17`, `j61`, `a15`, `a14`)
   for BOTH L=6 AND L=7 across ALL 3,133,452 inputs!
2. Also test `min(m0, m1)`-centered `delta` tap-solving on `aall_dm1_s1ms` (749.75 T) & `aall_dm1_sw19` (751.75 T)!
3. Also test `aall_d2m18` on L=8 (oracle + f_ex + 4q_2and)!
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
from diag_and_pareto import div2_partial

ref = np.load(ARCH / "council58/base.npy", mmap_mode="r")
BACK_T = 500.50
TARGET_C = 58000.0 / 35.0


def div1_mask(Q, delta, adapt_js):
    U = delta.astype(np.int64) << 5
    s = {1: (U < 0).astype(np.int64)}
    B_acc = Q.astype(np.int64).copy()
    for j in range(1, 19):
        sj = s[j]; bj = 1 - sj
        sq_pos = 6 - 2 * j
        if sq_pos >= -5:
            T_val = (B_acc << (14 - 2 * j)) + (bj << (sq_pos + 7)) + ((1 + 2 * sj) << (sq_pos + 5)); cin = 0
        else:
            B_full = (B_acc << 1) | bj; rsh = -(sq_pos + 7)
            if rsh == -1: T_val = B_full << 1; cin = 1
            elif rsh == 1: T_val = B_full >> 1; cin = sj
            else:
                T_val = B_full >> rsh
                d_m1 = (B_full >> (rsh - 1)) & 1; d_m2 = (B_full >> (rsh - 2)) & 1
                cin = np.where(sj == s[7], d_m2, d_m1) if j in adapt_js else d_m1
        U = E._wrap(U - (1 - 2 * sj) * (T_val + cin), 21 - j)
        s[j + 1] = (U < 0).astype(np.int64)
        B_acc = (B_acc << 1) | bj
    return s


def load_or_build(tag, ajs, mux_u):
    path = HERE / f"p_{tag}.npy"
    if path.exists():
        return np.load(path, mmap_mode="r")
    db = np.empty(N, dtype=[("q", "u1"), ("k", "u1"), ("p", "i4")])
    for sl in batches():
        xs = np.arange(sl.start + 1, sl.stop + 1, dtype=np.int64)
        k, _, q, dr = FD.norm_root_full_m(xs, 6, small_n=SN0)
        s1 = div1_mask(q, dr, ajs)
        D = E.div2_dividend_m(s1, 18)
        z2, _, w2 = div2_partial(q, D, F2=1, mux_upto=mux_u)
        assert w2 == 0
        P = -(z2[1] << 19)
        for jj in range(2, 21): P += (1 - z2[jj]) << (20 - jj)
        P ^= np.where(k <= 7, 0, k - 7)
        db[sl]["k"] = k; db[sl]["q"] = q; db[sl]["p"] = P
    np.save(path, db)
    return np.load(path, mmap_mode="r")


def solve_min_both_delta(w0, w1, e0, e1, tol, init_cfg):
    """Find delta maximizing min_x min(m0(x), m1(x))!
    Wait: round_lp_fit([w0, w1], [e0, e1], tol, init_cfg, allow=False, mask=0)
    uses BOTH w0 and w1 as mandatory constraints when allow=False?! Let's check:
    we can just pass allow=False to round_lp_fit, OR run lp on concatenated (w0, w1) via cutting planes!
    Even cleaner: call round_lp_fit([w0, w1], [e0, e1], tol, init_cfg, allow=False, mask=0)!
    """
    sol_min, _ = round_lp_fit([w0, w1], [e0, e1], tol, init_cfg, allow=False, mask=0)
    return sol_min


def eval_with_both_deltas(tag, db, front_T, L, ub, results_list, clamp0=False):
    t0 = time.time()
    p = db["p"].astype(np.int64); q = db["q"].astype(np.int64); k = db["k"].astype(np.int64)
    B = 20 - L; half_n = 1 << (B - 1); so = 27 - 2 * L
    tg = np.arange(-half_n, half_n, dtype=np.int64); Zg = z_bits(tg, B)
    sq_g, _, _ = folded_square_trunc(Zg, B, so, 16, keep_half=True)
    c3_g = eval_cubic_unclamped(Zg, "4q_2and")
    p_max = int(p.max()); t_top = p_max >> L; sq_top = int(sq_g[t_top + half_n])
    c3_cap = min(60, ((1 << 20) - 2) - 2 * p_max + 1 - sq_top - ub)
    fe = (sq_g + np.minimum(c3_g, c3_cap) + ub) & ~1
    if clamp0: fe = np.maximum(fe, 0)
    t_idx = (p >> L) + half_n; old = (p >> L) & 1
    u_even = 2 * p + fe[t_idx]
    if int(u_even.min()) < -(1 << 20) or int((u_even | 1).max()) >= (1 << 20):
        print(f"  [OVF]      {tag:24s} L={L} ub={ub:+d}", flush=True)
        return None
    H_r = (fe >> 1)[t_idx]; C_r = ((p & ((1 << L) - 1)) + H_r) >> L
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
        print(f"  [REL_FAIL] {tag:24s} L={L} ub={ub:+d} | rel={m_rel/1e6:+.2f}M", flush=True)
        return None

    # Compute min(m0, m1)-centered delta using allow=False!
    sol_min = solve_min_both_delta(w0, w1, e0, e1, tol, BASE_CFG)
    # Try 3 deltas for tap solving: rel, min_both, and 0.5*(rel+min_both)!
    d_mid = [int(round(0.5 * (a + b))) for a, b in zip(sol_rel["delta"], sol_min["delta"])]
    best = (-1 << 62, None, None, None, None)
    for dname, delt in [("rel", sol_rel["delta"]), ("min", sol_min["delta"]), ("mid", d_mid)]:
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
        rec = dict(tag=tag, L=L, ub=ub, dname=dname, front_T=front_T, ph_T=round(ph, 4),
                   outer_T=round(out_T, 4), budget_T=round(bud, 4), rel_M=m_rel, fin_M=int(mf),
                   H_real=[int(H_r.min()), int(H_r.max())], C_real=[int(C_r.min()), int(C_r.max())],
                   inj=inj, sc=int(sc_rank), c3_cap=int(c3_cap), taps=taps, delta=list(ff["delta"]))
        print(f"  [PASS_3M!!] {tag:22s} L={L} ub={ub:+d} ({dname:3s}) | H=[{int(H_r.min())},{int(H_r.max())}] | f={front_T:6.2f} ph={ph:6.3f} OUT={out_T:8.3f} BUD={bud:6.3f} | rel={m_rel/1e6:5.2f}M fin={mf/1e6:5.2f}M sc={sc_rank} ({time.time()-t0:.1f}s)", flush=True)
        results_list.append(rec)
        return rec
    else:
        print(f"  [TAP_FAIL ] {tag:22s} L={L} ub={ub:+d} | rel={m_rel/1e6:+.2f}M (best_fin<0) ({time.time()-t0:.1f}s)", flush=True)
        return None


results = []
print("=" * 100)
print("1. TESTING min(m0, m1)-CENTERED DELTA + ub SWEEP ON d2m18 / d2m17 / d2dm1 CHAMPIONS!")
print("=" * 100, flush=True)

# Note exact front_T for d2m18 (-2.0 T) and d2m17 (-5.5 T with j=15 bundling! Wait: let's list -4.5 conservative here and verify exact gate count!)
SWEEP = [
    # (tag, ajs, mux_u, front_T, [(L, ub), ...])
    ("aall_d2m18", set(range(8, 19)), 18, 761.75, [(6, 2), (7, 2), (7, 1)]),
    ("a17_d2m18",  set(range(8, 18)), 18, 760.75, [(6, 1), (6, 2), (7, 1), (7, 2)]),
    ("j61_d2m18",  set(range(8, 17)), 18, 759.75, [(6, 1), (6, 2), (7, 1), (7, 2)]),
    ("a15_d2m18",  set(range(8, 16)), 18, 756.75, [(6, 1), (6, 2), (7, 1), (7, 2)]),
    ("a14_d2m18",  set(range(8, 15)), 18, 753.25, [(6, 1), (6, 2), (7, 1), (7, 2)]),
    ("a17_d2m17",  set(range(8, 18)), 17, 758.25, [(6, 1), (6, 2), (7, 2)]),
    ("j61_d2m17",  set(range(8, 17)), 17, 757.25, [(6, 1), (6, 2)]),
    ("a15_d2m17",  set(range(8, 16)), 17, 754.25, [(6, 2), (7, 2)]),
    ("a14_d2m17",  set(range(8, 15)), 17, 750.75, [(6, 1), (6, 2)]),
]

for tag, ajs, mux_u, fT, tests in SWEEP:
    db = load_or_build(tag, ajs, mux_u)
    for L, ub in tests:
        eval_with_both_deltas(tag, db, fT, L, ub, results)

# Also re-test aall_dm1_s_1ms_n13v0_e13 (749.75 T!) and a14_d2base (755.25 T!) with min(m0, m1) delta!
print("\n--- Re-testing aall_dm1_s1ms (749.75 T) & a14_d2base (755.25 T) & a17_d2base (762.75 T) with min(m0,m1) delta ---", flush=True)
eval_with_both_deltas("aall_dm1_s1ms", np.load(HERE / "p_aall_dm1_s_1ms_n13v0_e13.npy", mmap_mode="r"), 749.75, 6, 0, results, clamp0=True)
eval_with_both_deltas("aall_dm1_s1ms", np.load(HERE / "p_aall_dm1_s_1ms_n13v0_e13.npy", mmap_mode="r"), 749.75, 6, 0, results, clamp0=False)
eval_with_both_deltas("a14_d2base",    np.load(HERE / "p_f5_a14_d2base.npy", mmap_mode="r"),             755.25, 6, 1, results)
eval_with_both_deltas("a14_d2base",    np.load(HERE / "p_f5_a14_d2base.npy", mmap_mode="r"),             755.25, 7, 1, results)
eval_with_both_deltas("a17_d2base",    np.load(HERE / "p_f5_a17_d2base.npy", mmap_mode="r"),             762.75, 7, 1, results)

# Quick L=8 check on aall_d2m18!
print("\n--- Quick L=8 check on aall_d2m18 (761.75 T!) ---", flush=True)
db_m18 = load_or_build("aall_d2m18", set(range(8, 19)), 18)
for ub in (1, 2, 3):
    eval_with_both_deltas("aall_d2m18_L8", db_m18, 761.75, 8, ub, results)

results.sort(key=lambda r: r["outer_T"])
print("\n" + "=" * 100)
print(f"GRAND LEADERBOARD ({len(results)} VERIFIED ALL-3.13M CHAMPIONS)")
print("=" * 100)
for r in results[:20]:
    print(f"  L={r['L']} ub={r['ub']:+d} ({r['dname']:3s}) | {r['tag']:22s} | f={r['front_T']:6.2f} ph={r['ph_T']:6.3f} OUT={r['outer_T']:8.3f} BUD={r['budget_T']:6.3f} | rel={r['rel_M']/1e6:5.2f}M fin={r['fin_M']/1e6:5.2f}M H={r['H_real']} C={r['C_real']} sc={r['sc']}")

(HERE / "d2m18_d2m17_centered_leaderboard.json").write_text(json.dumps(results, indent=2))
