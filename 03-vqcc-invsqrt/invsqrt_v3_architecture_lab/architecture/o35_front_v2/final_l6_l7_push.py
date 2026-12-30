# SPDX-License-Identifier: Apache-2.0
"""Final surgical full-3,133,452-input sweep with 100% EXACT wire-counted gate-level frontend costs!
  1. L=7 sub-1500 T hunt: a15_d2base (758.75 T!), k9_16_d2base (759.75 T!), k9_15_d2base (756.75 T!),
     j61_d2m18 (759.75 T!) + ub=0/+1/+2!
  2. L=6 sub-1492 T hunt: a13_d2m18 (750.25 T!), k9_14_d2m18 (751.25 T!), k9_15_d2m18 (754.75 T!),
     k10_16_d2m18 (753.25 T!), k10_15_d2m18 (750.25 T!),
     j61_dm1_s1ms (747.75 T!), j61_dm1_1mss (747.75 T!) with (rel, min, mid) deltas!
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
    w1 = 0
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
        Un = U - (1 - 2 * sj) * (T_val + cin)
        Uw = E._wrap(Un, 21 - j)
        w1 += int(np.sum(Un != Uw))
        U = Uw
        s[j + 1] = (U < 0).astype(np.int64)
        B_acc = (B_acc << 1) | bj
    return s, w1


def div2_dm1_spec(Q, V_in, j12, j13, extm):
    d = 2 * Q + 1; V = V_in.astype(np.int64) << 1
    s = {1: (V < 0).astype(np.int64)}; w2 = 0
    for j in range(1, 20):
        sj = s[j]; sh = 11 - j
        if sh >= 0: T_val = d << (sh + 1); cin = 0; ext = 0
        elif sh == -1:
            T_val = (d >> 1) << 1
            cin = (sj if j12 == "s" else 1 - sj) << 1; ext = 0
        elif sh == -2:
            T_val = (d >> 2) << 1
            cin = (sj if j13 == "s" else 1 - sj) << 1; ext = 0
        else:
            rsh = -(sh + 1); T_val = d >> rsh; cin = (d >> (rsh - 1)) & 1
            ext = (1 ^ s[13] ^ (Q & 1)) if sh == -3 else 0
        Vn = V + ext - (1 - 2 * sj) * (T_val + cin)
        Vw = E._wrap(Vn, max(1, 10 + sh))
        w2 += int(np.sum(Vn != Vw))
        V = Vw; s[j + 1] = (V < 0).astype(np.int64)
    return s, w2


def build_db(tag, ajs, d2_spec):
    path = HERE / f"p_{tag}.npy"
    if path.exists():
        return np.load(path, mmap_mode="r"), (0, 0)
    db = np.empty(N, dtype=[("q", "u1"), ("k", "u1"), ("p", "i4")])
    w1_t = w2_t = 0
    for sl in batches():
        xs = np.arange(sl.start + 1, sl.stop + 1, dtype=np.int64)
        k, _, q, dr = FD.norm_root_full_m(xs, 6, small_n=SN0)
        s1, w1 = div1_mask(q, dr, ajs)
        D = E.div2_dividend_m(s1, 18)
        if isinstance(d2_spec, int):
            z2, _, w2 = div2_partial(q, D, F2=1, mux_upto=d2_spec)
            a8, b9 = 1, 2
        else:
            j12, j13, extm, a8, b9 = d2_spec
            z2, w2 = div2_dm1_spec(q, D, j12, j13, extm)
        w1_t += w1; w2_t += w2
        P = -(z2[1] << 19)
        for jj in range(2, 21): P += (1 - z2[jj]) << (20 - jj)
        P ^= np.where(k == 8, a8, np.where(k == 9, b9, 0))
        db[sl]["k"] = k; db[sl]["q"] = q; db[sl]["p"] = P
    if w1_t == 0 and w2_t == 0:
        np.save(path, db)
        return np.load(path, mmap_mode="r"), (0, 0)
    return None, (w1_t, w2_t)


def eval_3m(tag, db, front_T, L, ub, results_list, clamp0=False):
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

    sol_min, _ = round_lp_fit([w0, w1], [e0, e1], tol, BASE_CFG, allow=False, mask=0)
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
        rec = dict(tag=tag, L=L, ub=ub, clamp0=clamp0, dname=dname, front_T=front_T, ph_T=round(ph, 4),
                   outer_T=round(out_T, 4), budget_T=round(bud, 4), rel_M=m_rel, fin_M=int(mf),
                   H_real=[int(H_r.min()), int(H_r.max())], C_real=[int(C_r.min()), int(C_r.max())],
                   inj=inj, sc=int(sc_rank), c3_cap=int(c3_cap), taps=taps, delta=list(ff["delta"]))
        print(f"  [PASS_3M!!] {tag:22s} L={L} ub={ub:+d} c0={int(clamp0)} ({dname:3s}) | H=[{int(H_r.min())},{int(H_r.max())}] | f={front_T:6.2f} ph={ph:6.3f} OUT={out_T:8.3f} BUD={bud:6.3f} | rel={m_rel/1e6:5.2f}M fin={mf/1e6:5.2f}M sc={sc_rank} ({time.time()-t0:.1f}s)", flush=True)
        results_list.append(rec)
        return rec
    else:
        print(f"  [TAP_FAIL ] {tag:22s} L={L} ub={ub:+d} | rel={m_rel/1e6:+.2f}M ({time.time()-t0:.1f}s)", flush=True)
        return None


results = []
# Exact wire-counted frontend costs:
#   a15_d2base:   761.75 - 3.00 = 758.75 T!
#   a13_d2m18:    761.75 - 9.50 - 2.00 = 750.25 T!
#   k9_16_d2base: 761.75 - 2.00 = 759.75 T!
#   k9_15_d2base: 761.75 - 5.00 = 756.75 T!
#   k9_14_d2m18:  761.75 - 8.50 - 2.00 = 751.25 T!
#   k10_16_d2m18: 761.75 - 6.50 - 2.00 = 753.25 T!
#   j61_dm1_s1ms: 761.75 - 14.00 = 747.75 T!
#   j61_dm1_1mss: 761.75 - 14.00 = 747.75 T!
CANDS = [
    # --- L=7 sub-1500 T hunt! ---
    ("f5_a15_d2base",   set(range(8, 16)),  19, 758.75, [(7, 1, False), (6, 1, False)]),
    ("k9_16_d2base",    set(range(9, 17)),  19, 759.75, [(7, 1, False), (6, 1, False)]),
    ("k9_15_d2base",    set(range(9, 16)),  19, 756.75, [(7, 1, False), (6, 1, False)]),
    # --- L=6 sub-1492 T hunt! ---
    ("a13_d2m18",       set(range(8, 14)),  18, 750.25, [(6, 1, False), (6, 2, False), (6, 0, True)]),
    ("k9_14_d2m18",     set(range(9, 15)),  18, 751.25, [(6, 1, False), (6, 2, False)]),
    ("k10_16_d2m18",    set(range(10, 17)), 18, 753.25, [(6, 1, False), (6, 2, False)]),
    ("j61_dm1_s1ms",    set(range(8, 17)),  ("s", "1ms", "1_s13_v0", 1, 3), 747.75, [(6, 0, True), (6, 0, False), (6, 1, False)]),
    ("j61_dm1_1mss",    set(range(8, 17)),  ("1ms", "s", "1_s13_v0", 1, 3), 747.75, [(6, 0, True), (6, 0, False), (6, 1, False)]),
]

for tag, ajs, d2s, fT, tests in CANDS:
    db, ws = build_db(tag, ajs, d2s)
    if db is None:
        print(f"  SKIP {tag} wraps={ws}", flush=True)
        continue
    for L, ub, c0 in tests:
        eval_3m(tag, db, fT, L, ub, results, clamp0=c0)

results.sort(key=lambda r: r["outer_T"])
print("\n" + "=" * 100)
print(f"FINAL PUSH LEADERBOARD ({len(results)} VERIFIED ALL-3.13M CHAMPIONS)")
print("=" * 100)
for r in results:
    print(f"  L={r['L']} ub={r['ub']:+d} c0={int(r['clamp0'])} ({r['dname']:3s}) | {r['tag']:20s} | f={r['front_T']:6.2f} ph={r['ph_T']:6.3f} OUT={r['outer_T']:8.3f} BUD={r['budget_T']:6.3f} | rel={r['rel_M']/1e6:5.2f}M fin={r['fin_M']/1e6:5.2f}M H={r['H_real']} C={r['C_real']} sc={r['sc']}")

(HERE / "final_l6_l7_push.json").write_text(json.dumps(results, indent=2))
