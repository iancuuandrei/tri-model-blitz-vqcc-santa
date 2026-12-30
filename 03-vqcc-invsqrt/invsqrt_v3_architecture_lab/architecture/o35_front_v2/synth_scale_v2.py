# SPDX-License-Identifier: Apache-2.0
"""Synthesize exact compressed SCALE_rev masks (Q1 rank-1, Q2 rank-1 OR 2.5-T stump, LO_PAIR 2-hyperplane)
on 26 signals `p[0..19] + v[0..5]` (all 255 k >= 7 inputs x = 1..255) for our top Track A frontends:
  - a14_d2m18   (753.25 T -> #1 L=6 OUT = 1,494.437 T, BUD = 162.706 T!)
  - a14_d2base  (755.25 T -> #2 L=6 OUT = 1,494.886 T, BUD = 162.256 T!)
  - j61_d2m17   (756.25 T -> #3 L=6 OUT = 1,495.605 T, BUD = 161.538 T!)
  - a15_d2base  (758.75 T -> L=7 OUT = 1,501.881 T, L=6 OUT = 1,496.731 T!)
  - aall_dm1_s1ms (753.75 T -> pure DIV2_dm1 226.50 T!)
"""
from __future__ import annotations
import os
for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import json, random, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ARCH = HERE.parent
for _p in (ARCH/"council58", ARCH/"council58/engine", ARCH/"council58/engine/vendor",
           ARCH/"o35_end", ARCH/"o35_curve", ARCH/"neon58_short", HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import class_opt as CO
from synth_classifiers_v2 import sample_low_weight_on_pos, try_rank1_q2, eval_mask, solve_with_null, pack
from synth_q2_isd import find_sparse_cover_affine
from synth_and_verify_o35_end import _stern_isd_l0


def search_dual_q1_D(X, y_pos, rng, n_u=1500):
    """D-generic dual Q1 search (works for D=27 SCALE_rev and D=30 o35_end)."""
    pos_ix = np.flatnonzero(y_pos == 1)
    neg_ix = np.flatnonzero(y_pos == 0)
    X_pos = X[pos_ix]; X_neg = X[neg_ix]
    D = X.shape[1]; n_pos = len(pos_ix); n_neg = len(neg_ix)
    Xp_cols = [pack(X_pos[:, j]) for j in range(D)]
    Xn_cols = [pack(X_neg[:, j]) for j in range(D)]
    all_n = (1 << n_neg) - 1
    pool = []; seen = set()
    for t in range(n_u):
        tz = (D - 4) if t % 3 == 0 else ((D - 3) if t % 3 == 1 else (D - 5))
        res = sample_low_weight_on_pos(X_pos, Xp_cols, Xn_cols, D, rng, target_zeros=tz)
        if res is None or len(res) != 6:
            continue
        _, um, vp, vn, wp, wn = res
        if wp > 22 or wp == 0 or um in seen:
            continue
        seen.add(um); pool.append((wp, wn, um, vp, vn))
    pool.sort(key=lambda x: x[1] - 4 * x[0], reverse=True)
    top_pool = pool[:350]
    best_q1 = []
    for i in range(len(top_pool)):
        wp1, wn1, u_m, vp1, vn1 = top_pool[i]
        for j in range(i + 1, len(top_pool)):
            wp2, wn2, v_m, vp2, vn2 = top_pool[j]
            if (vp1 & vp2) != 0 or wp1 + wp2 > D + 2:
                continue
            su = [k for k in range(n_pos) if (vp1 >> k) & 1]
            sv = [k for k in range(n_pos) if (vp2 >> k) & 1]
            Xm = np.vstack([X_pos[su], X_pos[sv]])
            ym = np.array([1] * len(su) + [0] * len(sv), dtype=np.uint8)
            sol_la, nulls_la = solve_with_null(Xm, ym)
            if sol_la is None:
                continue
            k = len(nulls_la)
            base_la = 0; m = sol_la
            while m:
                lsb = m & -m; base_la ^= Xn_cols[lsb.bit_length() - 1]; m ^= lsb
            n_la_vecs = []
            for nm in nulls_la:
                vv = 0; m = nm
                while m:
                    lsb = m & -m; vv ^= Xn_cols[lsb.bit_length() - 1]; m ^= lsb
                n_la_vecs.append(vv)
            best_kills = -1; best_lam = sol_la
            lim = (1 << k) if k <= 8 else 128
            for step in range(lim):
                cm = step if k <= 8 else rng.getrandbits(k)
                vla = base_la; lam = sol_la
                for bi in range(k):
                    if (cm >> bi) & 1:
                        vla ^= n_la_vecs[bi]; lam ^= nulls_la[bi]
                kills = (((all_n ^ vla) & vn1) | (vla & vn2)).bit_count()
                if kills > best_kills:
                    best_kills = kills; best_lam = lam
            surv = n_neg - best_kills
            # Q1 = ~((~La & U) | (La & V)) = 1 ^ U ^ (La & (U ^ V))
            l0 = u_m ^ 1; lb = u_m ^ v_m
            best_q1.append((surv, best_lam, l0, lb))
    best_q1.sort(key=lambda x: x[0])
    return best_q1


def build_X27(db255):
    p = db255["p"].astype(np.int64)
    v = db255["q"].astype(np.int64) - 64
    k = db255["k"].astype(np.int64)
    X = np.zeros((255, 27), dtype=np.uint8)
    X[:, 0] = 1
    for i in range(20):
        X[:, 1 + i] = (p >> i) & 1
    for i in range(6):
        X[:, 21 + i] = (v >> i) & 1
    return X, k


def synth_lo_pair(X63, y9, rng):
    """Find exact 2-hyperplane intersection L1 & L2 == y9 on the 63 k>=8 rows (bit0=const, bit1..26=sigs)."""
    E_idx = [i for i in range(len(y9)) if y9[i] == 1]
    G_idx = [i for i in range(len(y9)) if y9[i] == 0]
    for _ in range(40):
        cov = find_sparse_cover_affine(X63, E_idx, G_idx, rng, n_samples=32)
        for av, l1_m, _ in cov:
            l1_v = eval_mask(X63, l1_m)
            ix1 = np.flatnonzero(l1_v == 1)
            l2_m, _ = solve_with_null(X63[ix1], y9[ix1])
            if l2_m is not None:
                if np.array_equal(l1_v & eval_mask(X63, l2_m), y9):
                    return int(l1_m), int(l2_m)
    raise RuntimeError("Failed to find 2-hyperplane LO_PAIR!")


def synth_one(name, path, seed=20261230):
    t0 = time.time()
    db255 = np.load(path, mmap_mode="r")[:255]
    X, k = build_X27(db255)
    D = X.shape[1]
    y_hi = (k >= 8).astype(np.uint8)
    m63 = (k >= 8)
    X63 = X[m63]
    y9 = (k[m63] == 9).astype(np.uint8)
    rng = random.Random(seed)
    lo1_m, lo2_m = synth_lo_pair(X63, y9, rng)
    assert np.array_equal(eval_mask(X63, lo1_m) & eval_mask(X63, lo2_m), y9)
    q1_masks = q2_stump = q2_type = None
    for round_i, n_u in enumerate((1200, 2500)):
        best_q1 = search_dual_q1_D(X, y_hi, rng, n_u=n_u)
        unique_q1 = []
        seen = set()
        for item in best_q1:
            surv, la, l0, lb = item[:4]
            q1_v = eval_mask(X, l0) ^ (eval_mask(X, la) & eval_mask(X, lb))
            key = q1_v.tobytes()
            if key not in seen:
                seen.add(key); unique_q1.append((surv, la, l0, lb))

        # First check Rank-1 Q2 on top 15 Q1s (saves -1.50 T in SCALE_rev if found!)
        if round_i == 0:
            for surv, la, l0, lb in unique_q1[:15]:
                q1_v = eval_mask(X, l0) ^ (eval_mask(X, la) & eval_mask(X, lb))
                s_ix = np.flatnonzero(q1_v == 1)
                r1 = try_rank1_q2(X[s_ix], y_hi[s_ix], rng, n_trials=400)
                if r1 is not None:
                    q1_masks = (int(l0), int(la), int(lb))
                    q2_stump = (int(r1[1]), int(r1[0]), int(r1[2]), 0, 0)
                    q2_type = "rank1"
                    break
            if q1_masks is not None:
                break

        # Next: nested Stern ISD 2.5-T stump Q2
        for idx, (surv, la, l0, lb) in enumerate(unique_q1[:20]):
            q1_v = eval_mask(X, l0) ^ (eval_mask(X, la) & eval_mask(X, lb))
            s_ix = np.flatnonzero(q1_v == 1)
            Xs = X[s_ix]; ys = y_hi[s_ix]
            le = _stern_isd_l0(Xs, ys, rng, n_solves=400, k_pick=18, keep_thresh=38)
            if not le:
                continue
            for ec, l0_base, eb in le[:15]:
                if ec > D - 1:
                    break
                E_idx = [bi for bi in range(len(s_ix)) if (eb >> bi) & 1]
                G_idx = [bi for bi in range(len(s_ix)) if not ((eb >> bi) & 1)]
                cov = find_sparse_cover_affine(Xs, E_idx, G_idx, rng, n_samples=20)
                if not cov:
                    continue
                for av, wm, _ in cov:
                    if ec + av > 80:
                        break
                    w1_ix = np.flatnonzero(eval_mask(Xs, wm) == 1)
                    Xw = Xs[w1_ix]
                    y_res = ys[w1_ix] ^ eval_mask(Xw, l0_base)
                    le2 = _stern_isd_l0(Xw, y_res, rng, n_solves=250, k_pick=min(18, len(w1_ix)-1), keep_thresh=24)
                    for ec2, l0_m, eb2 in le2[:15]:
                        if ec2 > D - 1:
                            break
                        if ec2 == 0:
                            q1_masks = (int(l0), int(la), int(lb))
                            q2_stump = (int(l0_base), int(wm), int(l0_m), 0, 0)
                            q2_type = "rank1"
                            break
                        E2 = [bi for bi in range(len(w1_ix)) if (eb2 >> bi) & 1]
                        G2 = [bi for bi in range(len(w1_ix)) if not ((eb2 >> bi) & 1)]
                        c2 = find_sparse_cover_affine(Xw, E2, G2, rng, n_samples=16)
                        for av2, la_m, _ in c2:
                            if ec2 + av2 > D + 4:
                                break
                            a1_ix = np.flatnonzero(eval_mask(Xw, la_m) == 1)
                            y_res2 = y_res[a1_ix] ^ eval_mask(Xw[a1_ix], l0_m)
                            lb_m, _ = solve_with_null(Xw[a1_ix], y_res2)
                            if lb_m is not None:
                                q1_masks = (int(l0), int(la), int(lb))
                                q2_stump = (int(l0_base), int(wm), int(l0_m), int(la_m), int(lb_m))
                                q2_type = "stump"
                                break
                        if q1_masks is not None: break
                    if q1_masks is not None: break
                if q1_masks is not None: break
            if q1_masks is not None: break
        if q1_masks is not None: break

    assert q1_masks is not None and q2_stump is not None, f"Failed Q2 for {name}"
    qL0, qA, qB = q1_masks
    q1_v = eval_mask(X, qL0) ^ (eval_mask(X, qA) & eval_mask(X, qB))
    L0b, wm, L1m, Lam, Lbm = q2_stump
    if Lam == 0 and Lbm == 0:
        q2_v = eval_mask(X, L0b) ^ (eval_mask(X, wm) & eval_mask(X, L1m))
    else:
        q2_v = eval_mask(X, L0b) ^ (eval_mask(X, wm) & (eval_mask(X, L1m) ^ (eval_mask(X, Lam) & eval_mask(X, Lbm))))
    assert np.array_equal(q1_v & q2_v, y_hi), f"Q1 & Q2 mismatch on {name}!"
    print(f"  [OK] {name:16s} | q2_type={q2_type:6s} | Q1={q1_masks} | Q2={q2_stump} | LO={(lo1_m, lo2_m)} ({time.time()-t0:.1f}s)", flush=True)
    return dict(q2_type=q2_type, Q1=list(q1_masks), Q2=list(q2_stump), LO=[lo1_m, lo2_m])


out = {}
for name, path in [
    ("a14_d2m18",     HERE / "p_a14_d2m18.npy"),
    ("a14_d2base",    HERE / "p_f5_a14_d2base.npy"),
    ("j61_d2m17",     HERE / "p_j61_d2m17.npy"),
    ("a15_d2base",    HERE / "p_f5_a15_d2base.npy"),
    ("aall_dm1_s1ms", HERE / "p_aall_dm1_s_1ms_n13v0_e13.npy"),
]:
    if path.exists():
        out[name] = synth_one(name, path)

(HERE / "scale_masks_v2.json").write_text(json.dumps(out, indent=2))
print("Saved scale_masks_v2.json!", flush=True)
