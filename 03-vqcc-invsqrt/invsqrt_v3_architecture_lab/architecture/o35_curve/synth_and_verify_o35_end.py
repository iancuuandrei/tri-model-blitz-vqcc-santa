# SPDX-License-Identifier: Apache-2.0
"""Synthesize exact 255-row o35_end backend scale masks (Q1, Q2_stump, P8), emit H(T) .npy arrays,
build exact 500.50 T o35_end backend KMX circuits, and run EXHAUSTIVE 3,133,452-input two-block
Q35 bridge + QHDL BitSim + symbolic HMR proofs (`branches.proof_batch`, residual_signs == 0)
joining `j61_front_opt.kmx` (761.75 T) + P->U(H(T)) + `o35_end` (500.50 T)!
"""
from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
if "QHDL_SCRIPTS" not in os.environ:
    _qhdl_default = "D:/tri-model-blitz/00-alphaevolve-arena/research/sota_repos/manwithacat-tools/scripts"
    if os.path.isdir(_qhdl_default):
        os.environ["QHDL_SCRIPTS"] = _qhdl_default

import hashlib
import json
import random
import sys
import time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
COUNCIL = HERE.parent / "council58"
O35_END = HERE.parent / "o35_end"
SHORT = HERE.parent / "neon58_short"
for _p in (HERE, COUNCIL, COUNCIL / "engine", COUNCIL / "engine/vendor", O35_END, SHORT):
    _s = str(_p)
    if _s not in sys.path:
        sys.path.insert(0, _s)

import core
import short_end
import short_audit as SA
import endpoint
import o35_end
import o35_router
import explore_short as E
import test_centered as T
from short_body import inputs as body_inputs
from audit_cost import count as audit_count
from branches import proof_batch, B
from synth_classifiers_v2 import search_dual_q1, try_rank1_q2, eval_mask, pack, solve_with_null
from synth_q2_isd import find_sparse_cover_affine
from prefix import solve as gf2_solve
from screen_v2 import z_bits, folded_square_trunc
from verify_full_domain_taps import load_front_db, eval_cubic_unclamped
from explore_sweet_spots import folded_square_partial_h
from verify_sweet_spots_v2 import eval_milp_cubic

N = SA.N  # 3,133,452


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def extract_bitsim(s, ws):
    y = np.zeros(s.n, dtype=np.int64)
    for i, w in enumerate(ws):
        y |= B.unpack_bits(s.q[w], s.n).astype(np.int64) << i
    return y


def signed_val(x, n):
    return (x ^ (1 << (n - 1))) - (1 << (n - 1))


def reconstruct_tables(rec):
    """Reconstruct exact (t_grid, f_even, f_par, H) from a verified curve record."""
    if "meta" in rec:
        m = rec["meta"]
        L = int(m["L"]); B_bits = int(m["B"]); half_n = 1 << (B_bits - 1); so = 27 - 2 * L
        t_grid = np.arange(-half_n, half_n, dtype=np.int64)
        Z = z_bits(t_grid, B_bits)
        sq, _, _ = folded_square_trunc(Z, B_bits, so, m["D"], max_i=m["max_i"], keep_half=m["keep_half"])
        c3_raw = eval_cubic_unclamped(Z, m["cubic"])
        c3_cap = int(m["c3_cap"])
        ub = int(m["ub"])
        c3 = np.minimum(c3_raw, c3_cap)
        raw = sq + c3 + ub
        f_even = ((raw + 2) & ~3) if m.get("step4", False) else (raw & ~1)
    else:
        L = int(rec["L"]); B_bits = int(rec["B"]); half_n = 1 << (B_bits - 1); so = 27 - 2 * L
        t_grid = np.arange(-half_n, half_n, dtype=np.int64)
        Z = z_bits(t_grid, B_bits)
        sq, _, _, _ = folded_square_partial_h(Z, B_bits, so, int(rec["nh_keep"]), max_i=int(rec["max_i"]))
        c3_raw = eval_milp_cubic(Z, rec["cubic_spec"])
        c3_cap = int(rec["c3_cap"])
        ub = int(rec["ub"])
        c3 = np.minimum(c3_raw, c3_cap) if c3_cap < 900 else c3_raw
        f_even = (sq + c3 + ub) & ~1
    f_par = f_even + (t_grid & 1)
    H = f_even >> 1
    return L, B_bits, t_grid, f_even, f_par, H


def compute_curve_data(db, f_par, L, B_bits, cnot_list, sl):
    """Exact equivalent of short_end.data(cfg, sl) for arbitrary (db, f_par, L, cnot)."""
    half_n = 1 << (B_bits - 1)
    d0 = db[sl]
    p = d0["p"].astype(np.int64)
    k = d0["k"].astype(np.int64)
    v = d0["q"].astype(np.int64) - 64
    u = 2 * p + f_par[(p >> L) + half_n]
    keys, A = body_inputs(d0, u & ~1)
    selected = [keys.index(tuple(b)) for b in cnot_list]
    if selected:
        actual = u ^ np.bitwise_xor.reduce(A[:, selected], 1)
    else:
        actual = u
    y, r = E.main_m(64 + v, actual, 6)
    return u, v, k, y, r


def _fast_seeded_low_err_l0(Xs, ys, rng, n_seeds=2048):
    """Vectorized 1-bit + 2-bit coordinate-descent ISD for low-error affine L0_base on M <= 192 rows, D=30."""
    M, D = Xs.shape
    assert M <= 192
    cols_int = [pack(Xs[:, j]) for j in range(D)]
    yt_int = pack(ys)

    # Pack into 3 uint64 words (covers up to 192 rows!)
    w0 = np.zeros(D, dtype=np.uint64)
    w1 = np.zeros(D, dtype=np.uint64)
    w2 = np.zeros(D, dtype=np.uint64)
    for j in range(D):
        c = cols_int[j]
        w0[j] = np.uint64(c & 0xFFFFFFFFFFFFFFFF)
        w1[j] = np.uint64((c >> 64) & 0xFFFFFFFFFFFFFFFF)
        w2[j] = np.uint64((c >> 128) & 0xFFFFFFFFFFFFFFFF)
    y0 = np.uint64(yt_int & 0xFFFFFFFFFFFFFFFF)
    y1 = np.uint64((yt_int >> 64) & 0xFFFFFFFFFFFFFFFF)
    y2 = np.uint64((yt_int >> 128) & 0xFFFFFFFFFFFFFFFF)

    masks = np.empty(n_seeds, dtype=np.uint32)
    k_pick = min(D - 2, M - 1)
    all_idx = list(range(M))
    for s in range(n_seeds):
        samp = rng.sample(all_idx, k_pick)
        sm = 0
        for idx in samp:
            sm |= 1 << idx
        m = gf2_solve([c & sm for c in cols_int], yt_int & sm)
        if m is None:
            m = rng.getrandbits(D)
        masks[s] = np.uint32(m)

    e0 = np.full(n_seeds, y0, dtype=np.uint64)
    e1 = np.full(n_seeds, y1, dtype=np.uint64)
    e2 = np.full(n_seeds, y2, dtype=np.uint64)
    for j in range(D):
        on = ((masks >> np.uint32(j)) & np.uint32(1)).astype(bool)
        e0[on] ^= w0[j]; e1[on] ^= w1[j]; e2[on] ^= w2[j]
    ec = (np.bitwise_count(e0).astype(np.int32)
          + np.bitwise_count(e1).astype(np.int32)
          + np.bitwise_count(e2).astype(np.int32))

    # 1-bit vectorized descent
    for _ in range(12):
        changed = False
        for j in range(D):
            n0 = e0 ^ w0[j]; n1 = e1 ^ w1[j]; n2 = e2 ^ w2[j]
            nec = (np.bitwise_count(n0).astype(np.int32)
                   + np.bitwise_count(n1).astype(np.int32)
                   + np.bitwise_count(n2).astype(np.int32))
            imp = nec < ec
            if np.any(imp):
                e0[imp] = n0[imp]; e1[imp] = n1[imp]; e2[imp] = n2[imp]; ec[imp] = nec[imp]
                masks[imp] ^= np.uint32(1 << j)
                changed = True
        if not changed:
            break

    # 2-bit vectorized descent on top 256!
    top = np.argsort(ec)[:256]
    m_t = masks[top].copy(); t0 = e0[top].copy(); t1 = e1[top].copy(); t2 = e2[top].copy(); ec_t = ec[top].copy()
    for _ in range(3):
        ch = False
        for a in range(D):
            for b in range(a + 1, D):
                n0 = t0 ^ w0[a] ^ w0[b]; n1 = t1 ^ w1[a] ^ w1[b]; n2 = t2 ^ w2[a] ^ w2[b]
                nec = (np.bitwise_count(n0).astype(np.int32)
                       + np.bitwise_count(n1).astype(np.int32)
                       + np.bitwise_count(n2).astype(np.int32))
                imp = nec < ec_t
                if np.any(imp):
                    t0[imp] = n0[imp]; t1[imp] = n1[imp]; t2[imp] = n2[imp]; ec_t[imp] = nec[imp]
                    m_t[imp] ^= np.uint32((1 << a) | (1 << b))
                    ch = True
        if not ch:
            break

    order = np.argsort(ec_t)
    out = []
    seen = set()
    for i in order:
        lm = int(m_t[i])
        if lm not in seen:
            seen.add(lm)
            err_bits = int(t0[i]) | (int(t1[i]) << 64) | (int(t2[i]) << 128)
            out.append((int(ec_t[i]), lm, err_bits))
    return out


def _fast_synth_stump(Xs, ys, rng, n_seeds=2048):
    """Fast vectorized ISD synthesis of 2-prod stump Q2 = L0_base ^ (w & (L0 ^ (La & Lb))) on (Xs, ys)."""
    M, D = Xs.shape
    low_err = _fast_seeded_low_err_l0(Xs, ys, rng, n_seeds=n_seeds)
    print(f"      fast ISD on {M} rows: best |E| = {[x[0] for x in low_err[:10]]}", flush=True)
    for ec, l0_base, err_bits in low_err[:30]:
        if ec > D - 1:
            continue
        E_idx = [i for i in range(M) if (err_bits >> i) & 1]
        G_idx = [i for i in range(M) if not ((err_bits >> i) & 1)]
        covers = find_sparse_cover_affine(Xs, E_idx, G_idx, rng, n_samples=24)
        if not covers:
            continue
        best_av = covers[0][0]
        if ec + best_av > 74:
            continue
        print(f"        L0 |E|={ec:2d} -> best |w=1|={ec+best_av:2d} (extra={best_av})", flush=True)
        for av_w, wm, _ in covers:
            if ec + av_w > 74:
                break
            w_val = eval_mask(Xs, wm)
            w1_ix = np.flatnonzero(w_val == 1)
            y_res = ys[w1_ix] ^ eval_mask(Xs[w1_ix], l0_base)
            # Check exact affine (Rank-1 Q2!) first
            f_sol, _ = solve_with_null(Xs[w1_ix], y_res)
            if f_sol is not None:
                # Represent Rank-1 as stump with La=0 (or return stump with w, L0=f_sol, La=0, Lb=0)
                return dict(L0_base=l0_base, w=wm, L0=f_sol, La=0, Lb=0, E_size=ec, w1_size=len(w1_ix))
            # Check 2-prod stump via fast seeded L0 on w1_ix + sparse cover + linear solve!
            sub_low = _fast_seeded_low_err_l0(Xs[w1_ix], y_res, rng, n_seeds=512)
            for ec2, l0_m, err2_bits in sub_low[:25]:
                if ec2 > D - 1:
                    continue
                if ec2 == 0:
                    return dict(L0_base=l0_base, w=wm, L0=l0_m, La=0, Lb=0, E_size=ec, w1_size=len(w1_ix))
                E2 = [i for i in range(len(w1_ix)) if (err2_bits >> i) & 1]
                G2 = [i for i in range(len(w1_ix)) if not ((err2_bits >> i) & 1)]
                c2 = find_sparse_cover_affine(Xs[w1_ix], E2, G2, rng, n_samples=16)
                for av2, la_m, _ in c2:
                    if ec2 + av2 > D + 4:
                        break
                    a_val = eval_mask(Xs[w1_ix], la_m)
                    a1_ix = np.flatnonzero(a_val == 1)
                    y_res2 = y_res[a1_ix] ^ eval_mask(Xs[w1_ix[a1_ix]], l0_m)
                    lb_m, _ = solve_with_null(Xs[w1_ix[a1_ix]], y_res2)
                    if lb_m is not None:
                        q2 = eval_mask(Xs, l0_base) ^ (
                            eval_mask(Xs, wm) & (eval_mask(Xs, l0_m) ^ (eval_mask(Xs, la_m) & eval_mask(Xs, lb_m)))
                        )
                        assert np.array_equal(q2, ys)
                        print(f"        *** HIT 2-PROD STUMP Q2!! (|E|={ec}, |w=1|={len(w1_ix)}, |E2|={ec2}, |a=1|={len(a1_ix)}) ***", flush=True)
                        return dict(L0_base=l0_base, w=wm, L0=l0_m, La=la_m, Lb=lb_m, E_size=ec, w1_size=len(w1_ix))
            # Also try random rank-1 split fallback on w1_ix
            res_r1 = try_rank1_q2(Xs[w1_ix], y_res, rng, n_trials=2000)
            if res_r1 is not None:
                la_m, l0_m, lb_m, _ = res_r1
                return dict(L0_base=l0_base, w=wm, L0=l0_m, La=la_m, Lb=lb_m, E_size=ec, w1_size=len(w1_ix))
    return None


def _stern_isd_l0(Xs, ys, rng, n_solves=500, k_pick=20, keep_thresh=38):
    """Ultra-fast Stern-style vectorized ISD (k_pick exact fit + 2^(D-k_pick) nullspace enum + 1/2-bit descent)."""
    M, D = Xs.shape
    assert M <= 192
    k_pick = min(k_pick, M - 1)
    cols_int = [pack(Xs[:, j]) for j in range(D)]
    yt_int = pack(ys)
    w0 = np.array([c & 0xFFFFFFFFFFFFFFFF for c in cols_int], dtype=np.uint64)
    w1 = np.array([(c >> 64) & 0xFFFFFFFFFFFFFFFF for c in cols_int], dtype=np.uint64)
    w2 = np.array([(c >> 128) & 0xFFFFFFFFFFFFFFFF for c in cols_int], dtype=np.uint64)
    y0 = np.uint64(yt_int & 0xFFFFFFFFFFFFFFFF)
    y1 = np.uint64((yt_int >> 64) & 0xFFFFFFFFFFFFFFFF)
    y2 = np.uint64((yt_int >> 128) & 0xFFFFFFFFFFFFFFFF)
    all_idx = list(range(M))

    def eval3(mask):
        a0 = np.uint64(0); a1 = np.uint64(0); a2 = np.uint64(0)
        m = mask
        while m:
            lsb = m & -m; j = lsb.bit_length() - 1
            a0 ^= w0[j]; a1 ^= w1[j]; a2 ^= w2[j]; m ^= lsb
        return a0, a1, a2

    best_pool = {}
    for _ in range(n_solves):
        sub = rng.sample(all_idx, k_pick)
        sol, nulls = solve_with_null(Xs[sub], ys[sub])
        if sol is None:
            continue
        kn = min(len(nulls), 10)
        s0, s1, s2 = eval3(sol)
        e0 = np.array([s0 ^ y0], dtype=np.uint64)
        e1 = np.array([s1 ^ y1], dtype=np.uint64)
        e2 = np.array([s2 ^ y2], dtype=np.uint64)
        ms = np.array([sol], dtype=np.uint32)
        for bi in range(kn):
            nm = nulls[bi]
            n0, n1, n2 = eval3(nm)
            e0 = np.concatenate([e0, e0 ^ n0])
            e1 = np.concatenate([e1, e1 ^ n1])
            e2 = np.concatenate([e2, e2 ^ n2])
            ms = np.concatenate([ms, ms ^ np.uint32(nm)])
        ec = (np.bitwise_count(e0).astype(np.int32)
              + np.bitwise_count(e1).astype(np.int32)
              + np.bitwise_count(e2).astype(np.int32))
        good = np.flatnonzero(ec <= keep_thresh)
        for idx in good:
            lm = int(ms[idx])
            if lm not in best_pool:
                best_pool[lm] = (int(ec[idx]), int(e0[idx]) | (int(e1[idx]) << 64) | (int(e2[idx]) << 128))
    if not best_pool:
        return []

    items = sorted(best_pool.items(), key=lambda kv: kv[1][0])[:384]
    m_t = np.array([kv[0] for kv in items], dtype=np.uint32)
    t0 = np.array([kv[1][1] & 0xFFFFFFFFFFFFFFFF for kv in items], dtype=np.uint64)
    t1 = np.array([(kv[1][1] >> 64) & 0xFFFFFFFFFFFFFFFF for kv in items], dtype=np.uint64)
    t2 = np.array([(kv[1][1] >> 128) & 0xFFFFFFFFFFFFFFFF for kv in items], dtype=np.uint64)
    ec_t = np.array([kv[1][0] for kv in items], dtype=np.int32)

    for _ in range(10):
        ch = False
        for j in range(D):
            n0 = t0 ^ w0[j]; n1 = t1 ^ w1[j]; n2 = t2 ^ w2[j]
            nec = (np.bitwise_count(n0).astype(np.int32)
                   + np.bitwise_count(n1).astype(np.int32)
                   + np.bitwise_count(n2).astype(np.int32))
            imp = nec < ec_t
            if np.any(imp):
                t0[imp] = n0[imp]; t1[imp] = n1[imp]; t2[imp] = n2[imp]; ec_t[imp] = nec[imp]
                m_t[imp] ^= np.uint32(1 << j); ch = True
        if not ch:
            break
    for _ in range(2):
        ch = False
        for a in range(D):
            for b in range(a + 1, D):
                n0 = t0 ^ w0[a] ^ w0[b]; n1 = t1 ^ w1[a] ^ w1[b]; n2 = t2 ^ w2[a] ^ w2[b]
                nec = (np.bitwise_count(n0).astype(np.int32)
                       + np.bitwise_count(n1).astype(np.int32)
                       + np.bitwise_count(n2).astype(np.int32))
                imp = nec < ec_t
                if np.any(imp):
                    t0[imp] = n0[imp]; t1[imp] = n1[imp]; t2[imp] = n2[imp]; ec_t[imp] = nec[imp]
                    m_t[imp] ^= np.uint32((1 << a) | (1 << b)); ch = True
        if not ch:
            break
    order = np.argsort(ec_t)
    out = []; seen = set()
    for i in order:
        lm = int(m_t[i])
        if lm not in seen:
            seen.add(lm)
            out.append((int(ec_t[i]), lm, int(t0[i]) | (int(t1[i]) << 64) | (int(t2[i]) << 128)))
    return out


def synth_o35_end_masks_for_curve(db, f_par, L, B_bits, cnot_list, seed=20261231):
    """Synthesize exact 255-row o35_end backend scale masks (Q1, Q2_stump, P8) using
    dual (U,V)->La Q1 search + nested Stern ISD (outer L0_base + inner rank-1 stump)!"""
    u, v, k, y, r = compute_curve_data(db, f_par, L, B_bits, cnot_list, slice(0, 255))
    assert int(np.min(k)) == 7 and int(np.sum(k >= 8)) == 63 and int(np.sum(k == 9)) == 12
    cols = [(w >> b) & 1 for w, nb in [(y, 25), (v, 2), (r, 2)] for b in range(nb)]
    X = np.column_stack([np.ones(255, dtype=np.uint8)] + [np.asarray(col, dtype=np.uint8) for col in cols])
    yk8 = (k >= 8).astype(np.uint8)
    D = X.shape[1]
    rng = random.Random(seed)

    q1_masks = q2_stump = None
    for round_i, n_u in enumerate((1500, 3000)):
        best_q1 = search_dual_q1(X, yk8, rng, n_u=n_u)
        unique_q1 = []
        seen = set()
        for item in best_q1:
            surv, la, l0, lb = item[:4]
            q1_v = eval_mask(X, l0) ^ (eval_mask(X, la) & eval_mask(X, lb))
            key = q1_v.tobytes()
            if key not in seen:
                seen.add(key)
                unique_q1.append(item)

        for idx, item in enumerate(unique_q1[:25]):
            surv, la, l0, lb = item[:4]
            q1_v = eval_mask(X, l0) ^ (eval_mask(X, la) & eval_mask(X, lb))
            s_ix = np.flatnonzero(q1_v == 1)
            Xs = X[s_ix]; ys = yk8[s_ix]
            le = _stern_isd_l0(Xs, ys, rng, n_solves=500 if round_i == 0 else 800, k_pick=20, keep_thresh=38)
            if not le:
                continue
            print(f"    R{round_i} Q1 #{idx:2d} (surv={surv}, M={len(s_ix)}): best |E|={[x[0] for x in le[:8]]}", flush=True)
            for ec, l0_base, eb in le[:20]:
                if ec > D - 1:
                    break
                E_idx = [bi for bi in range(len(s_ix)) if (eb >> bi) & 1]
                G_idx = [bi for bi in range(len(s_ix)) if not ((eb >> bi) & 1)]
                cov = find_sparse_cover_affine(Xs, E_idx, G_idx, rng, n_samples=20)
                if not cov:
                    continue
                for av, wm, _ in cov:
                    w_tot = ec + av
                    if w_tot > 82:
                        break
                    w1_ix = np.flatnonzero(eval_mask(Xs, wm) == 1)
                    Xw = Xs[w1_ix]
                    y_res = ys[w1_ix] ^ eval_mask(Xw, l0_base)
                    # Nested Stern ISD for inner rank-1 quadratic L0 ^ (La & Lb) on Xw!
                    le2 = _stern_isd_l0(Xw, y_res, rng, n_solves=250, k_pick=20, keep_thresh=24)
                    for ec2, l0_m, eb2 in le2[:20]:
                        if ec2 > D - 1:
                            break
                        if ec2 == 0:
                            q1_masks = (int(l0), int(la), int(lb))
                            q2_stump = (int(l0_base), int(wm), int(l0_m), 0, 0)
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
                                print(f"      *** HIT STUMP!! Q1#{idx} |E|={ec}, |w=1|={len(w1_ix)}, |E2|={ec2}, |La=1|={len(a1_ix)} ***", flush=True)
                                break
                        if q1_masks is not None:
                            break
                    if q1_masks is not None:
                        break
                if q1_masks is not None:
                    break
            if q1_masks is not None:
                break
        if q1_masks is not None:
            break
    assert q1_masks is not None and q2_stump is not None, "Failed to synthesize Q1 & Q2_stump!"

    p8_res = try_rank1_q2(X[:63], (k[:63] == 8).astype(np.uint8), rng, n_trials=25000)
    assert p8_res is not None, "Failed to synthesize rank-1 P8!"
    p8_masks = (int(p8_res[1]), int(p8_res[0]), int(p8_res[2]))

    # Independent verification on all 255 rows!
    q1_l0, q1_la, q1_lb = q1_masks
    q1_v = eval_mask(X, q1_l0) ^ (eval_mask(X, q1_la) & eval_mask(X, q1_lb))
    l0_b, w2_m, l0_m, la_m, lb_m = q2_stump
    q2_v = eval_mask(X, l0_b) ^ (eval_mask(X, w2_m) & (eval_mask(X, l0_m) ^ (eval_mask(X, la_m) & eval_mask(X, lb_m))))
    assert np.array_equal(q1_v & q2_v, yk8), "Q1 & Q2_stump mismatch!"
    p8_l0, p8_la, p8_lb = p8_masks
    p8_v = eval_mask(X[:63], p8_l0) ^ (eval_mask(X[:63], p8_la) & eval_mask(X[:63], p8_lb))
    assert np.array_equal(p8_v, (k[:63] == 8).astype(np.uint8)), "P8 mismatch!"
    return q1_masks, q2_stump, p8_masks


def make_o35_end_with_masks(cfg, q1_masks, q2_stump, p8_masks, high_t=False):
    """Build exact 500.50 T o35_end backend using read-only o35_end.expand_opt & o35_router.route."""
    c = short_end.emitter(cfg["cnot"], short_end.prefix)
    v = list(range(23, 29))
    F = list(range(29, 32))
    reg = list(range(23)) + [32]
    undo = c.rev(c.ops)
    parts = c.summary()
    c.extra = []
    c.tag("END")
    ledger = {}

    def mark(key):
        nonlocal t
        ledger[key] = c.toffolis_exp(c.ops[t:])
        t = len(c.ops)

    t = len(c.ops)
    angles = [(1 << (28 + i)) + x for i, x in enumerate(cfg["phase_fit"]["delta"])]
    c.xor(2, core.ONE, *F[:2])
    c.zp(2, angles[0])
    c.xor(2, core.ONE, *F[:2])
    word, restore = endpoint.recode(c, [None] + v, reg)
    mark("digits")

    signals = word + v[:2] + reg[:2]
    flags, close = o35_end.expand_opt(c, F, signals, q1_masks, q2_stump, p8_masks, high_t)
    mark("unscale")

    coeff = dict(mask=[False] * 33, angles=angles, add_t=False, one_direct_t=True)
    keep_tab = not high_t
    if keep_tab:
        k9, t_ab = o35_router.route(c, flags, word, coeff, keep_tab=True)
    else:
        k9 = o35_router.route(c, flags, word, coeff, keep_tab=False)
        t_ab = None
    mark("router")

    close(k9, t_ab=t_ab)
    mark("close")

    restore()
    mark("restore")

    c.ops.extend(undo)
    return c, dict(stages=parts, endpoint=ledger, arithmetic=c.toffolis_exp(), peak=c.peak)


def expected_back_phase(y, k, delta, high_t=False):
    w = T.obs_standard(y, k)
    exp = (w.astype(np.uint64) << 28) + short_end.apply(w, delta).astype(np.uint64)
    if not high_t:
        exp = exp - (((w >> 33) & 1).astype(np.uint64) << 61)
    return exp


def process_and_verify_curve(rec, front_meta, quick=False):
    t0 = time.time()
    name = rec["name"]
    fmode = rec["front_mode"]
    print(f"\n=========================================================================", flush=True)
    print(f"PROCESSING & FULL-DOMAIN BRIDGING: {name} (front={fmode})", flush=True)
    print(f"=========================================================================", flush=True)

    db = load_front_db(fmode)
    L, B_bits, t_grid, f_even, f_par, H = reconstruct_tables(rec)
    half_n = 1 << (B_bits - 1)

    # Save H(T) and f_par(T) arrays!
    h_path = HERE / f"H_{name}.npy"
    fpar_path = HERE / f"fpar_{name}.npy"
    np.save(h_path, H)
    np.save(fpar_path, f_par)

    # Synthesize exact 255-row o35_end masks!
    t_syn = time.time()
    q1_masks, q2_stump, p8_masks = synth_o35_end_masks_for_curve(db, f_par, L, B_bits, rec["cnot"])
    print(f"  Synthesized exact o35_end masks in {time.time()-t_syn:.1f}s!", flush=True)
    print(f"    Q1       = {q1_masks}", flush=True)
    print(f"    Q2_stump = {q2_stump}", flush=True)
    print(f"    P8       = {p8_masks}", flush=True)

    cfg = dict(
        name=name,
        front_mode=fmode,
        L=L,
        B=B_bits,
        cnot=rec["cnot"],
        phase_fit=rec["phase_fit"],
    )
    c_back, doc_back = make_o35_end_with_masks(cfg, q1_masks, q2_stump, p8_masks, high_t=False)
    assert doc_back["peak"] == 35 and abs(doc_back["arithmetic"] - 500.50) < 1e-12, doc_back
    print(f"  Built o35_end backend: arithmetic={doc_back['arithmetic']:.2f} T, peak={doc_back['peak']}, END={doc_back['endpoint']}", flush=True)

    # Emit KMX and audit independently!
    x_wires_back = list(range(21)) + list(range(23, 32))
    kmx_back = HERE / f"o35_end_{name}.kmx"
    kmx_back.write_bytes(core.K.kmx_text(c_back, x_wires_back).encode("ascii"))
    kmx_back_sha = sha256_file(kmx_back)
    aud_back = audit_count(kmx_back)
    assert abs(aud_back["expected"] - 500.50) < 1e-12, aud_back
    assert aud_back["phases"]["arbitrary"] == 33 and len(aud_back["arbitrary_wires"]) <= 4
    assert aud_back["phases"].get("direct_t", 0) == 0 and aud_back["phases"].get("clifford", 0) == 1
    print(f"  audit_cost.count({kmx_back.name}): expected={aud_back['expected']:.2f} T, "
          f"static={aud_back['static']}, HMRs={aud_back['measurements']}, arb=33 on {aud_back['arbitrary_wires']}", flush=True)

    # Multi-seed K.Sim check on x=1..4096 (all k=7,8,9 + k=5,6)!
    u0, v0, k0, y0, _ = compute_curve_data(db, f_par, L, B_bits, rec["cnot"], slice(0, 4096))
    exp0 = expected_back_phase(y0, k0, cfg["phase_fit"]["delta"], high_t=False)
    for seed in (101, 202, 303, 404, 505):
        s = core.K.Sim(len(u0), 35, seed=seed)
        s.set_word(range(21), u0)
        s.set_word(range(23, 29), v0)
        s.set_word(range(29, 32), np.minimum(k0, 7))
        sq = s.q.copy()
        s.run(c_back.ops)
        act = s.ang + (s.sign.astype(np.uint64) << 63)
        assert np.array_equal(sq, s.q) and np.array_equal(act, exp0), f"K.Sim multi-seed fail seed={seed}"
    print("  K.Sim multi-seed HMR check (5 seeds x 4,096 inputs incl. all k=7,8,9): PASS (0 errors)", flush=True)

    # FULL 3,133,452-INPUT TWO-BLOCK BRIDGE + SYMBOLIC HMR PROOF!
    front_kmx = Path(front_meta["kmx_path"])
    pivot = int(front_meta["split_op"])
    p_wires = front_meta["P"]
    v_wires = front_meta["v"]
    k_wires = front_meta["k"]
    free_after = front_meta["free"]
    front_expected = float(front_meta["total_products"])

    first_ops, _, xq, nq = B.load(front_kmx)
    back_ops, _, iq, qi = B.load(kmx_back)
    assert nq == qi == 35

    ref = SA.cache()
    N_lim = 65536 if quick else N
    worst_margin = 1 << 62
    worst_x = 0
    max_ratio = 0.0
    proof_back = None
    tested = 0
    t_br = time.time()
    for start in range(0, N_lim, 262144):
        stop = min(start + 262144, N_lim)
        sl = slice(start, stop)
        x = np.arange(start + 1, stop + 1, dtype=np.int64)

        a = B.BitSim(first_ops, rows=x, num_qubits=nq, x_qubits=xq, outcome="zero")
        a.run(stop=pivot)
        p_obs = signed_val(extract_bitsim(a, p_wires), 20)
        v_obs = extract_bitsim(a, v_wires)
        k_obs = extract_bitsim(a, k_wires)
        assert np.array_equal(p_obs, db[sl]["p"].astype(np.int64))
        assert np.array_equal(v_obs, db[sl]["q"].astype(np.int64) - 64)
        assert np.array_equal(k_obs, np.minimum(7, db[sl]["k"].astype(np.int64)))
        assert not extract_bitsim(a, free_after).any()

        u_val = 2 * p_obs + f_par[(p_obs >> L) + half_n]
        rows_back = (u_val & ((1 << 21) - 1)) | (v_obs << 21) | (k_obs << 27)
        b = B.BitSim(back_ops, rows=rows_back, num_qubits=qi, x_qubits=iq, outcome="zero")
        b.run()
        a.run()
        assert a.x_restored() and a.scratch_clean() and not a.dirty
        assert b.x_restored() and b.scratch_clean() and not b.dirty

        target, tol = SA.reference(x)
        assert np.array_equal(tol, ref[sl]["tol"])
        err = (a.phase_units() + b.phase_units() - target).view(np.int64)
        slack = tol - np.abs(err)
        m_min = int(slack.min())
        if m_min < worst_margin:
            worst_margin = m_min
            worst_x = start + int(slack.argmin()) + 1
        max_ratio = max(max_ratio, float(np.max(np.abs(err) / tol)))

        # Exhaustive symbolic HMR sign proof on backend!
        pr = proof_batch(kmx_back, rows_back, {})
        assert pr.pop("domain") == len(x)
        pr.pop("seconds", None)
        if proof_back is None:
            proof_back = pr
        else:
            assert pr == proof_back, (pr, proof_back)
        tested += len(x)

    assert tested == N_lim and proof_back["residual_signs"] == 0
    if not quick:
        assert worst_margin == int(rec["physical_margin"]), (worst_margin, rec["physical_margin"])
        assert worst_x == int(rec["worst_x"]), (worst_x, rec["worst_x"])

    ph = SA.objective(worst_margin)
    outer_total = front_expected + aud_back["expected"] + ph
    budget_rem = 58000.0 / 35.0 - outer_total
    print(
        f"  EXHAUSTIVE {tested:,}-INPUT TWO-BLOCK BRIDGE + SYMBOLIC HMR PROOF PASSED in {time.time()-t_br:.1f}s!!",
        flush=True,
    )
    print(
        f"    front={front_expected:.2f} + back={aud_back['expected']:.2f} + phase={ph:.3f} = OUTER {outer_total:.3f} T "
        f"-> P->U BUDGET = {budget_rem:.3f} T (margin={worst_margin:,} at x={worst_x:,}, max_ratio={max_ratio:.10f}, residual_signs=0)",
        flush=True,
    )

    return dict(
        name=name,
        front_mode=fmode,
        L=L,
        B=B_bits,
        H_npy=str(h_path),
        H_sha256=sha256_file(h_path),
        H_min=int(H.min()),
        H_max=int(H.max()),
        f_par_npy=str(fpar_path),
        f_par_sha256=sha256_file(fpar_path),
        curve_meta=rec.get("meta", {k: rec[k] for k in (
            "L", "B", "nh_keep", "kept_h", "max_i", "sq_int", "cubic_name", "cubic_spec",
            "ub", "c3_cap", "n_capped", "u_range", "H_real_range", "n_H_neg_real",
            "C_real_range", "n_C_top_real", "grid_injective", "min_sep", "required_sep_gt",
            "max_ctot_grid", "sign_flips_grid"
        ) if k in rec}),
        cfg=cfg,
        o35_end_masks=dict(
            Q1=list(q1_masks),
            Q2_stump=list(q2_stump),
            P8=list(p8_masks),
        ),
        backend_kmx=str(kmx_back),
        backend_kmx_sha256=kmx_back_sha,
        backend_arithmetic=aud_back["expected"],
        backend_endpoint=doc_back["endpoint"],
        backend_audit=aud_back,
        backend_symbolic_hmr_proof=proof_back,
        bridge_verification=dict(
            domain=tested,
            front_kmx=str(front_kmx),
            front_expected=front_expected,
            back_expected=aud_back["expected"],
            arithmetic_two_blocks=front_expected + aud_back["expected"],
            margin=worst_margin,
            worst_margin_x=worst_x,
            max_error_ratio=max_ratio,
            phase_charge=ph,
            outer_total=outer_total,
            strict_budget_P_to_U_for_58k=budget_rem,
        ),
        elapsed_seconds=round(time.time() - t0, 2),
    )


def main():
    quick = "--quick" in sys.argv
    front_v = json.loads((HERE / "j61_front_verify.json").read_text())["u5_front"]
    # Load verified curves from both files
    v1 = {r["name"]: r for r in json.loads((HERE / "verified_3133452_curves.json").read_text())}
    v2_path = HERE / "verified_sweet_spots_v2.json"
    v2 = {r["name"]: r for r in json.loads(v2_path.read_text())} if v2_path.exists() else {}

    # Allow CLI override of curve names, else pick the top winners automatically!
    requested = [a for a in sys.argv[1:] if not a.startswith("-")]
    if not requested:
        # Select best L=6 (nocap/H>=0/4q2and), best L=7 (H>=0 / 4q2and), best 4qlin (0 inner ANDs),
        # plus best partial-h if verified!
        candidates = []
        for nm in (
            "j61_L6_h6_4q2and_nocap_ubm1",
            "j61_L6_h6_4q2and_Hge0_cap60",
            "j61_L6_h4_i7_4q2and_nocap",
            "j61_L7_h5_4q2and_Hge0_cap60",
            "j61_L7_h5_4q2and_Hge0_nocap",
            "j61_L7_h5_4q2and_nocap_ubm1",
            "T1_j61_L6_D16h_4q2and",
            "T1_j61_L7_D16h_4q2and",
            "T1_j61_L6_D16h_4qlin",
        ):
            if nm in v2 or nm in v1:
                candidates.append(nm)
        requested = candidates[:5]

    all_recs = {**v1, **v2}
    results = {}
    out_path = HERE / "j61_backend_masks.json"
    if out_path.exists():
        results = json.loads(out_path.read_text())

    for nm in requested:
        rec = all_recs[nm]
        assert rec["front_mode"] == "j6_1", f"Expected j6_1 curve, got {rec['front_mode']}"
        res = process_and_verify_curve(rec, front_v, quick=quick)
        results[nm] = res
        out_path.write_text(json.dumps(results, indent=2) + "\n")
    print(f"\nSaved {out_path} with {len(results)} fully verified curves!", flush=True)


if __name__ == "__main__":
    main()
