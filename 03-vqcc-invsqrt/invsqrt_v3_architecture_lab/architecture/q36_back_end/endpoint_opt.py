# SPDX-License-Identifier: Apache-2.0
# Modified for the December 2026 VQCC Q36 m=7 backend architecture.
"""Drop-in Q36 (m = 7) END module with parameterized unscale classifiers, fmask observable,
and exact fraction-free Bareiss minimax angle solver.

Designed for seamless drop-in compatibility with BOTH council58/skip AND any modified
(U, v, F) front/mid pipeline from architecture/q36_front_mid/:
  - `observable(y, k, fmask=...)`: exact 36-bit phase observable matching router + bit-0 fmask.
  - `synth_unscale_masks(post_bits, k_route, k_orig=None)`: fast Dual-(U,V) rank-1 Q1 +
    Rank-2 Q2 (3.0 T, 0 CCZ) / 3.5-T Stump-CCZ Q2 + Rank-1 p9 synthesizer for ANY 255-row POST table!
  - `unscale_opt(c, F, word, v, rest, masks)`: supports BOTH 9.50 T Stump-CCZ AND 9.00 T Rank-2 Q2!
  - `endpoint(c, F, v, reg, coeff, unscale_masks=...)`: full END stage (digits + class +
    rotations + unclass + undigits).
  - `fit_bareiss(witness, boundary, mask, taps=..., fmask=..., words_fn=...)`: exact rational
    Bareiss minimax angle fitter with ZERO serialized floating-point angles!
"""

import math
import random
import sys
from fractions import Fraction
from pathlib import Path
import numpy as np

SKIP_ROOT = Path(__file__).resolve().parent.parent / "council58" / "skip"
for _p in (str(SKIP_ROOT), str(SKIP_ROOT / "vendor")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from endpoint import recode as skip_recode  # noqa: E402
from router import route as skip_route, observable as skip_observable  # noqa: E402
from scale import (  # noqa: E402
    POST_Q1 as SKIP_POST_Q1,
    POST_Q2_STUMP as SKIP_POST_Q2_STUMP,
    _fi_from_masks,
    _xor_mask,
    _and_affine_pair,
    _and_wire_affine,
    _z_mask,
    _cz_affine_pair,
    _ccz_affine_triple,
    and3,
    project,
    drop,
    projection,
)
from rare import cols  # noqa: E402
from class_opt import one_product  # noqa: E402
from prefix import solve as gf2_solve  # noqa: E402
from angles import solve as bareiss_solve  # noqa: E402
from numeric import reference  # noqa: E402
from exception import adjust_pre_div2, offset  # noqa: E402
from folded import correction  # noqa: E402
import bm_opt  # noqa: E402


def observable(y, k, fmask=3, drop_bit0=False):
    """Exact phase observable for Q36 m=7 router with parameterized 0-T bit-0 F-mask or 32-rot mode."""
    w = skip_observable(y, k)
    if drop_bit0:
        return w & ~1
    if int(fmask) == 3:
        return w
    kc = np.minimum(k, 7)
    old_f = ((kc >> 0) & 1) ^ ((kc >> 1) & 1)
    new_f = np.zeros_like(kc)
    for b in range(3):
        if (int(fmask) >> b) & 1:
            new_f ^= (kc >> b) & 1
    return w ^ (old_f ^ new_f)


def _pack(arr):
    return int.from_bytes(np.packbits(np.asarray(arr, dtype=np.uint8), bitorder="little"), "little")


def _eval_mask(X, mask):
    out = np.zeros(X.shape[0], dtype=np.uint8)
    m = int(mask)
    while m:
        lsb = m & -m
        out ^= X[:, lsb.bit_length() - 1]
        m ^= lsb
    return out


def _solve_with_null(X, y):
    D = X.shape[1]
    cols_pk = [_pack(X[:, j]) for j in range(D)]
    rhs = _pack(y)
    basis = {}
    nulls = []
    for j, w in enumerate(cols_pk):
        cm = 1 << j
        while w:
            p = w.bit_length() - 1
            if p not in basis:
                basis[p] = (w, cm)
                break
            bw, bcm = basis[p]
            w ^= bw
            cm ^= bcm
        else:
            nulls.append(cm)
    sol = 0
    z = rhs
    while z:
        p = z.bit_length() - 1
        if p not in basis:
            return None, None
        bw, bcm = basis[p]
        z ^= bw
        sol ^= bcm
    return sol, nulls


def _search_dual_q1(X, y_pos, rng, n_u=1400):
    """Dual (U, V) -> La search for ultra-selective rank-1 Q1 = L0 ^ (La & Lb)."""
    pos_ix = np.flatnonzero(y_pos == 1)
    neg_ix = np.flatnonzero(y_pos == 0)
    X_pos = X[pos_ix]
    X_neg = X[neg_ix]
    D = X.shape[1]
    n_pos = len(pos_ix)
    n_neg = len(neg_ix)
    Xp_cols = [_pack(X_pos[:, j]) for j in range(D)]
    Xn_cols = [_pack(X_neg[:, j]) for j in range(D)]
    all_n = (1 << n_neg) - 1

    pool = []
    seen = set()
    for t in range(n_u):
        tz = min(n_pos - 1, D - 4 + (t % 3) - 1)
        sub = rng.sample(range(n_pos), tz)
        _, nulls = _solve_with_null(X_pos[sub], np.zeros(len(sub), dtype=np.uint8))
        if not nulls:
            continue
        k = len(nulls)
        best = None
        limit = (1 << k) if k <= 8 else 64
        for i in range(1, limit):
            cm = i if k <= 8 else rng.randrange(1, 1 << k)
            um = 0
            for j in range(k):
                if (cm >> j) & 1:
                    um ^= nulls[j]
            if um <= 1:
                continue
            vp = 0
            vn = 0
            m = um
            while m:
                lsb = m & -m
                idx = lsb.bit_length() - 1
                vp ^= Xp_cols[idx]
                vn ^= Xn_cols[idx]
                m ^= lsb
            wp = vp.bit_count()
            wn = vn.bit_count()
            score = wn - 5 * wp
            if best is None or score > best[0]:
                best = (score, um, vp, vn, wp, wn)
        if best is None:
            continue
        _, um, vp, vn, wp, wn = best
        if wp > 22 or wp == 0 or um in seen:
            continue
        seen.add(um)
        pool.append((wp, wn, um, vp, vn))

    pool.sort(key=lambda x: x[1] - 4 * x[0], reverse=True)
    top_pool = pool[:320]
    best_q1 = []

    def try_pair(wp1, wn1, u_m, vp1, vn1, wp2, v_m, vp2, vn2):
        if (vp1 & vp2) != 0 or wp1 + wp2 > D + 2:
            return
        if len(best_q1) >= 24 and n_neg - (vn1 | vn2).bit_count() >= best_q1[-1][0]:
            return
        su = [k for k in range(n_pos) if (vp1 >> k) & 1]
        sv = [k for k in range(n_pos) if (vp2 >> k) & 1]
        Xm = np.vstack([X_pos[su], X_pos[sv]])
        ym = np.array([1] * len(su) + [0] * len(sv), dtype=np.uint8)
        sol_la, nulls_la = _solve_with_null(Xm, ym)
        if sol_la is None:
            return
        k = len(nulls_la)
        base_la = 0
        m = sol_la
        while m:
            lsb = m & -m
            base_la ^= Xn_cols[lsb.bit_length() - 1]
            m ^= lsb
        n_la_vecs = []
        for nm in nulls_la:
            vv = 0
            m = nm
            while m:
                lsb = m & -m
                vv ^= Xn_cols[lsb.bit_length() - 1]
                m ^= lsb
            n_la_vecs.append(vv)
        best_kills = -1
        best_lam = sol_la
        lim = (1 << k) if k <= 8 else 128
        for s2 in range(lim):
            cm2 = s2 if k <= 8 else rng.getrandbits(k)
            vla = base_la
            lam = sol_la
            for bi in range(k):
                if (cm2 >> bi) & 1:
                    vla ^= n_la_vecs[bi]
                    lam ^= nulls_la[bi]
            kills = (((all_n ^ vla) & vn1) | (vla & vn2)).bit_count()
            if kills > best_kills:
                best_kills = kills
                best_lam = lam
        surv = n_neg - best_kills
        if len(best_q1) < 24 or surv < best_q1[-1][0]:
            l0_m = u_m ^ 1
            lb_m = l0_m ^ (v_m ^ 1)
            best_q1.append((surv, l0_m, best_lam, lb_m))
            best_q1.sort(key=lambda r: r[0])
            del best_q1[24:]

    for i in range(len(top_pool)):
        wp1, wn1, u_m, vp1, vn1 = top_pool[i]
        for j in range(i + 1, len(top_pool)):
            wp2, _, v_m, vp2, vn2 = top_pool[j]
            try_pair(wp1, wn1, u_m, vp1, vn1, wp2, v_m, vp2, vn2)

    for i in range(min(90, len(top_pool))):
        wp1, wn1, u_m, vp1, vn1 = top_pool[i]
        su = [k for k in range(n_pos) if (vp1 >> k) & 1]
        not_su = [k for k in range(n_pos) if not ((vp1 >> k) & 1)]
        for _ in range(30):
            extra = max(0, min(len(not_su), D - 4 - wp1))
            zeros_idx = su + rng.sample(not_su, extra)
            _, nulls_v = _solve_with_null(X_pos[zeros_idx], np.zeros(len(zeros_idx), dtype=np.uint8))
            if not nulls_v:
                continue
            kv = len(nulls_v)
            for step in range(1, min(1 << kv, 24)):
                cm = step if kv <= 5 else rng.randrange(1, 1 << kv)
                v_m = 0
                for bi in range(kv):
                    if (cm >> bi) & 1:
                        v_m ^= nulls_v[bi]
                if v_m <= 1:
                    continue
                vp2 = 0
                vn2 = 0
                m = v_m
                while m:
                    lsb = m & -m
                    idx = lsb.bit_length() - 1
                    vp2 ^= Xp_cols[idx]
                    vn2 ^= Xn_cols[idx]
                    m ^= lsb
                wp2 = vp2.bit_count()
                if wp2 > 0:
                    try_pair(wp1, wn1, u_m, vp1, vn1, wp2, v_m, vp2, vn2)
    return best_q1


def _try_rank1_q2(X_sub, y_sub, rng, n_trials=400):
    """Dual-error Rank-1 Q2 = L0 ^ (La & Lb) solver: finds low-error L0, forces La=1 on its
    errors (<= D-1 rows), minimizes |La=1| via nullspace, and solves Lb linearly!"""
    M, D = X_sub.shape
    cols_pk = [_pack(X_sub[:, j]) for j in range(D)]
    yt = _pack(y_sub)
    for _ in range(n_trials):
        sub = rng.sample(range(M), min(D - 4, M))
        sol, nulls = _solve_with_null(X_sub[sub], y_sub[sub])
        if sol is None:
            continue
        k = len(nulls)
        base_v = 0
        m = sol
        while m:
            lsb = m & -m
            base_v ^= cols_pk[lsb.bit_length() - 1]
            m ^= lsb
        n_vecs = []
        for nm in nulls:
            vv = 0
            m = nm
            while m:
                lsb = m & -m
                vv ^= cols_pk[lsb.bit_length() - 1]
                m ^= lsb
            n_vecs.append(vv)
        # Pick nullspace combo minimizing Hamming weight of err = y ^ L0
        best_e = (M + 1, sol, base_v ^ yt)
        lim = (1 << k) if k <= 6 else 64
        for step in range(lim):
            cm = step if k <= 6 else rng.getrandbits(k)
            vv = base_v
            lm = sol
            for bi in range(k):
                if (cm >> bi) & 1:
                    vv ^= n_vecs[bi]
                    lm ^= nulls[bi]
            err = vv ^ yt
            ew = err.bit_count()
            if ew < best_e[0]:
                best_e = (ew, lm, err)
        ew, l0_m, err_pk = best_e
        if ew == 0:
            return (0, l0_m, 0)
        if ew > D - 1:
            continue
        err_ix = [i for i in range(M) if (err_pk >> i) & 1]
        sol_a, nulls_a = _solve_with_null(X_sub[err_ix], np.ones(len(err_ix), dtype=np.uint8))
        if sol_a is None:
            continue
        ka = len(nulls_a)
        base_a = 0
        m = sol_a
        while m:
            lsb = m & -m
            base_a ^= cols_pk[lsb.bit_length() - 1]
            m ^= lsb
        na_vecs = []
        for nm in nulls_a:
            vv = 0
            m = nm
            while m:
                lsb = m & -m
                vv ^= cols_pk[lsb.bit_length() - 1]
                m ^= lsb
            na_vecs.append(vv)
        # Try nullspace combos of La with small |La == 1| (so Lb fits easily!)
        for s2 in range(min(1 << ka, 48)):
            cm2 = s2 if ka <= 5 else rng.getrandbits(ka)
            va = base_a
            lam = sol_a
            for bi in range(ka):
                if (cm2 >> bi) & 1:
                    va ^= na_vecs[bi]
                    lam ^= nulls_a[bi]
            if lam <= 1 or va.bit_count() > D + 4:
                continue
            lb_m = gf2_solve([c & va for c in cols_pk], err_pk & va)
            if lb_m is not None and lb_m > 1:
                return (int(lam), int(l0_m), int(lb_m))
    return None


def _try_rank2_q2(X_sub, y_sub, rng, n_trials=1500):
    M, D = X_sub.shape
    cols_pk = [_pack(X_sub[:, j]) for j in range(D)]
    yt = _pack(y_sub)
    for _ in range(n_trials):
        a1 = rng.getrandbits(D)
        a2 = rng.getrandbits(D)
        if a1 <= 1 or a2 <= 1 or a1 == a2 or (a1 ^ a2) == 1:
            continue
        A1 = 0
        m = a1
        while m:
            lsb = m & -m
            A1 ^= cols_pk[lsb.bit_length() - 1]
            m ^= lsb
        A2 = 0
        m = a2
        while m:
            lsb = m & -m
            A2 ^= cols_pk[lsb.bit_length() - 1]
            m ^= lsb
        s = gf2_solve(cols_pk + [A1 & c for c in cols_pk] + [A2 & c for c in cols_pk], yt)
        if s is not None:
            l0_m = s & ((1 << D) - 1)
            b1_m = (s >> D) & ((1 << D) - 1)
            b2_m = (s >> (2 * D)) & ((1 << D) - 1)
            q2 = (
                _eval_mask(X_sub, l0_m)
                ^ (_eval_mask(X_sub, a1) & _eval_mask(X_sub, b1_m))
                ^ (_eval_mask(X_sub, a2) & _eval_mask(X_sub, b2_m))
            )
            assert np.array_equal(q2, y_sub)
            return (int(l0_m), int(a1), int(b1_m), int(a2), int(b2_m))
    return None


def _try_stump_q2(X_sub, y_sub, rng, n_trials=1200):
    """Dual-error synthesizer for Q2 = L0_base ^ (w & (L0 ^ (La & Lb))) with linearly independent
    (w, La, Lb). Finds low-error L0_base (<= D-1 errors on M<=145 rows), forces w=1 on errors
    minimizing |w=1| via nullspace (~62..76 rows), then fits Rank-1 Q2 via dual-error on w=1!"""
    M, D = X_sub.shape
    cols_pk = [_pack(X_sub[:, j]) for j in range(D)]
    yt = _pack(y_sub)
    for _ in range(n_trials):
        sub = rng.sample(range(M), min(D - 4, M))
        sol, nulls = _solve_with_null(X_sub[sub], y_sub[sub])
        if sol is None:
            continue
        k = len(nulls)
        base_v = 0
        m = sol
        while m:
            lsb = m & -m
            base_v ^= cols_pk[lsb.bit_length() - 1]
            m ^= lsb
        n_vecs = []
        for nm in nulls:
            vv = 0
            m = nm
            while m:
                lsb = m & -m
                vv ^= cols_pk[lsb.bit_length() - 1]
                m ^= lsb
            n_vecs.append(vv)
        best_e = (M + 1, sol, base_v ^ yt)
        lim = (1 << k) if k <= 6 else 64
        for step in range(lim):
            cm = step if k <= 6 else rng.getrandbits(k)
            vv = base_v
            lm = sol
            for bi in range(k):
                if (cm >> bi) & 1:
                    vv ^= n_vecs[bi]
                    lm ^= nulls[bi]
            err = vv ^ yt
            ew = err.bit_count()
            if ew < best_e[0]:
                best_e = (ew, lm, err)
        ew, b_base, err_pk = best_e
        if ew == 0 or ew > D - 1:
            continue
        err_ix = [i for i in range(M) if (err_pk >> i) & 1]
        sol_w, nulls_w = _solve_with_null(X_sub[err_ix], np.ones(len(err_ix), dtype=np.uint8))
        if sol_w is None:
            continue
        kw = len(nulls_w)
        base_w = 0
        m = sol_w
        while m:
            lsb = m & -m
            base_w ^= cols_pk[lsb.bit_length() - 1]
            m ^= lsb
        nw_vecs = []
        for nm in nulls_w:
            vv = 0
            m = nm
            while m:
                lsb = m & -m
                vv ^= cols_pk[lsb.bit_length() - 1]
                m ^= lsb
            nw_vecs.append(vv)
        # Pick smallest |W == 1| in nullspace
        best_w = (M + 1, sol_w, base_w)
        lim_w = (1 << kw) if kw <= 7 else 96
        for s2 in range(lim_w):
            cm2 = s2 if kw <= 7 else rng.getrandbits(kw)
            vw = base_w
            wm = sol_w
            for bi in range(kw):
                if (cm2 >> bi) & 1:
                    vw ^= nw_vecs[bi]
                    wm ^= nulls_w[bi]
            if wm <= 1:
                continue
            cw = vw.bit_count()
            if cw < best_w[0]:
                best_w = (cw, wm, vw)
        c1, wm, W = best_w
        if c1 > 2 * D + 18:
            continue
        w_ix = [i for i in range(M) if (W >> i) & 1]
        y_res = y_sub[w_ix] ^ _eval_mask(X_sub[w_ix], b_base)
        res = _try_rank1_q2(X_sub[w_ix], y_res, rng, n_trials=120)
        if res is None:
            continue
        la_m, l0_m, lb_m = res
        f0, f1, f2 = wm >> 1, la_m >> 1, lb_m >> 1
        if f0 == 0 or f1 == 0 or f2 == 0 or f0 == f1 or f0 == f2 or f1 == f2 or (f0 ^ f1 ^ f2) == 0:
            continue
        q2 = _eval_mask(X_sub, b_base) ^ (
            _eval_mask(X_sub, wm)
            & (_eval_mask(X_sub, l0_m) ^ (_eval_mask(X_sub, la_m) & _eval_mask(X_sub, lb_m)))
        )
        assert np.array_equal(q2, y_sub)
        return (int(b_base), int(wm), int(l0_m), int(la_m), int(lb_m))
    return None


def synth_unscale_masks(post_bits, k_route, k_orig=None, seed=20261230, try_rank2=True, rank2_trials=1200):
    """Synthesize (POST_Q1, POST_Q2, p9) for ANY 255-row POST table (x = 1..255).

    `post_bits`: list of n_bits (30) binary arrays of length 255: cols(y,25) + cols(v,3) + cols(r,2).
    `k_route`:   length-255 array of routed scale classes (7, 8, or 9).
    `k_orig`:    optional length-255 array of original scale classes (defaults to k_route).

    Returns dict with keys: q1_masks, q2_kind ('rank2'|'stump'), q2_masks, p9, q1_neg_surv.
    """
    if k_orig is None:
        k_orig = k_route
    n_bits = len(post_bits)
    X = np.column_stack([np.ones(len(k_route), dtype=np.uint8)] + [np.asarray(b, dtype=np.uint8) for b in post_bits])
    yk8 = (np.asarray(k_orig) >= 8).astype(np.uint8)
    rng = random.Random(seed)

    # 1. Rank-1 p9 on x=1..63 (k_route in {8, 9})
    p9 = one_product([np.asarray(w[:63], dtype=np.int64) for w in post_bits], (np.asarray(k_route[:63]) != 9).astype(int))

    # 2. Ultra-selective Rank-1 Q1
    best_q1 = _search_dual_q1(X, yk8, rng, n_u=1400)
    assert best_q1, "Failed to find rank-1 Q1"

    # 3. Try Rank-2 Q2 (3.0 T, 0 CCZ) first if requested!
    if try_rank2:
        for surv, l0_m, la_m, lb_m in best_q1[:8]:
            q1_v = _eval_mask(X, l0_m) ^ (_eval_mask(X, la_m) & _eval_mask(X, lb_m))
            s_ix = np.flatnonzero(q1_v == 1)
            r2 = _try_rank2_q2(X[s_ix], yk8[s_ix], rng, n_trials=rank2_trials)
            if r2 is not None:
                return dict(
                    n_bits=n_bits,
                    q1_masks=(int(l0_m), int(la_m), int(lb_m)),
                    q2_kind="rank2",
                    q2_masks=r2,
                    p9=p9,
                    q1_neg_surv=int(surv),
                )

    # 4. Synthesize 3.5-T Stump-CCZ Q2
    for surv, l0_m, la_m, lb_m in best_q1[:12]:
        q1_v = _eval_mask(X, l0_m) ^ (_eval_mask(X, la_m) & _eval_mask(X, lb_m))
        s_ix = np.flatnonzero(q1_v == 1)
        st = _try_stump_q2(X[s_ix], yk8[s_ix], rng, n_trials=4000)
        if st is not None:
            return dict(
                n_bits=n_bits,
                q1_masks=(int(l0_m), int(la_m), int(lb_m)),
                q2_kind="stump",
                q2_masks=st,
                p9=p9,
                q1_neg_surv=int(surv),
            )
    raise RuntimeError("Failed to synthesize Q2 (stump or rank2)")


def synth_unscale_for_taps(taps=None, words_255_fn=None, seed=20261230, try_rank2=True, rank2_trials=1200):
    """Convenience wrapper: generate the 255-row POST table for `taps` (or custom `words_255_fn`)
    and synthesize exact unscale masks!"""
    if words_255_fn is not None:
        k_route, q_in, y, r, k_orig = words_255_fn()
    else:
        x = np.arange(1, 256, dtype=np.int64)
        k_route, q_in, P, _, k_orig = adjust_pre_div2(x)
        h_cor = correction()
        u = 2 * P + h_cor[(P >> 7) + 2048]
        y, r = bm_opt.adjusted(q_in, u, k_route, taps=taps)
    v = q_in - 128
    post = cols(y, 25) + cols(v, 3) + cols(r, 2)
    return synth_unscale_masks(post, k_route, k_orig, seed=seed, try_rank2=try_rank2, rank2_trials=rank2_trials)


def verify_unscale_masks(masks, taps=None, words_255_fn=None):
    """Verify Q1, Q2, p9 masks against the exact 255-row POST table."""
    if words_255_fn is not None:
        k_route, q_in, y, r, k_orig = words_255_fn()
    else:
        x = np.arange(1, 256, dtype=np.int64)
        k_route, q_in, P, _, k_orig = adjust_pre_div2(x)
        h_cor = correction()
        u = 2 * P + h_cor[(P >> 7) + 2048]
        y, r = bm_opt.adjusted(q_in, u, k_route, taps=taps)
    v = q_in - 128
    post = cols(y, 25) + cols(v, 3) + cols(r, 2)
    X = np.column_stack([np.ones(255, dtype=np.uint8)] + [np.asarray(b, dtype=np.uint8) for b in post])
    q1 = _fi_from_masks(len(post), masks["q1_masks"])
    q1_v = projection(post, q1)
    if masks["q2_kind"] == "stump":
        L0_b, w2_m, L0_m, La_m, Lb_m = masks["q2_masks"]
        q2_v = _eval_mask(X, L0_b) ^ (
            _eval_mask(X, w2_m) & (_eval_mask(X, L0_m) ^ (_eval_mask(X, La_m) & _eval_mask(X, Lb_m)))
        )
    elif masks["q2_kind"] == "rank2":
        L0_m, A1, B1, A2, B2 = masks["q2_masks"]
        q2_v = (
            _eval_mask(X, L0_m)
            ^ (_eval_mask(X, A1) & _eval_mask(X, B1))
            ^ (_eval_mask(X, A2) & _eval_mask(X, B2))
        )
    else:
        raise ValueError(f"Unknown q2_kind: {masks['q2_kind']}")
    assert np.array_equal(q1_v & q2_v, (k_orig >= 8).astype(int)), "Q1 & Q2 mismatch"
    p9_v = projection([w[:63] for w in post], masks["p9"])
    assert np.array_equal(p9_v, (k_route[:63] != 9).astype(int)), "p9 mismatch"
    return True


def unscale_opt(c, F, word, v, rest, masks):
    """Parameterized END.class supporting both 9.50 T Stump-CCZ and 9.00 T Rank-2 Q2."""
    signals = word + v[:3] + rest
    q1 = _fi_from_masks(len(signals), masks["q1_masks"])
    p2 = [masks["p9"]]
    g = None

    def recover():
        nonlocal g
        e = and3(c, F)
        t0 = project(c, signals, q1)
        e1 = c.and_compute(e, t0)
        drop(c, signals, q1, t0)
        c.sat_phase = c.hmr(e)
        c.free_([e])

        if masks["q2_kind"] == "stump":
            L0_base, w2_m, L0_m, La_m, Lb_m = masks["q2_masks"]
            t1, t0 = c.alloc(2)
            _and_affine_pair(c, signals, La_m, Lb_m, t1)
            _xor_mask(c, signals, L0_m, t1)
            _and_wire_affine(c, signals, t1, w2_m, t0)
            _xor_mask(c, signals, L0_base, t0)
            m_t1 = c.hmr(t1)
            c.free_([t1])
            _z_mask(c, signals, L0_m, m_t1)
            _cz_affine_pair(c, signals, La_m, Lb_m, m_t1)
            g = c.and_compute(e1, t0)
            m_t0 = c.hmr(t0)
            c.free_([t0])
            _z_mask(c, signals, L0_base, m_t0)
            _cz_affine_pair(c, signals, w2_m, L0_m, m_t0)
            _ccz_affine_triple(c, signals, w2_m, La_m, Lb_m, m_t0)
        elif masks["q2_kind"] == "rank2":
            # 3.0-T zero-CCZ Rank-2 Q2 in 2 free wires (-0.50 T vs 3.5-T Stump-CCZ!)
            L0_m, A1_m, B1_m, A2_m, B2_m = masks["q2_masks"]
            t1, t0 = c.alloc(2)
            _and_affine_pair(c, signals, A1_m, B1_m, t1)
            _and_affine_pair(c, signals, A2_m, B2_m, t0)
            c.cx(t1, t0)
            _xor_mask(c, signals, L0_m, t0)
            m_t1 = c.hmr(t1)
            c.free_([t1])
            _cz_affine_pair(c, signals, A1_m, B1_m, m_t1)
            g = c.and_compute(e1, t0)
            m_t0 = c.hmr(t0)
            c.free_([t0])
            _z_mask(c, signals, L0_m, m_t0)
            _cz_affine_pair(c, signals, A1_m, B1_m, m_t0)
            _cz_affine_pair(c, signals, A2_m, B2_m, m_t0)
        else:
            raise ValueError(f"Unknown q2_kind: {masks['q2_kind']}")

        m = c.hmr(e1)
        c.free_([e1])
        c.cx(g, F[2])
        c.z(g, m)
        c.seven_debt = (signals, q1, m)
        c.cx(g, F[1])
        for t, p in zip(F[:1], p2):
            h = project(c, signals, p)
            c.ccx(g, h, t)
            drop(c, signals, p, h)

    def repeat(k9=None):
        c.cx(g, F[1])
        for t, bit in [(F[0], c.low_debt)]:
            h = c.and_compute(g, t) if k9 is None else k9
            c.xor(h, t, g)
            c.ops.append(("HMR", t, bit))
            c.cx(h, t)
            c.cx(t, h)
            c.free_([h])
        c.cx(g, F[2])
        c.ops.append(("HMR", g, c.scale_debt))
        c.free_([g])

    recover()
    return F + [g], repeat


def endpoint(c, F, v, reg, coeff, unscale_masks=None):
    """Drop-in END stage (digits + parameterized unscale + 4-residue router + close + restore)."""
    c.tag("END")
    ledger = {}
    i = len(c.ops)
    word, restore = skip_recode(c, v, reg)

    def record(label):
        nonlocal i
        ledger[label] = c.toffolis_exp(c.ops[i:])
        i = len(c.ops)

    record("digits")
    if unscale_masks is None:
        unscale_masks = coeff.get("unscale_masks")
    assert unscale_masks is not None, "unscale_masks must be supplied via argument or coeff['unscale_masks']"
    flags, close = unscale_opt(c, F, word, v, reg[:2], unscale_masks)
    record("class")
    assert coeff["mode"] == 4
    k9 = skip_route(c, flags, word, coeff)
    record("rotations")
    close(k9)
    record("unclass")
    restore()
    record("undigits")
    return ledger


def fit_bareiss(witness, boundary, mask, taps=None, fmask=3, words_fn=None, drop_bit0=False):
    """Exact fraction-free Bareiss minimax angle solver (zero serialized floats).

    Supports both standard 33-rotation mode (`drop_bit0=False`, 34 witnesses) and
    32-rotation mode (`drop_bit0=True`, omitting bit-0 rotation `angles[0]=0`, 33 witnesses).
    `words_fn(x)` (optional): custom upstream oracle returning `(k, q, u)` for array `x`
    so `q36_front_mid` / `q36_lin_sub58` can plug in any modified `(U, v, F)` pipeline directly.
    """
    xw = np.array(witness, dtype=np.int64)
    if words_fn is not None:
        k, q, u = words_fn(xw)
    else:
        k, q, p, _, _ = adjust_pre_div2(xw)
        u = 2 * p + correction()[(p >> 7) + 2048]
    y, _ = bm_opt.adjusted(q, u, k, taps=taps)
    w = observable(y, k, fmask=fmask, drop_bit0=drop_bit0)
    target, tol = reference(xw)
    e = ((w.astype(np.uint64) << 28) + (offset(xw).astype(np.uint64) << 61) - target).view(np.int64)

    assert (int(mask) & 1) == 0, "mask bit 0 must be 0 (bit-0 rotation emitted in mainstage or omitted)"
    inverted_full = np.array([(int(mask) >> j) & 1 for j in range(33)], dtype=np.int64)
    j_start = 1 if drop_bit0 else 0
    n_rot = 33 - j_start
    A = ((w[:, None] >> np.arange(j_start, 33)) & 1) - inverted_full[j_start:]
    constant = ((1 << 33) - int(mask)) << 28
    if drop_bit0:
        # Bit 0 is not emitted; subtract its 2^28 slot from constant if needed (mask&1==0 -> slot was 1<<28).
        constant -= 1 << 28
    e = e + constant

    weights = bareiss_solve(A[:-1].T, -A[-1]) + [Fraction(1)]
    assert [i for i, val in enumerate(weights) if not val] == [j for j, _ in boundary], (
        f"Boundary mismatch: zero weights {[i for i, val in enumerate(weights) if not val]} vs {boundary}"
    )
    sgn = lambda z: int(z > 0) - int(z < 0)
    dot = sum(val * int(ei) for val, ei in zip(weights, e))
    s = np.array([sgn(val) * sgn(dot) for val in weights], dtype=np.int64)
    for j, b in boundary:
        s[j] = b
    bound = (sum(abs(val) * int(ti) for val, ti in zip(weights, tol)) - abs(dot)) / sum(map(abs, weights))
    sol = bareiss_solve(np.column_stack([A, s]), s * tol - e)
    assert sol[-1] == bound
    d_sub = [round(val) for val in sol[:-1]]
    slack = tol - np.abs(e + A @ np.array(d_sub, dtype=np.int64))
    m = int(slack.min())
    assert m > 0 and 0 <= bound - m < 10
    d_full = ([0] + d_sub) if drop_bit0 else d_sub
    angles = [0 if (drop_bit0 and j == 0) else ((1 << (28 + j)) + a) for j, a in enumerate(d_full)]
    return dict(
        rejected=False,
        charge=n_rot / 4 * (0.56 * math.log2(2**64 * n_rot / (math.pi * m)) + 5.3),
        rotations=n_rot,
        drop_bit0=bool(drop_bit0),
        margin=m,
        bound=str(bound),
        angles=angles,
        delta=d_full,
        bias=int(constant - sum(val for j, val in enumerate(d_full) if inverted_full[j])),
        mode=4,
        mask=inverted_full.astype(bool).tolist(),
        mask_int=int(mask),
        complement=False,
        add_t=False,
        codes=[0, 1, 2],
        tag="root",
        wrap=0,
        worst_x=int(witness[int(slack.argmin())]),
        fmask=int(fmask),
        taps=taps if taps is not None else bm_opt.DEFAULT_TAPS,
    )
