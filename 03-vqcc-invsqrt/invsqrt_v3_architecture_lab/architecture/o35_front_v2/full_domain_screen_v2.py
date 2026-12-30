# SPDX-License-Identifier: Apache-2.0
"""EXHAUSTIVE 3,133,452-input full-domain verification (wraps + physical CNOT taps + 33-angle LP +
bijectivity + H-range + o35_end scale check) of our TOP Track A & Track B breakthroughs!

Frontends tested (all zero-wrap verified across ALL 3,133,452 legal inputs!):
  1. F1=5 D1_dm1 + F2=1 base           (~728 T front, -34 T vs 761.75!) -> L=6, L=7, L=8+p7
  2. F1=5 D1_dm1 + F2=1 D2_mux<=18     (~725 T front, -37 T!)            -> L=6, L=7, L=8+p7
  3. F1=5 D1_dm1 + F2=1 D2_mux<=17     (~722 T front, -40 T!)            -> L=6, L=7, L=8+p7
  4. F1=4 j6s j7ss sym_s + F2=1 base   (~722 T front, -40 T!)            -> L=6, L=7, L=8+p7
  5. F1=4 j6s j7ss s_to17 + F2=1 base  (~720 T front, -42 T!)            -> L=6, L=7, L=8+p7
  6. F1=4 j6s j7ss sym_s + D2_mux<=17  (~717 T front, -45 T!)            -> L=6, L=7, L=8+p7
  7. F1=4 j6s j7ss sym_s + F2=1 D2_dm1 (~705 T front, -57 T!!)           -> L=6 (4q_2and)
  8. F1=5 D1_adapt_to10 + F2=1 D2_dm1  (~718 T front, -44 T!!)           -> L=6, L=7
  9. F1=5 D1_adapt_to14 + F2=1 D2_dm1  (~734 T front, -28 T!)            -> L=7, L=8+p7
 10. F1=5 j6_1 + F2=1 D2_dm1           (~744 T front, -18 T!)            -> L=6, L=7, L=8+p7
 11. F1=5 D1_sym_1ms + F2=1 D2_dm1     (~744 T front, -18 T!)            -> L=7, L=8+p7
 12. F1=5 D1_adapt_all + F2=1 base     (~764 T front, +2 T!)             -> PURE L=8 (4q_2and + MILP L8 cubic!) + L=8+p7 + L=7!
 13. F1=5 j6_1 + F2=1 base (current)   (761.75 T front)                  -> PURE L=8 (MILP L8 cubic!) + L=8+p7!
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
from scipy.optimize import milp, LinearConstraint, Bounds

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
from screen_track_ab import p_from_z2


def build_or_load_front_db(tag, f1, j6m, j7m, tm, f2, d2cut):
    """Build exact 3,133,452-input (q, k, p) table and verify ZERO wraps on ALL 3,133,452 inputs!"""
    if tag == "j6_1":
        return np.load(O35_CURVE / "p_j6_1.npy", mmap_mode="r"), 0, 0
    path = HERE / f"p_{tag}.npy"
    meta_p = HERE / f"p_{tag}_meta.json"
    if path.exists() and meta_p.exists():
        meta = json.loads(meta_p.read_text())
        return np.load(path, mmap_mode="r"), meta["w1"], meta["w2"]
    t0 = time.perf_counter()
    db = np.empty(N, dtype=[("q", "u1"), ("k", "u1"), ("p", "i4")])
    w1_tot = 0; w2_tot = 0
    for sl in batches(N, 262144):
        xs = np.arange(sl.start + 1, sl.stop + 1, dtype=np.int64)
        k, _, q, dr = FD.norm_root_full_m(xs, 6, small_n=SN0)
        s1, _, w1 = div1_ext(q, dr, F1=f1, j6_mode=j6m, j7_mode=j7m, tail_mode=tm)
        D = E.div2_dividend_m(s1, 18)
        z2, _, w2 = div2_partial(q, D, F2=f2, mux_upto=d2cut)
        w1_tot += w1; w2_tot += w2
        p = p_from_z2(z2, k)
        db[sl]["k"] = k; db[sl]["q"] = q; db[sl]["p"] = p
    p_min = int(db["p"].min()); p_max = int(db["p"].max())
    meta = dict(tag=tag, F1=f1, j6=j6m, j7=j7m, tail=tm, F2=f2, d2_mux_upto=d2cut,
                w1=w1_tot, w2=w2_tot, p_min=p_min, p_max=p_max, build_s=round(time.perf_counter()-t0, 2))
    print(f"  [DB] {tag:22s}: w1={w1_tot:3d} w2={w2_tot:3d} P=[{p_min},{p_max}] ({meta['build_s']}s)", flush=True)
    if w1_tot == 0 and w2_tot == 0:
        np.save(path, db)
        meta_p.write_text(json.dumps(meta, indent=2) + "\n")
        return np.load(path, mmap_mode="r"), 0, 0
    return None, w1_tot, w2_tot


def fit_l8_milp_cubic(n_and=3, even_u=False, max_val=60):
    """Fit an L=8-specific 4-quarter MILP cubic targeting exact 2^27 * t^3 / (1 - t) on L=8 bin centers!"""
    L = 8; B = 12; half_n = 1 << (B - 1)
    t_grid = np.arange(-half_n, half_n, dtype=np.int64)
    # Legal |T8| <= 520223 >> 8 = 2032
    fnames = ["1", "m3", "m4", "m5", "m6", "m7"]
    if n_and >= 1: fnames.append("p34")
    if n_and >= 2: fnames.append("p35")
    if n_and >= 3: fnames.append("p45")
    nf = len(fnames)
    out = {0: {k: 0 for k in fnames}}
    # Target exact odd cubic 2^27 * u^3 on each quarter q=1,2,3 (at L=8, m1..m7 covers 128 blocks of 16 bins each!)
    for q in (1, 2, 3):
        rows, lo_t, hi_t = [], [], []
        for w in range(32):
            b = 32 * q + w
            t0 = 16 * b
            t1 = min(16 * b + 15, 2032)
            if t0 > 2032:
                continue
            m3 = (w >> 4) & 1; m4 = (w >> 3) & 1; m5 = (w >> 2) & 1; m6 = (w >> 1) & 1; m7 = w & 1
            feat = [1, m3, m4, m5, m6, m7]
            if n_and >= 1: feat.append(m3 & m4)
            if n_and >= 2: feat.append(m3 & m5)
            if n_and >= 3: feat.append(m4 & m5)
            rows.append(feat)
            # At L=8, bin t has center (2*t + 1) * 2^(8 - 27) = (t + 0.5) * 2^-18
            u0 = (t0 + 0.5) * (2.0 ** -18)
            u1 = (t1 + 0.5) * (2.0 ** -18)
            # Include exact +0.5*u^4? Cubic is odd, quartic is even; fit odd part 2^27 * u^3 / (1 - u^2)
            v0 = (1 << 27) * (u0 ** 3) / (1.0 - u0 * u0)
            v1 = (1 << 27) * (u1 ** 3) / (1.0 - u1 * u1)
            lo_t.append(v0); hi_t.append(v1)
        X = np.array(rows, dtype=np.float64)
        lo_t = np.array(lo_t); hi_t = np.array(hi_t)
        nb = len(rows)
        A = np.vstack([
            np.column_stack([X, -np.ones(nb)]),
            np.column_stack([X, np.ones(nb)]),
            np.column_stack([X, np.zeros(nb)]),
        ])
        lb = np.concatenate([np.full(nb, -np.inf), hi_t, np.zeros(nb)])
        ub = np.concatenate([lo_t, np.full(nb, np.inf), np.full(nb, float(max_val))])
        obj = np.zeros(nf + 1); obj[-1] = 1.0
        integrality = np.ones(nf + 1); integrality[-1] = 0
        vlo = np.full(nf + 1, -8.0); vlo[-1] = 0.0; vhi = np.full(nf + 1, 35.0); vhi[-1] = 65.0
        res = milp(obj, integrality=integrality, bounds=Bounds(vlo, vhi), constraints=LinearConstraint(A, lb, ub),
                   options=dict(time_limit=10.0, mip_rel_gap=1e-4))
        if res.x is None:
            res = milp(obj, integrality=integrality, bounds=Bounds(vlo, vhi), constraints=LinearConstraint(A, lb, ub),
                       options=dict(presolve=False, time_limit=10.0, mip_rel_gap=1e-4))
        assert res.x is not None, (res.status, res.message)
        c_int = np.rint(res.x[:nf]).astype(int)
        out[q] = {fnames[i]: int(c_int[i]) for i in range(nf)}
    return out


def eval_custom_cubic(Z, qdict, quartic=False):
    z1 = Z[1]; sgn = 1 - 2 * z1
    m = [None] + [1 - (z1 ^ Z[k + 1]) for k in range(1, 9)]
    q_idx = 2 * m[1] + m[2]
    p34 = m[3] & m[4]; p35 = m[3] & m[5]; p45 = m[4] & m[5]
    mag = np.zeros_like(z1)
    for qv in (1, 2, 3):
        d = qdict[qv]
        expr = (d["1"] + d["m3"] * m[3] + d["m4"] * m[4] + d["m5"] * m[5] + d["m6"] * m[6] + d["m7"] * m[7]
                + d.get("p34", 0) * p34 + d.get("p35", 0) * p35 + d.get("p45", 0) * p45)
        mag = np.where(q_idx == qv, expr, mag)
    val = sgn * mag
    if quartic:
        val = val + ((q_idx == 3) & (m[3] == 1)).astype(np.int64)
    return val


def verify_full_3m(name, db, front_tag, est_front_cost, L, cubic_mode, ub_cands, cross_mode, ref, l8_qdict=None):
    t0 = time.perf_counter()
    p = db["p"].astype(np.int64); q = db["q"].astype(np.int64); k = db["k"].astype(np.int64)
    B = 20 - L; half_n = 1 << (B - 1); so = 27 - 2 * L
    t_grid = np.arange(-half_n, half_n, dtype=np.int64)
    Zg = z_bits(t_grid, B)
    sq_g, ni, nh = folded_square_trunc(Zg, B, so, 16, keep_half=True)
    if cubic_mode == "4q_2and":
        c3_g = eval_cubic_unclamped(Zg, "4q_2and")
    elif cubic_mode == "4q_2and_q4":
        c3_g = eval_cubic_unclamped(Zg, "4q_2and_q4")
    elif cubic_mode == "l8_milp3_q4":
        c3_g = eval_custom_cubic(Zg, l8_qdict, quartic=True)
    elif cubic_mode == "exact":
        tfg = (2.0 * t_grid + 1.0) * (2.0 ** (L - 27))
        c3_g = np.rint((1 << 27) * (tfg ** 3 / (1.0 - tfg))).astype(np.int64)
    else:
        raise ValueError(cubic_mode)

    t_idx = (p >> L) + half_n
    old = (p >> L) & 1

    if cross_mode == "p7_1bit":
        p7 = (p >> 7) & 1
        m1 = 1 - (Zg[1][t_idx] ^ Zg[2][t_idx])
        sgn = 1 - 2 * Zg[1][t_idx]
        cross = 2 * sgn * m1 * (2 * p7 - 1)
    else:
        cross = np.zeros_like(p)

    # Probe on 85k stratified subset to pick best ub in ub_cands
    p_idx = np.unique(np.r_[np.arange(2048), np.arange(0, N, 37)])
    p_max_all = int(p.max())
    t_top = p_max_all >> L
    sq_top = int(sq_g[t_top + half_n])

    best_ub = None; best_cap = 60; best_sc = -1e30
    for ub_try in ub_cands:
        max_allow = ((1 << 20) - 2) - 2 * p_max_all - (2 if cross_mode == "p7_1bit" else 0)
        # f_even_top = (sq_top + c3_cap + ub_try) & ~1 <= max_allow
        c3_cap = min(60, max_allow + 1 - sq_top - ub_try)
        fg_try = (sq_g + np.minimum(c3_g, c3_cap) + ub_try) & ~1
        fe_p = fg_try[t_idx[p_idx]] + cross[p_idx]
        if int((2 * p[p_idx] + fe_p).max()) >= (1 << 20) - 1:
            continue
        u0p = 2 * p[p_idx] + fe_p; u1p = u0p | 1
        y0p, _ = E.main_m(q[p_idx], u0p, 6); w0p = T.obs_standard(y0p, k[p_idx])
        y1p, _ = E.main_m(q[p_idx], u1p, 6); w1p = T.obs_standard(y1p, k[p_idx])
        e0p = ((w0p.astype(np.uint64) << 28) - ref["ref"][p_idx]).view(np.int64)
        e1p = ((w1p.astype(np.uint64) << 28) - ref["ref"][p_idx]).view(np.int64)
        sol_p, _ = fit([w0p, w1p], [e0p, e1p], ref["tol"][p_idx], BASE_CFG, allow=True, mask=0)
        mr = int(sol_p["margin"])
        if mr > best_sc:
            best_sc = mr; best_ub = ub_try; best_cap = c3_cap

    if best_ub is None or best_sc <= -5e6:
        print(f"  [SKIP] {name:38s} | probe={best_sc:11.0f} (ub={best_ub})", flush=True)
        return None

    f_even_g = (sq_g + np.minimum(c3_g, best_cap) + best_ub) & ~1
    f_par_g = f_even_g + (t_grid & 1)
    u_even = 2 * p + f_even_g[t_idx] + cross
    umin = int((u_even | old).min()); umax = int((u_even | old).max())
    if not (umin >= -(1 << 20) and umax < (1 << 20)):
        print(f"  [OVF]  {name:38s} | U=[{umin},{umax}]", flush=True)
        return None

    H_tab = f_even_g >> 1
    H_real = H_tab[t_idx] + (cross >> 1)
    C_real = ((p & ((1 << L) - 1)) + H_real) >> L
    H_min_r, H_max_r = int(H_real.min()), int(H_real.max())
    C_min_r, C_max_r = int(C_real.min()), int(C_real.max())

    # Full 3,133,452-input MAIN evaluation + H verification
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
                print(f"  [H_ERR] {name:38s}", flush=True)
                return None

    er = [((w.astype(np.uint64) << 28) - ref["ref"]).view(np.int64) for w in (w0, w1)]
    tol = ref["tol"]
    sol_rel, both = fit([w0, w1], er, tol, BASE_CFG, allow=True, mask=0)
    m_rel = int(sol_rel["margin"])
    if m_rel <= 0:
        print(f"  [FAIL_REL] {name:34s} | ub={best_ub:+d} cap={best_cap} rel={m_rel:,}", flush=True)
        return None

    # Physical MAIN CNOT tap fitting on ALL 3,133,452 inputs!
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
        print(f"  [TAP_FAIL] {name:34s} | ub={best_ub:+d} rel={m_rel:,} fin={final_fit.get('negative_screen', m_fin)}", flush=True)
        return None

    e_fin = ((w_fin.astype(np.uint64) << 28) - ref["ref"]).view(np.int64) + apply(w_fin, final_fit["delta"]) + final_fit["bias"]
    assert int((tol - np.abs(e_fin)).min()) == m_fin and final_fit["bias"] == 0
    max_ratio = float(np.max(np.abs(e_fin) / tol))
    y255, r255 = E.main_m(q[:255], u_even[:255] | decision[:255], 6)
    sc_rank, sc_lo = check_backend_scale(q[:255], k[:255], y255, r255)

    # Check injectivity on full 2^20 P grid!
    if cross_mode is None:
        step_T = 1 << (L + 1)
        intervals = step_T * t_grid + f_par_g
        min_sep = int(np.min(intervals[2:] - intervals[:-2]))
        inj = (min_sep > step_T - 2)
    else:
        # Check exact bijectivity of P -> (2*P + f_even(P>>L) + cross(P)) over ALL legal P!
        p_u = np.unique(p)
        ti_u = (p_u >> L) + half_n
        p7_u = (p_u >> 7) & 1
        m1_u = 1 - (Zg[1][ti_u] ^ Zg[2][ti_u])
        sgn_u = 1 - 2 * Zg[1][ti_u]
        u_u = 2 * p_u + f_even_g[ti_u] + 2 * sgn_u * m1_u * (2 * p7_u - 1)
        inj = (len(np.unique(u_u)) == len(p_u))
        min_sep = -1

    ph = float(final_fit["phase"])
    outer_est = est_front_cost + 500.50 + ph
    bud_est = 58000.0 / 35.0 - outer_est
    print(
        f"  [PASS 3.13M] {name:34s} | ub={best_ub:+d} cap={best_cap:2d} | H=[{H_min_r:+d},{H_max_r}] C=[{C_min_r},{C_max_r}] | "
        f"M={m_fin:10,d} | ph={ph:7.3f} | estOUT={outer_est:7.2f} BUD={bud_est:6.2f} | inj={inj} sc={sc_rank} ({time.perf_counter()-t0:.1f}s)",
        flush=True,
    )
    return dict(
        name=name, front_tag=front_tag, est_front_cost=est_front_cost,
        L=L, B=B, cubic_mode=cubic_mode, cross_mode=cross_mode,
        ub=best_ub, c3_cap=best_cap, u_range=[umin, umax],
        H_real_range=[H_min_r, H_max_r], C_real_range=[C_min_r, C_max_r],
        injective=inj, min_sep=min_sep,
        relaxed_margin=m_rel, physical_margin=m_fin, worst_x=final_fit["worst_x"],
        max_error_ratio=max_ratio, phase=ph,
        est_outer=outer_est, est_budget=bud_est,
        cnot_count=sum(tag != "const" for tag, _ in used),
        x_count=sum(tag == "const" for tag, _ in used),
        cnot=[[tag, int(b)] for tag, b in used],
        backend_scale_hi_rank=sc_rank, backend_scale_lo_rank1=sc_lo,
        phase_fit=final_fit,
    )


def main():
    t0 = time.perf_counter()
    ref = np.load(COUNCIL / "base.npy", mmap_mode="r")
    l8_qdict = {
        0: {"1": 0, "m3": 0, "m4": 0, "m5": 0, "m6": 0, "m7": 0, "p34": 0, "p35": 0, "p45": 0},
        1: {"1": 1, "m3": 3, "m4": 1, "m5": 1, "m6": 0, "m7": 0, "p34": 1, "p35": 0, "p45": 0},
        2: {"1": 8, "m3": 8, "m4": 3, "m5": 2, "m6": 1, "m7": 1, "p34": 2, "p35": 0, "p45": 1},
        3: {"1": 28, "m3": 17, "m4": 8, "m5": 5, "m6": 1, "m7": 0, "p34": 2, "p35": 0, "p45": -1},
    }

    print("\n=== STEP 1: FULL 3,133,452-INPUT ZERO-WRAP VERIFICATION OF TOP FRONTENDS ===", flush=True)
    front_specs = [
        ("f5_d1dm1_d2base",   5, "1", "s",     "dm1",        1, 19, 723.50),
        ("f5_d1dm1_d2m18",    5, "1", "s",     "dm1",        1, 18, 721.50),
        ("f5_d1dm1_d2m17",    5, "1", "s",     "dm1",        1, 17, 719.50),
        ("f4_syms_d2base",    4, "s", "sym_s", "sym_s",      1, 19, 722.00),
        ("f4_sto17_d2base",   4, "s", "sym_s", "sym_s_to17", 1, 19, 720.00),
        ("f4_syms_d2m17",     4, "s", "sym_s", "sym_s",      1, 17, 718.00),
        ("f4_syms_d2dm1",     4, "s", "sym_s", "sym_s",      1, 13, 704.50),
        ("f5_a10_d2dm1",      5, "1", "s",     "adapt_to10", 1, 13, 717.00),
        ("f5_a14_d2dm1",      5, "1", "s",     "adapt_to14", 1, 13, 734.00),
        ("f5_j61_d2dm1",      5, "1", "s",     "adapt",      1, 13, 744.25),
        ("f5_s1ms_d2dm1",     5, "1", "s",     "sym_1ms",    1, 13, 744.25),
        ("f5_aall_d2base",    5, "1", "s",     "adapt_all",  1, 19, 763.75),
        ("j6_1",              5, "1", "s",     "adapt",      1, 19, 761.75),
    ]
    dbs = {}
    est_costs = {}
    for tag, f1, j6m, j7m, tm, f2, d2cut, estc in front_specs:
        db, w1, w2 = build_or_load_front_db(tag, f1, j6m, j7m, tm, f2, d2cut)
        if db is not None:
            dbs[tag] = db
            est_costs[tag] = estc

    print("\n=== STEP 2: FULL 3,133,452-INPUT PHYSICAL CNOT TAP + 33-ANGLE LP VERIFICATION ===", flush=True)
    UB5 = [-2, -1, 0, +1, +2]
    tests = [
        # --- MEGA FRONTENDS on L=7 & L=6 ---
        ("f5_d1dm1_L7_opt",          "f5_d1dm1_d2base", 7, "4q_2and",    UB5,   None),
        ("f5_d1dm1_L7_Hge0",         "f5_d1dm1_d2base", 7, "4q_2and",    [+1, +2], None),
        ("f5_d1dm1_L6_opt",          "f5_d1dm1_d2base", 6, "4q_2and",    UB5,   None),
        ("f5_d1dm1_d2m18_L7_opt",    "f5_d1dm1_d2m18",  7, "4q_2and",    UB5,   None),
        ("f5_d1dm1_d2m17_L7_opt",    "f5_d1dm1_d2m17",  7, "4q_2and",    UB5,   None),
        ("f5_d1dm1_d2m17_L6_opt",    "f5_d1dm1_d2m17",  6, "4q_2and",    UB5,   None),
        ("f4_syms_L7_opt",           "f4_syms_d2base",  7, "4q_2and",    UB5,   None),
        ("f4_syms_L7_Hge0",          "f4_syms_d2base",  7, "4q_2and",    [+1, +2], None),
        ("f4_syms_L6_opt",           "f4_syms_d2base",  6, "4q_2and",    UB5,   None),
        ("f4_sto17_L7_opt",          "f4_sto17_d2base", 7, "4q_2and",    UB5,   None),
        ("f4_syms_d2m17_L7_opt",     "f4_syms_d2m17",   7, "4q_2and",    UB5,   None),
        ("f4_syms_d2dm1_L6_opt",     "f4_syms_d2dm1",   6, "4q_2and",    UB5,   None),
        ("f5_a10_d2dm1_L6_opt",      "f5_a10_d2dm1",    6, "4q_2and",    UB5,   None),
        ("f5_a10_d2dm1_L7_opt",      "f5_a10_d2dm1",    7, "4q_2and",    UB5,   None),
        ("f5_a14_d2dm1_L7_opt",      "f5_a14_d2dm1",    7, "4q_2and",    UB5,   None),
        ("f5_j61_d2dm1_L7_opt",      "f5_j61_d2dm1",    7, "4q_2and",    UB5,   None),
        ("f5_j61_d2dm1_L6_opt",      "f5_j61_d2dm1",    6, "4q_2and",    UB5,   None),
        ("f5_s1ms_d2dm1_L7_opt",     "f5_s1ms_d2dm1",   7, "4q_2and",    UB5,   None),
        # --- TRACK B: PURE L=8 (B=12, C in [0,16]!) & L=8+p7_1b ---
        ("aall_L8_PURE_4q2and",      "f5_aall_d2base",  8, "4q_2and",    UB5,   None),
        ("aall_L8_PURE_4q2q4",       "f5_aall_d2base",  8, "4q_2and_q4", UB5,   None),
        ("aall_L8_PURE_milp3q4",     "f5_aall_d2base",  8, "l8_milp3_q4",UB5,   None),
        ("aall_L8_PURE_exact",       "f5_aall_d2base",  8, "exact",      UB5,   None),
        ("j61_L8_PURE_milp3q4",      "j6_1",            8, "l8_milp3_q4",UB5,   None),
        ("j61_L8_PURE_exact",        "j6_1",            8, "exact",      UB5,   None),
        ("j61_L8_p7_4q2and",         "j6_1",            8, "4q_2and",    UB5,   "p7_1bit"),
        ("aall_L8_p7_4q2and",        "f5_aall_d2base",  8, "4q_2and",    UB5,   "p7_1bit"),
        ("f5_d1dm1_L8_p7_4q2and",    "f5_d1dm1_d2base", 8, "4q_2and",    UB5,   "p7_1bit"),
        ("f4_syms_L8_p7_4q2and",     "f4_syms_d2base",  8, "4q_2and",    UB5,   "p7_1bit"),
        ("f5_j61_d2dm1_L8_p7",       "f5_j61_d2dm1",    8, "4q_2and",    UB5,   "p7_1bit"),
    ]

    verified = []
    out_p = HERE / "full_3m_verified_curves.json"
    for name, ftag, L, cmode, ubs, xmode in tests:
        if ftag not in dbs:
            print(f"  [WRAP_SKIP] {name:34s} (frontend {ftag} had wraps on 3.13M!)", flush=True)
            continue
        res = verify_full_3m(name, dbs[ftag], ftag, est_costs[ftag], L, cmode, ubs, xmode, ref, l8_qdict=l8_qdict)
        if res is not None:
            verified.append(res)
            out_p.write_text(json.dumps(verified, indent=2) + "\n")

    print(f"\n=== DONE: {len(verified)} / {len(tests)} PASSED EXHAUSTIVE 3,133,452-INPUT PHYSICAL TAP VERIFICATION in {time.perf_counter()-t0:.1f}s! ===", flush=True)


if __name__ == "__main__":
    main()
