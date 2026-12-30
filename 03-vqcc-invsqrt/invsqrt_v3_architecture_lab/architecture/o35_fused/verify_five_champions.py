# SPDX-License-Identifier: Apache-2.0
"""Full 3,133,452-input verification (with physical MAIN CNOT taps, 33-angle integer LP,
grid injectivity, H range/recovery, backend SCALE rank, AND o35_lift compatibility diagnostics)
for all top FIVE candidate curves across Track 0 (unchanged p0.npy) and Track 1 (j6_1, L=6 & L=7)."""
import os, sys, json, time
for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

from pathlib import Path
import numpy as np
import warnings
warnings.filterwarnings("ignore", message="Unrecognized options detected:")

HERE = Path(__file__).resolve().parent
COUNCIL = HERE.parent / "council58"
SHORT = HERE.parent / "neon58_short"
CURVE = HERE.parent / "o35_curve"
sys.path.insert(0, str(COUNCIL))
sys.path.insert(0, str(COUNCIL / "engine"))
sys.path.insert(0, str(SHORT))
sys.path.insert(0, str(CURVE))
sys.path.insert(0, str(HERE))

import scipy.optimize as _sopt
_orig_linprog = _sopt.linprog
def _clean_linprog(*a, **kw):
    kw.pop("options", None)
    return _orig_linprog(*a, **kw)

import explore_short as E
import test_centered as T
import short_parity, round_lp
short_parity.linprog = _clean_linprog
round_lp.linprog = _clean_linprog
from short_parity import lp, apply, objective, N
from round_lp import fit, analyze
from short_body import inputs as body_inputs
from screen_v2 import z_bits
from verify_full_domain_taps import (
    load_front_db, eval_cubic_unclamped, check_backend_scale, batches, BASE_CFG
)
from explore_sweet_spots import folded_square_partial_h
from screen_joint_candidates import eval_relaxed_lp_clean, eval_milp_cubics
from test_zc4q_cubic import eval_zc4q
from verify_a1_pass import binom_cubic_a1_m6_7bit


def eval_any_cubic(Z, cname):
    """Evaluate any candidate zero-LUT cubic in U units (before positive cap)."""
    if cname in ("4q_2and", "4q_2and_q4", "4q_1and", "4q_lin"):
        return eval_cubic_unclamped(Z, cname)
    if cname in ("zc4q_best", "zc4q_fix23", "zc4q_even"):
        return eval_zc4q(Z, cname)
    if cname in ("4qP_2and_milp30", "4qP_1and_milp30"):
        return eval_milp_cubics(Z, cname)
    if cname == "binom7":
        return binom_cubic_a1_m6_7bit(Z)
    z1 = Z[1]; sgn = 1 - 2 * z1
    m = [None] + [1 - (z1 ^ Z[k + 1]) for k in range(1, 9)]
    m1, m2, m3, m4, m5, m6 = m[1], m[2], m[3], m[4], m[5], m[6]
    q = 2 * m1 + m2
    p34 = m3 & m4; p35 = m3 & m5
    W4 = 8 * m3 + 4 * m4 + 2 * m5 + m6
    if cname == "4q_2and_m6nc":
        mag = np.where(q == 0, 0,
              np.where(q == 1, 1 + 3*m3 + m4 + m5 + p34,
              np.where(q == 2, 8 + W4 + 2*p34 + p35,
                               27 + 2*W4 + 2*p34 + p35)))
        return sgn * mag
    if cname == "4q_1and_m6nc":
        mag = np.where(q == 0, 0,
              np.where(q == 1, 1 + 3*m3 + m4 + m5 + p34,
              np.where(q == 2, 7 + W4 + m3 + m5 + p34,
                               27 + 2*W4 + m5 + 2*p34)))
        return sgn * mag
    raise ValueError(cname)


def build_h_table_spec(L, nh_keep, cubic_name, ub, max_i=7, force_cap=None):
    """Build exact H(T) table & metadata for (L, nh_keep, cubic_name, ub)."""
    B = 20 - L
    half_n = 1 << (B - 1)
    t_grid = np.arange(-half_n, half_n, dtype=np.int64)
    Z = z_bits(t_grid, B)
    so = 27 - 2 * L
    sq, ni, nh_act, _ = folded_square_partial_h(Z, B, so, nh_keep, max_i=max_i)
    C_sq = int(sq[-1])
    c3_raw = eval_any_cubic(Z, cubic_name)
    t_top = 520223 >> L
    sq_top = int(sq[t_top + half_n])
    c3_cap = min(60, 8129 - sq_top - ub) if force_cap is None else force_cap
    c3 = np.minimum(c3_raw, c3_cap)
    raw = sq + c3 + ub
    f_even = raw & ~1
    H = f_even >> 1
    f_par = f_even + (t_grid & 1)

    step_T = 1 << (L + 1)
    intervals = step_T * t_grid + f_par
    min_sep = int(np.min(intervals[2:] - intervals[:-2]))
    injective = (min_sep > step_T - 2)

    t_lim = (520223 >> L) + 1
    t_leg = np.arange(-t_lim, t_lim + 1, dtype=np.int64)
    t_leg_idx = t_leg + half_n
    H_leg = H[t_leg_idx]
    c_min = (0 + H_leg) >> L
    c_max = (((1 << L) - 1) + H_leg) >> L
    max_ctot = int(c_max.max())
    min_ctot = int(c_min.min())
    sign_flips = int(np.sum((t_leg < 0) & ((t_leg + c_max) >= 0))) + int(np.sum((t_leg >= 0) & ((t_leg + c_min) < 0)))
    n_capped_bins = int(np.sum(c3_raw[t_leg_idx] > c3_cap))

    # LIFT compatibility diagnostics:
    # 1. Check min_fold_bits_for_high (minimum k such that (C & 3, top_k_mag_bits) determines C >> 2)
    min_fold_k = None
    mag_leg = np.where(t_leg < 0, ~t_leg, t_leg)
    for kf in range(4, 10):
        ok = True; seen = {}
        top_mag = mag_leg >> (B - 1 - kf)
        for ii in range(len(t_leg)):
            tm = int(top_mag[ii])
            for c_val in range(int(c_min[ii]), int(c_max[ii]) + 1):
                key = (c_val & 3, tm); hi = c_val >> 2
                if key in seen and seen[key] != hi:
                    ok = False; break
                seen[key] = hi
            if not ok: break
        if ok:
            min_fold_k = kf; break

    # 2. Check exact o35_lift A5/A7 drop-in compatibility for L=7 (with H_pos = H + 1 if min(H) == -1):
    lift_diag = dict(
        H_min=int(H_leg.min()), H_max=int(H_leg.max()),
        C_min=min_ctot, C_max=max_ctot, max_high=max_ctot >> 2,
        sign_flips=sign_flips, min_fold_bits_for_high=min_fold_k,
    )
    if L == 7:
        for shift in (0, 1):
            Hs = H_leg + shift
            if Hs.min() < 0:
                continue
            # Check over all (T_leg, L in {0, 127}):
            c0_v = Hs >> 7; c1_v = (127 + Hs) >> 7
            A5 = mag_leg >> 7
            hi_A5 = ((A5 >> 2) & 7) + (1 - (((A5 >> 3) ^ (A5 >> 4)) & 1))
            r_min = int(np.min((c0_v >> 2) - hi_A5))
            r_max = int(np.max((c1_v >> 2) - hi_A5))
            lift_diag[f"L7_A5_span_shift{shift}"] = [r_min, r_max, r_max - r_min]
            # Check sign preservation for shift:
            sf_s = int(np.sum((t_leg < 0) & ((t_leg + c1_v) >= 0))) + int(np.sum((t_leg >= 0) & ((t_leg + c0_v) < 0)))
            lift_diag[f"L7_sign_flips_shift{shift}"] = sf_s

    meta = dict(
        L=L, B=B, nh_keep=nh_keep, max_i=max_i, sq_int_pairs=ni, sq_half_pairs=nh_act, C_sq=int(C_sq),
        cubic=cubic_name, ub=int(ub), c3_cap=int(c3_cap), n_capped_T_bins=n_capped_bins,
        c3_raw_max=int(c3_raw[t_leg_idx].max()),
        grid_injective=injective, min_interval_sep=min_sep, required_sep_gt=step_T - 2,
        lift_diag=lift_diag,
    )
    return t_grid, f_even, H, meta


def verify_one(name, front_mode, front_cost, L, nh_keep, cubic_name, ub_list, ref, h_c58=None):
    t0 = time.perf_counter()
    db = load_front_db(front_mode)
    p = db["p"].astype(np.int64)
    q = db["q"].astype(np.int64)
    k = db["k"].astype(np.int64)
    B = 20 - L
    half_n = 1 << (B - 1)
    old = (p >> L) & 1

    # Quick probe to pick best ub:
    p_idx = np.unique(np.r_[np.arange(2048), np.arange(0, N, 53)])
    best_ub = ub_list[0]; best_sc = -1e30
    for ub_try in ub_list:
        _, fe, _, _ = build_h_table_spec(L, nh_keep, cubic_name, ub_try)
        fe_p = fe[(p[p_idx] >> L) + half_n]
        _, mr, _ = eval_relaxed_lp_clean(q[p_idx], k[p_idx], p[p_idx], fe_p, ref["ref"][p_idx], ref["tol"][p_idx], BASE_CFG["delta"])
        if mr > best_sc:
            best_sc = mr; best_ub = ub_try
    if best_sc <= -5e6:
        print(f"  [SKIP] {name:34s} | probe FAIL ({best_sc:11.0f}) at ub={best_ub:+d}", flush=True)
        return None

    t_grid, f_even, H, meta = build_h_table_spec(L, nh_keep, cubic_name, best_ub)
    if L == 6 and h_c58 is not None:
        t_lim = (520223 >> 6) + 1
        sl_leg = slice(8192 - t_lim, 8192 + t_lim + 1)
        diff = H[sl_leg] - h_c58[sl_leg]
        meta["diff_vs_council58"] = [int(diff.min()), int(diff.max()), int(np.max(np.abs(diff)))]

    # Also check exact o35_lift L=7 A7 reverse span over unique legal P:
    if L == 7:
        p_u = np.unique(p)
        Tu = p_u >> 7; Lu = p_u & 127
        shift = 1 if meta["lift_diag"]["H_min"] < 0 else 0
        Hu = H[Tu + half_n] + shift
        if Hu.min() >= 0:
            Cu = (Lu + Hu) >> 7
            Tnu = Tu + Cu
            Mn = np.where(Tnu < 0, ~Tnu, Tnu)
            A7n = Mn >> 5
            b7 = [(A7n >> i) & 1 for i in range(7)]
            hi_A7 = (A7n >> 3) + (1 - (b7[4] ^ b7[6])) + 2 * (1 - (b7[5] ^ b7[6]))
            res256 = (Cu >> 1) - hi_A7 + 6
            meta["lift_diag"][f"L7_A7_rec_shift{shift}"] = [int(res256.min()), int(res256.max())]

    u_even = 2 * p + f_even[(p >> L) + half_n]
    u_actual_in = u_even | old
    umin = int(u_actual_in.min()); umax = int(u_actual_in.max())
    if not (umin >= -(1 << 20) and umax < (1 << 20)):
        print(f"  [OVF]  {name:34s} | U=[{umin}, {umax}]", flush=True)
        return None

    w0 = np.empty(N, np.int64); w1 = np.empty(N, np.int64)
    h_ok = True
    for sl in batches():
        qs = q[sl]; ks = k[sl]; us = u_even[sl]
        y0, _ = E.main_m(qs, us, 6)
        w0[sl] = T.obs_standard(y0, ks)
        y1, _ = E.main_m(qs, us | 1, 6)
        w1[sl] = T.obs_standard(y1, ks)
        ds = 2 * qs + 1
        for uu, yy in ((us, y0), (us | 1, y1)):
            h_true = ((1 << 27) + uu) // (ds << 15)
            ell = (yy >> 20) & 1
            h_rec = ((1 << 14) + ds * (1 - 2 * ell)) // (4 * ds)
            if not (np.all((h_true >= 16) & (h_true <= 31)) and np.array_equal(h_true, h_rec)):
                h_ok = False
    if not h_ok:
        print(f"  [H_ERR] {name:34s} | H range or recovery failed!", flush=True)
        return None

    er = [((w.astype(np.uint64) << 28) - ref["ref"]).view(np.int64) for w in (w0, w1)]
    tol = ref["tol"]

    sol_rel, both = fit([w0, w1], er, tol, BASE_CFG, allow=True, mask=0)
    m_rel = int(sol_rel["margin"])
    if m_rel <= 0:
        print(f"  [FAIL] {name:34s} | full 3.13M relaxed margin = {m_rel:,}", flush=True)
        return None

    mins = both.min(0)
    lim = int(both.max(0).min())
    ix = np.flatnonzero(mins < lim)
    order_all = np.argsort(mins[ix])
    if len(order_all) > 4000:
        ix = ix[order_all[:4000]]
        order = np.arange(len(ix))
    else:
        order = order_all

    keys, A_mat = body_inputs(db[ix], u_even[ix])
    target = both[:, ix].argmax(0) ^ old[ix]
    lo_b = 0; hi_b = len(order) + 1
    while hi_b - lo_b > 1:
        mid = (lo_b + hi_b) // 2
        t0_sub = order[:mid]
        if analyze(A_mat[t0_sub], target[t0_sub])[1] is not None:
            lo_b = mid
        else:
            hi_b = mid
    lim_adj = int(mins[ix[order[lo_b]]]) if lo_b < len(order) else lim
    t0_sub = order[mins[ix[order]] < lim_adj]
    rank, s_mask, null = analyze(A_mat[t0_sub], target[t0_sub])
    assert s_mask is not None
    for nv in sorted(null, key=lambda z: z.bit_count()):
        if (s_mask ^ nv).bit_count() < s_mask.bit_count():
            s_mask ^= nv
    used = [keys[i] for i in range(len(keys)) if (s_mask >> i) & 1]
    used_idx = [i for i in range(len(keys)) if (s_mask >> i) & 1]

    decision = old.copy()
    if used_idx:
        for sl in batches():
            keys1, A1 = body_inputs(db[sl], u_even[sl])
            assert keys == keys1
            decision[sl] ^= np.bitwise_xor.reduce(A1[:, used_idx], 1)
    w_final = np.where(decision, w1, w0)
    pre_refit_min = int(np.where(decision, both[1], both[0]).min())

    final_fit = lp(w_final, sol_rel, ref, 0)
    m_fin = final_fit.get("margin", -1)
    if m_fin <= 0 or final_fit.get("failures", 1) != 0:
        print(f"  [TAP_FAIL] {name:30s} | rel={m_rel:,} pre={pre_refit_min:,} fin={final_fit.get('negative_screen', m_fin)}", flush=True)
        return None

    e_fin = ((w_final.astype(np.uint64) << 28) - ref["ref"]).view(np.int64) + apply(w_final, final_fit["delta"]) + final_fit["bias"]
    slk_fin = tol - np.abs(e_fin)
    assert int(slk_fin.min()) == m_fin and final_fit["bias"] == 0
    max_ratio = float(np.max(np.abs(e_fin) / tol))

    u255_eff = u_even[:255] | decision[:255]
    y255, r255 = E.main_m(q[:255], u255_eff, 6)
    sc_rank, sc_lo_ok = check_backend_scale(q[:255], k[:255], y255, r255)
    back_cost = 500.50 if (sc_rank is not None and sc_rank <= 9 and sc_lo_ok) else (500.50 + (sc_rank - 9 if sc_rank else 99))

    ph = float(final_fit["phase"])
    budget_58k = 58000.0 / 35.0 - front_cost - back_cost - ph
    elapsed = round(time.perf_counter() - t0, 2)
    extra = ""
    if "diff_vs_council58" in meta:
        extra = f" | dC58={meta['diff_vs_council58']}"
    elif L == 7:
        for kk in ("L7_A5_span_shift0", "L7_A5_span_shift1", "L7_A7_rec_shift0", "L7_A7_rec_shift1"):
            if kk in meta["lift_diag"]:
                extra += f" {kk}={meta['lift_diag'][kk]}"
    print(f"  [PASS] {name:30s} | ub={best_ub:+d} cap={meta['c3_cap']:2d}({meta['n_capped_T_bins']:3d}) | "
          f"PHYS_M={m_fin:10,d} | ph={ph:7.3f} | cx={len(used):2d} | sc={sc_rank} | BUD={budget_58k:6.2f} T ({elapsed}s){extra}", flush=True)
    return dict(
        name=name, front_mode=front_mode, front_cost=front_cost, back_cost=back_cost,
        meta=meta, u_range=[umin, umax], h_verified=True,
        relaxed_margin=m_rel, pre_refit_margin=pre_refit_min,
        physical_margin=m_fin, worst_x=final_fit["worst_x"], max_error_ratio=max_ratio,
        phase=ph, budget_P_to_U_for_58k=budget_58k,
        cnot_count=sum(tag != "const" for tag, _ in used),
        x_count=sum(tag == "const" for tag, _ in used),
        cnot=[[tag, int(b)] for tag, b in used],
        tap_forced_rows=len(t0_sub), tap_rank=rank,
        backend_scale_hi_rank=sc_rank, backend_scale_lo_rank1=sc_lo_ok,
        phase_fit=final_fit, elapsed_s=elapsed,
    )


def main():
    ref = np.load(COUNCIL / "base.npy", mmap_mode="r")
    import short_audit as SA
    _, sq_c58, f3_c58 = SA.formula(0)
    h_c58 = ((sq_c58 + f3_c58 + 1) & ~1) >> 1
    print("=" * 155)
    print("=== FULL 3,133,452-INPUT VERIFICATION OF NEW FIVE CHAMPIONS (p0_base front=769.75 T, j6_1 front=761.75 T, back=500.50 T) ===")
    print("=" * 155)

    candidates = [
        # TRACK 0: UNCHANGED council58/p0.npy (front = 769.75 T, back = 500.50 T)
        ("T0_p0_L6_h6_4q2and",       "p0_base", 769.75, 6, 6, "4q_2and",        [0, 1]),
        ("T0_p0_L6_h5_4q2and",       "p0_base", 769.75, 6, 5, "4q_2and",        [0, 1]),
        ("T0_p0_L6_h6_zc4q_best",    "p0_base", 769.75, 6, 6, "zc4q_best",      [0, 1]),
        ("T0_p0_L6_h5_zc4q_best",    "p0_base", 769.75, 6, 5, "zc4q_best",      [0, 1]),
        ("T0_p0_L6_h6_4q2and_m6nc",  "p0_base", 769.75, 6, 6, "4q_2and_m6nc",   [0, 1]),
        ("T0_p0_L6_h5_4q2and_m6nc",  "p0_base", 769.75, 6, 5, "4q_2and_m6nc",   [0, 1]),
        ("T0_p0_L6_h6_4q1and",       "p0_base", 769.75, 6, 6, "4q_1and",        [0, 1]),

        # TRACK 1 (L=6): j6_1 (front = 761.75 T, back = 500.50 T)
        ("T1_j61_L6_h0_4q2and",      "j6_1",    761.75, 6, 0, "4q_2and",        [-1, 0]),
        ("T1_j61_L6_h0_4q1and",      "j6_1",    761.75, 6, 0, "4q_1and",        [-1, 0]),
        ("T1_j61_L6_h0_zc4q_best",   "j6_1",    761.75, 6, 0, "zc4q_best",      [-1, 0]),
        ("T1_j61_L6_h0_4q2and_m6nc", "j6_1",    761.75, 6, 0, "4q_2and_m6nc",   [-1, 0]),
        ("T1_j61_L6_h0_4q1and_m6nc", "j6_1",    761.75, 6, 0, "4q_1and_m6nc",   [-1, 0]),
        ("T1_j61_L6_h0_4qP1m30",     "j6_1",    761.75, 6, 0, "4qP_2and_milp30",[-1, 0, 1]),
        ("T1_j61_L6_h0_zc4q_even",   "j6_1",    761.75, 6, 0, "zc4q_even",      [-1, 0, 1]),
        ("T1_j61_L6_h3_zc4q_best",   "j6_1",    761.75, 6, 3, "zc4q_best",      [-1, 0]),
        ("T1_j61_L6_h5_4qP1m30",     "j6_1",    761.75, 6, 5, "4qP_2and_milp30",[-1, 0]),
        ("T1_j61_L6_h5_zc4q_even",   "j6_1",    761.75, 6, 5, "zc4q_even",      [-1, 0]),

        # TRACK 1 (L=7): j6_1 (front = 761.75 T, back = 500.50 T)
        ("T1_j61_L7_h0_4q2and",      "j6_1",    761.75, 7, 0, "4q_2and",        [-1, 0]),
        ("T1_j61_L7_h0_4q1and",      "j6_1",    761.75, 7, 0, "4q_1and",        [-1, 0]),
        ("T1_j61_L7_h0_zc4q_best",   "j6_1",    761.75, 7, 0, "zc4q_best",      [-1, 0]),
        ("T1_j61_L7_h0_4q2and_m6nc", "j6_1",    761.75, 7, 0, "4q_2and_m6nc",   [-1, 0]),
        ("T1_j61_L7_h2_4q2and_q4",   "j6_1",    761.75, 7, 2, "4q_2and_q4",     [-1, 0]),
        ("T1_j61_L7_h3_4q2and_q4",   "j6_1",    761.75, 7, 3, "4q_2and_q4",     [-1, 0]),
        ("T1_j61_L7_h3_zc4q_best",   "j6_1",    761.75, 7, 3, "zc4q_best",      [-1, 0]),
        ("T1_j61_L7_h5_4q1and",      "j6_1",    761.75, 7, 5, "4q_1and",        [-1, 0]),
        ("T1_j61_L7_h5_zc4q_best",   "j6_1",    761.75, 7, 5, "zc4q_best",      [-1, 0]),
        ("T1_j61_L7_h5_4qP1m30",     "j6_1",    761.75, 7, 5, "4qP_2and_milp30",[-1, 0, 1]),
    ]

    verified = []
    out_path = HERE / "verified_five_curves.json"
    for args in candidates:
        res = verify_one(*args, ref=ref, h_c58=h_c58)
        if res is not None:
            verified.append(res)
            out_path.write_text(json.dumps(verified, indent=2) + "\n")
    print(f"\nVerified {len(verified)} / {len(candidates)} full-domain 3,133,452-input candidates! Saved to {out_path.name}")


if __name__ == "__main__":
    main()
