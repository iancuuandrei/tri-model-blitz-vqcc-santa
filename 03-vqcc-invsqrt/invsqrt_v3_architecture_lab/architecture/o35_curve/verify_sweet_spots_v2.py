# SPDX-License-Identifier: Apache-2.0
"""Full 3,133,452-input verification of:
  1. ZERO-CAP 4q_2and / 4q_1and / 4q_lin on j6_1 (L=6 and L=7)!
  2. H >= 0 (ub=+1) on j6_1 L=6 and L=7 (eliminating negative H=-1 & signed C=-1)!
  3. Partial-h (nh=5, 4, 3; max_i=7 and max_i=6) on j6_1 L=6 and L=7 with 4q_2and!
  4. MILP-fitted EVEN-in-U 4qP_2and_nocap62 (cap<=31 in P, ZERO cap!) on j6_1!
  5. Track 0 (unchanged council58/p0.npy) zero-LUT 4q_2and_p0 / 4q_3and_p0 (fitted to binom7_cap60)!
"""
import os, sys, json, time
for e in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[e] = "1"
from pathlib import Path
import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds
import warnings
warnings.filterwarnings("ignore", message="Unrecognized options detected:")

HERE = Path(__file__).resolve().parent
COUNCIL = HERE.parent / "council58"
SHORT = HERE.parent / "neon58_short"
for _p in (COUNCIL, COUNCIL / "engine", COUNCIL / "engine/vendor", SHORT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import explore_short as E
import test_centered as T
from short_parity import lp, apply, N
from round_lp import fit, analyze
from short_body import inputs as body_inputs
from screen_v2 import z_bits, eval_relaxed_lp
from verify_a1_pass import binom_cubic_a1_m6_7bit
from verify_full_domain_taps import load_front_db, check_backend_scale, batches, BASE_CFG
from explore_sweet_spots import folded_square_partial_h


def fit_4q_milp_custom(even_u=False, n_and=2, max_val=62, target_mode="exact", add_bias=0.0):
    """Exact per-quarter MILP for 4-quarter cubic with optional target='binom7' or 'exact'."""
    scale = 2.0 if even_u else 1.0
    cap_int = max_val // 2 if even_u else max_val
    fnames = ["1", "m3", "m4", "m5", "m6", "m7"]
    if n_and >= 1: fnames.append("p34")
    if n_and >= 2: fnames.append("p35")
    if n_and >= 3: fnames.append("p45")
    nf = len(fnames)

    # Precompute binom7 on [0, 8128] if needed
    t_all = np.arange(0, 8129, dtype=np.int64)
    c_bin = np.minimum(binom_cubic_a1_m6_7bit(t_all, 6), 60).astype(np.float64)

    out = {0: {k: 0 for k in fnames}}
    worst = 0.0
    for q in (1, 2, 3):
        rows, lo_t, hi_t = [], [], []
        for w in range(32):
            b = 32 * q + w
            t0 = 64 * b
            t1 = min(64 * b + 63, 8128)
            if t0 > 8128:
                continue
            m3 = (w >> 4) & 1; m4 = (w >> 3) & 1; m5 = (w >> 2) & 1; m6 = (w >> 1) & 1; m7 = w & 1
            feat = [1, m3, m4, m5, m6, m7]
            if n_and >= 1: feat.append(m3 & m4)
            if n_and >= 2: feat.append(m3 & m5)
            if n_and >= 3: feat.append(m4 & m5)
            rows.append(feat)
            if target_mode == "binom7":
                vals = c_bin[t0 : t1 + 1]
                lo_t.append(float(vals.min()))
                hi_t.append(float(vals.max()))
            else:
                v_lo = (1 << 27) * (((t0 + 0.5) / (1 << 20)) ** 3) + add_bias
                v_hi = (1 << 27) * (((t1 + 0.5) / (1 << 20)) ** 3) + add_bias
                lo_t.append(v_lo)
                hi_t.append(v_hi)
        X = np.array(rows, dtype=np.float64)
        lo_t = np.array(lo_t); hi_t = np.array(hi_t)
        nb = len(rows)
        A = np.vstack([
            np.column_stack([scale * X, -np.ones(nb)]),
            np.column_stack([scale * X, np.ones(nb)]),
            np.column_stack([X, np.zeros(nb)]),
        ])
        lb = np.concatenate([np.full(nb, -np.inf), hi_t, np.zeros(nb)])
        ub = np.concatenate([lo_t, np.full(nb, np.inf), np.full(nb, cap_int)])
        obj = np.zeros(nf + 1); obj[-1] = 1.0
        integrality = np.ones(nf + 1); integrality[-1] = 0
        vlo = np.zeros(nf + 1); vlo[0] = -2.0; vhi = np.full(nf + 1, 32.0); vhi[-1] = 65.0
        for idx_f in range(1, nf):
            vhi[idx_f] = 20.0 if not even_u else 12.0
        res = milp(obj, integrality=integrality, bounds=Bounds(vlo, vhi), constraints=LinearConstraint(A, lb, ub),
                   options=dict(time_limit=10.0, mip_rel_gap=1e-4))
        if res.x is None:
            res = milp(obj, integrality=integrality, bounds=Bounds(vlo, vhi), constraints=LinearConstraint(A, lb, ub),
                       options=dict(presolve=False, time_limit=10.0, mip_rel_gap=1e-4))
        assert res.x is not None, f"MILP failed q={q}: status={res.status} msg={res.message}"
        c_int = np.rint(res.x[:nf]).astype(int)
        worst = max(worst, float(res.x[-1]))
        out[q] = {fnames[i]: int(c_int[i]) for i in range(nf)}
    return out, worst


def eval_milp_cubic(Z, spec):
    z1 = Z[1]; sgn = 1 - 2 * z1
    m = [None] + [1 - (z1 ^ Z[k + 1]) for k in range(1, 9)]
    q_idx = 2 * m[1] + m[2]
    p34 = m[3] & m[4]; p35 = m[3] & m[5]; p45 = m[4] & m[5]
    mag = np.zeros_like(z1)
    qs = spec["quarters"]
    for qv in (1, 2, 3):
        d = qs[qv] if qv in qs else qs[str(qv)]
        expr = (d["1"] + d["m3"] * m[3] + d["m4"] * m[4] + d["m5"] * m[5] + d["m6"] * m[6] + d["m7"] * m[7]
                + d.get("p34", 0) * p34 + d.get("p35", 0) * p35 + d.get("p45", 0) * p45)
        mag = np.where(q_idx == qv, expr, mag)
    return (2 if spec["even_u"] else 1) * sgn * mag


def build_cubic_bank():
    bank = {}
    for nm, kw in [
        ("4q_2and_nocap62",   dict(even_u=False, n_and=2, max_val=62, target_mode="exact")),
        ("4q_2and_nocap60",   dict(even_u=False, n_and=2, max_val=60, target_mode="exact")),
        ("4q_1and_nocap62",   dict(even_u=False, n_and=1, max_val=62, target_mode="exact")),
        ("4q_1and_nocap60",   dict(even_u=False, n_and=1, max_val=60, target_mode="exact")),
        ("4q_lin_nocap62",    dict(even_u=False, n_and=0, max_val=62, target_mode="exact")),
        ("4qP_2and_nocap62",  dict(even_u=True,  n_and=2, max_val=62, target_mode="exact")),
        ("4q_2and_p0_bin60",  dict(even_u=False, n_and=2, max_val=60, target_mode="binom7")),
        ("4q_3and_p0_bin60",  dict(even_u=False, n_and=3, max_val=60, target_mode="binom7")),
        ("4q_2and_p0_bias",   dict(even_u=False, n_and=2, max_val=60, target_mode="exact", add_bias=0.5)),
    ]:
        qdict, err = fit_4q_milp_custom(**kw)
        bank[nm] = dict(even_u=kw["even_u"], n_and=kw["n_and"], max_val=kw["max_val"], max_err=round(err, 4), quarters=qdict)
        print(f"  MILP {nm:18s}: max_err={err:.3f} U | q1={ {k:v for k,v in qdict[1].items() if v} } | q2={ {k:v for k,v in qdict[2].items() if v} } | q3={ {k:v for k,v in qdict[3].items() if v} }", flush=True)
    # Also include exact original 4q_2and (for ub=+1 capped at 60)
    bank["4q_2and_orig"] = dict(
        even_u=False, n_and=2, max_val=62, max_err=1.500,
        quarters={
            0: {"1": 0, "m3": 0, "m4": 0, "m5": 0, "m6": 0, "m7": 0, "p34": 0, "p35": 0},
            1: {"1": 1, "m3": 3, "m4": 1, "m5": 1, "m6": 0, "m7": 0, "p34": 1, "p35": 0},
            2: {"1": 8, "m3": 8, "m4": 4, "m5": 2, "m6": 1, "m7": 0, "p34": 2, "p35": 1},
            3: {"1": 27, "m3": 17, "m4": 8, "m5": 4, "m6": 2, "m7": 1, "p34": 2, "p35": 1},
        }
    )
    return bank


def verify_one(name, fmode, fcost, L, nh_k, max_i, cname, cspec, ub_fixed, force_cap, ref, p_idx):
    t0 = time.perf_counter()
    db = load_front_db(fmode)
    p = db["p"].astype(np.int64); q = db["q"].astype(np.int64); k = db["k"].astype(np.int64)
    B = 20 - L; half_n = 1 << (B - 1); so = 27 - 2 * L
    t_grid = np.arange(-half_n, half_n, dtype=np.int64)
    Z = z_bits(t_grid, B)
    sq, ni, nh, kept_h = folded_square_partial_h(Z, B, so, nh_k, max_i=max_i)
    c3_raw = eval_milp_cubic(Z, cspec)
    old = (p >> L) & 1

    # Pick ub (either fixed int or list)
    ub_cands = [ub_fixed] if isinstance(ub_fixed, int) else list(ub_fixed)
    t_top = 520223 >> L
    sq_top = int(sq[t_top + half_n])
    best_ub = None; best_sc = -1e30
    for ub_try in ub_cands:
        max_allow = 8129 - sq_top - ub_try
        c3_cap = min(force_cap, max_allow) if force_cap is not None else 999
        c3_try = np.minimum(c3_raw, c3_cap) if force_cap is not None else c3_raw
        f_even_try = (sq + c3_try + ub_try) & ~1
        if int((2 * p + f_even_try[(p >> L) + half_n]).max()) >= (1 << 20):
            continue
        _, mr, _ = eval_relaxed_lp(q[p_idx], k[p_idx], p[p_idx], f_even_try[(p[p_idx] >> L) + half_n],
                                   ref["ref"][p_idx], ref["tol"][p_idx], BASE_CFG["delta"])
        if mr > best_sc:
            best_sc = mr; best_ub = ub_try
    if best_ub is None:
        print(f"  [OVF]  {name:34s} | no non-overflowing ub in {ub_cands}", flush=True)
        return None
    if best_sc <= -2.0e7:
        print(f"  [SKIP] {name:34s} | probe={best_sc:11.0f} at ub={best_ub:+d}", flush=True)
        return None

    max_allow = 8129 - sq_top - best_ub
    c3_cap = min(force_cap, max_allow) if force_cap is not None else 999
    c3 = np.minimum(c3_raw, c3_cap) if force_cap is not None else c3_raw
    n_capped = int(np.sum(c3_raw[np.abs(t_grid) <= t_top] > c3_cap))
    f_even = (sq + c3 + best_ub) & ~1
    f_par = f_even + (t_grid & 1)
    u_even = 2 * p + f_even[(p >> L) + half_n]
    umin = int((u_even | old).min()); umax = int((u_even | old).max())
    if not (umin >= -(1 << 20) and umax < (1 << 20)):
        print(f"  [OVF]  {name:34s} | U=[{umin}, {umax}]", flush=True)
        return None

    # H and C real-domain stats!
    H_tab = f_even >> 1
    H_real = H_tab[(p >> L) + half_n]
    C_real = ((p & ((1 << L) - 1)) + H_real) >> L
    H_min_real = int(H_real.min()); H_max_real = int(H_real.max())
    C_min_real = int(C_real.min()); C_max_real = int(C_real.max())
    n_H_neg = int(np.sum(H_real < 0))
    n_C_top = int(np.sum(C_real >= (1 << (12 - L))))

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
        print(f"  [FAIL] {name:34s} | ub={best_ub:+d} rel={m_rel:,}", flush=True)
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
        print(f"  [TAP_FAIL] {name:30s} | ub={best_ub:+d} rel={m_rel:,} fin={final_fit.get('negative_screen', m_fin)}", flush=True)
        return None

    e_fin = ((w_fin.astype(np.uint64) << 28) - ref["ref"]).view(np.int64) + apply(w_fin, final_fit["delta"]) + final_fit["bias"]
    assert int((tol - np.abs(e_fin)).min()) == m_fin and final_fit["bias"] == 0
    max_ratio = float(np.max(np.abs(e_fin) / tol))
    y255, r255 = E.main_m(q[:255], u_even[:255] | decision[:255], 6)
    sc_rank, sc_lo = check_backend_scale(q[:255], k[:255], y255, r255)

    back_cost = 500.50
    ph = float(final_fit["phase"])
    outer = fcost + back_cost + ph
    bud = 58000.0 / 35.0 - outer

    step_T = 1 << (L + 1)
    intervals = step_T * t_grid + f_par
    min_sep = int(np.min(intervals[2:] - intervals[:-2]))
    t_leg = np.arange(-t_top - 1, t_top + 2, dtype=np.int64)
    c_max = (((1 << L) - 1) + H_tab[t_leg + half_n]) >> L
    c_min = H_tab[t_leg + half_n] >> L
    flips = int(np.sum((t_leg < 0) & ((t_leg + c_max) >= 0))) + int(np.sum((t_leg >= 0) & ((t_leg + c_min) < 0)))
    print(
        f"  [PASS] {name:34s} | ub={best_ub:+d} ncap={n_capped:2d} | H=[{H_min_real:+d},{H_max_real}] C=[{C_min_real},{C_max_real}] | "
        f"M={m_fin:10,d} | ph={ph:7.3f} | OUT={outer:7.2f} | BUD={bud:6.2f} T | sc={sc_rank} ({time.perf_counter()-t0:.1f}s)",
        flush=True,
    )
    return dict(
        name=name, front_mode=fmode, front_cost=fcost, back_cost=back_cost,
        L=L, B=B, nh_keep=nh, kept_h=[list(x) for x in kept_h], max_i=max_i, sq_int=ni,
        cubic_name=cname, cubic_spec=cspec,
        ub=best_ub, c3_cap=c3_cap, n_capped=n_capped,
        u_range=[umin, umax],
        H_real_range=[H_min_real, H_max_real], n_H_neg_real=n_H_neg,
        C_real_range=[C_min_real, C_max_real], n_C_top_real=n_C_top,
        grid_injective=(min_sep > step_T - 2), min_sep=min_sep, required_sep_gt=step_T - 2,
        max_ctot_grid=int(c_max.max()), sign_flips_grid=flips,
        physical_margin=m_fin, worst_x=final_fit["worst_x"], max_error_ratio=max_ratio,
        phase=ph, outer_total=outer, budget_P_to_U_for_58k=bud,
        cnot_count=sum(tag != "const" for tag, _ in used),
        x_count=sum(tag == "const" for tag, _ in used),
        cnot=[[tag, int(b)] for tag, b in used],
        backend_scale_hi_rank=sc_rank, backend_scale_lo_rank1=sc_lo,
        phase_fit=final_fit,
    )


def main():
    ref = np.load(COUNCIL / "base.npy", mmap_mode="r")
    print("=== Step 1: Loading MILP Cubic Bank ===", flush=True)
    bank_p = HERE / "milp_cubic_bank.json"
    bank = json.loads(bank_p.read_text()) if bank_p.exists() else build_cubic_bank()
    p_idx = np.unique(np.r_[np.arange(2048), np.arange(0, N, 37)])

    print("\n=== Step 2: Full 3,133,452-Input Verification ===", flush=True)
    cands = [
        # --- j6_1 ZERO-CAP + H>=0 + PARTIAL-H on L=6 ---
        ("j61_L6_h6_4q2and_nocap_ubm1",   "j6_1",    761.75, 6, 6, 7, "4q_2and_nocap62",  -1, None),
        ("j61_L6_h6_4q2and_Hge0_cap60",   "j6_1",    761.75, 6, 6, 7, "4q_2and_orig",     +1, 60),
        ("j61_L6_h6_4q2and_Hge0_nocap",   "j6_1",    761.75, 6, 6, 7, "4q_2and_nocap60",  +1, None),
        ("j61_L6_h6_4q1and_nocap_ubm1",   "j6_1",    761.75, 6, 6, 7, "4q_1and_nocap62",  -1, None),
        ("j61_L6_h6_4q1and_Hge0_nocap",   "j6_1",    761.75, 6, 6, 7, "4q_1and_nocap60",  +1, None),
        ("j61_L6_h6_4qlin_nocap_ubm1",    "j6_1",    761.75, 6, 6, 7, "4q_lin_nocap62",   [-1, 0], None),
        ("j61_L6_h6_4qP2_nocap62_ubm1",   "j6_1",    761.75, 6, 6, 7, "4qP_2and_nocap62", [-1, 0], None),
        # Partial-h (nh=5, 4, 3) on j6_1 L=6 with 4q_2and (ZERO cap!):
        ("j61_L6_h5_4q2and_nocap",        "j6_1",    761.75, 6, 5, 7, "4q_2and_nocap62",  [-1, 0], None),
        ("j61_L6_h4_i7_4q2and_nocap",     "j6_1",    761.75, 6, 4, 7, "4q_2and_nocap62",  [-1, 0], None),
        ("j61_L6_h4_i6_4q2and_nocap",     "j6_1",    761.75, 6, 4, 6, "4q_2and_nocap62",  [-1, 0], None),
        ("j61_L6_h3_i7_4q2and_nocap",     "j6_1",    761.75, 6, 3, 7, "4q_2and_nocap62",  [-1, 0], None),
        ("j61_L6_h3_i6_4q2and_nocap",     "j6_1",    761.75, 6, 3, 6, "4q_2and_nocap62",  [-1, 0], None),
        # --- j6_1 L=7 (B=13, 5-bit A5 LIFT!) with H>=0 (ub=+1) & ZERO CAP! ---
        ("j61_L7_h5_4q2and_nocap_ubm1",   "j6_1",    761.75, 7, 5, 7, "4q_2and_nocap62",  -1, None),
        ("j61_L7_h5_4q2and_ub0_nocap",    "j6_1",    761.75, 7, 5, 7, "4q_2and_nocap60",   0, None),
        ("j61_L7_h5_4q2and_Hge0_cap60",   "j6_1",    761.75, 7, 5, 7, "4q_2and_orig",     +1, 60),
        ("j61_L7_h5_4q2and_Hge0_nocap",   "j6_1",    761.75, 7, 5, 7, "4q_2and_nocap60",  +1, None),
        ("j61_L7_h5_4q1and_nocap_ubm1",   "j6_1",    761.75, 7, 5, 7, "4q_1and_nocap62",  -1, None),
        ("j61_L7_h5_4q1and_Hge0_nocap",   "j6_1",    761.75, 7, 5, 7, "4q_1and_nocap60",  +1, None),
        ("j61_L7_h5_4qlin_nocap_ubm1",    "j6_1",    761.75, 7, 5, 7, "4q_lin_nocap62",   [-1, 0], None),
        ("j61_L7_h4_i7_4q2and_nocap",     "j6_1",    761.75, 7, 4, 7, "4q_2and_nocap62",  [-1, 0], None),
        ("j61_L7_h3_i7_4q2and_nocap",     "j6_1",    761.75, 7, 3, 7, "4q_2and_nocap62",  [-1, 0], None),
        # --- Track 0 UNCHANGED council58/p0.npy (769.75 + 500.50 = 1270.25 T) ---
        ("T0_p0_L6_h6_4q2and_bin60",      "p0_base", 769.75, 6, 6, 7, "4q_2and_p0_bin60", [+1, 0, +2], None),
        ("T0_p0_L6_h6_4q3and_bin60",      "p0_base", 769.75, 6, 6, 7, "4q_3and_p0_bin60", [+1, 0, +2], None),
        ("T0_p0_L6_h6_4q2and_bias",       "p0_base", 769.75, 6, 6, 7, "4q_2and_p0_bias",  [+1, 0, +2], None),
        ("T0_p0_L6_h6_4q2and_orig_cap60", "p0_base", 769.75, 6, 6, 7, "4q_2and_orig",     [+1, 0, +2], 60),
        ("T0_p0_L7_h5_4q2and_bin60",      "p0_base", 769.75, 7, 5, 7, "4q_2and_p0_bin60", [+1, 0, +2], None),
        ("T0_p0_L7_h5_4q3and_bin60",      "p0_base", 769.75, 7, 5, 7, "4q_3and_p0_bin60", [+1, 0, +2], None),
    ]

    verified = []
    for name, fmode, fcost, L, nh_k, max_i, cname, ubf, fcap in cands:
        res = verify_one(name, fmode, fcost, L, nh_k, max_i, cname, bank[cname], ubf, fcap, ref, p_idx)
        if res is not None:
            verified.append(res)
            (HERE / "verified_sweet_spots_v2.json").write_text(json.dumps(verified, indent=2) + "\n")
    print(f"\n=== DONE: {len(verified)} / {len(cands)} PASSED FULL 3,133,452-INPUT VERIFICATION! ===", flush=True)


if __name__ == "__main__":
    main()
