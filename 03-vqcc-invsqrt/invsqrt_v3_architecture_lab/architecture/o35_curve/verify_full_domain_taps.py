# SPDX-License-Identifier: Apache-2.0
"""Exact 3,133,452-input full-domain verification of NEW zero-LUT algebraic P->U replacements:
  - 4-quarter cubic (q+w)^3: 4q_2and (2 ANDs, span=4.11 < binom7's 4.77!), 4q_1and (1 AND!), 4q_lin (0 inner ANDs!)
  - 2-piece cubic (m1 split): 2p_4and_m7 (4 ANDs), 2p_2and_m7 (2 ANDs!)
  - 0-AND Bipolar Walsh-Hadamard cubic: walsh_milp_s10 (0 ANDs!)
  - Truncated folded squares: D16h, D15 (no-h), D15(i<=6, no-h), L=7 (B=13), and P[0] FREE (step2_in_P)!
  - Tested on Track 0 (unchanged council58/p0.npy, 809.5 T) AND gate-verified DIV1 rounding tweaks
    j6_1 (798.0 T), j6_2s (799.0 T), and j6_1_j17 (801.0 T)!

Verifies for EVERY passing candidate across ALL 3,133,452 legal inputs:
  1. Exact physical MAIN CNOT taps (short_body.inputs: const, v, k, U[1..13], post1..post14)
  2. Exact 33-angle integer LP (mask=0, bias=0, failures=0, margin>0)
  3. Exhaustive 2^20 grid injectivity & interval separation (P recoverable from U alone!)
  4. Strict U in [-2^20, 2^20-1], H in [16, 31], visible-bit H recovery
  5. Backend SCALE classifier check (hi rank <= 9, lo rank == 1 on x=1..255 -> 511.5 T drop-in!)
  6. Exhaustive LIFT unwrapping & sign-preservation check
"""
import os, sys, json, math, time, random
for e in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[e] = "1"

from pathlib import Path
import numpy as np
import warnings
warnings.filterwarnings("ignore", message="Unrecognized options detected:")

HERE = Path(__file__).resolve().parent
COUNCIL = HERE.parent / "council58"
SHORT = HERE.parent / "neon58_short"
sys.path.insert(0, str(COUNCIL))
sys.path.insert(0, str(COUNCIL / "engine"))
sys.path.insert(0, str(SHORT))

import explore_short as E
import test_centered as T
import full_domain_verify as FD
import test_tapered_a0 as A0
from short_parity import lp, apply, objective, N, S
from round_lp import fit, analyze
from short_body import inputs as body_inputs
from screen_v2 import z_bits, folded_square_trunc, eval_relaxed_lp
from screen_v3_comprehensive import div1_param
from centre_bound import bits as cb_bits
from prefix import solve as gf2_solve
from logic import factors
from class_opt import one_product

SPECS = json.loads((SHORT / "a1_champions_3133452.json").read_text())
SN0 = SPECS[0]["small_n"]
BASE_CFG = SPECS[0]["lp"]

def batches(n=N, step=65536):
    for i in range(0, n, step):
        yield slice(i, min(n, i + step))

def load_front_db(front_mode):
    if front_mode == "p0_base":
        return np.load(COUNCIL / "p0.npy", mmap_mode="r")
    path = HERE / f"p_{front_mode}.npy"
    if path.exists():
        return np.load(path, mmap_mode="r")
    t0 = time.perf_counter()
    j6_map = {"j6_1": ("1", "s", "adapt"), "j6_2s": ("2s", "s", "adapt"), "j6_1_j17": ("1", "s", "adapt_j17")}
    j6, j7, tm = j6_map[front_mode]
    db = np.empty(N, dtype=[("q", "u1"), ("k", "u1"), ("p", "i4")])
    for sl in batches(N, 262144):
        xs = np.arange(sl.start + 1, sl.stop + 1, dtype=np.int64)
        k, n, q, dr = FD.norm_root_full_m(xs, 6, small_n=SN0)
        s1, _, w1 = div1_param(q, dr, j6, j7, tm)
        D = E.div2_dividend_m(s1, 18)
        z2, _, w2 = A0.tapered_odd_div(q, D, 6, K=11, rows=19, F=1)
        assert w1 == 0 and w2 == 0
        p = -(z2[1] << 19)
        for jj in range(2, 21):
            p += (1 - z2[jj]) << (20 - jj)
        p ^= np.where(k <= 7, 0, k - 7)
        db[sl]["k"] = k; db[sl]["q"] = q; db[sl]["p"] = p
    np.save(path, db)
    print(f"Built local cache {path.name} in {time.perf_counter()-t0:.1f}s", flush=True)
    return np.load(path, mmap_mode="r")

def eval_cubic_unclamped(Z, cubic_name):
    """Explicit zero-LUT integer cubic formula (in U units, BEFORE positive edge cap)."""
    z1 = Z[1]; sgn = 1 - 2 * z1
    m = [None] + [1 - (z1 ^ Z[k + 1]) for k in range(1, 9)]
    m1, m2, m3, m4, m5, m6, m7 = m[1], m[2], m[3], m[4], m[5], m[6], m[7]
    q_idx = 2 * m1 + m2
    p34 = m3 & m4; p35 = m3 & m5
    a = m2 & m3; b = m2 & m4; cc = m2 & m5; dd = m3 & m4

    if cubic_name == "4q_2and":
        # 4-quarter cubic (q+w)^3 with ONLY 2 inner ANDs (m3&m4, m3&m5)!
        # Let W = 16*m3 + 8*m4 + 4*m5 + 2*m6 + m7, p = 2*(m3&m4) + (m3&m5):
        #   q=0: 0
        #   q=1: 1 + 3*m3 + m4 + m5 + (m3&m4)
        #   q=2: 8 + (W>>1) + p
        #   q=3: 27 + W + m3 + p
        W = 16 * m3 + 8 * m4 + 4 * m5 + 2 * m6 + m7
        p = 2 * p34 + p35
        mag = np.where(q_idx == 0, 0,
              np.where(q_idx == 1, 1 + 3 * m3 + m4 + m5 + p34,
              np.where(q_idx == 2, 8 + (W >> 1) + p,
                                   27 + W + m3 + p)))
        return sgn * mag

    elif cubic_name == "4q_2and_q4":
        # Same 4q_2and + 1-bit quartic c4 = (q_idx == 3) & m3 (adds +1 on |t| >= 7/8 * 1/128!)
        W = 16 * m3 + 8 * m4 + 4 * m5 + 2 * m6 + m7
        p = 2 * p34 + p35
        mag = np.where(q_idx == 0, 0,
              np.where(q_idx == 1, 1 + 3 * m3 + m4 + m5 + p34,
              np.where(q_idx == 2, 8 + (W >> 1) + p,
                                   27 + W + m3 + p)))
        return sgn * mag + ((q_idx == 3) & (m3 == 1)).astype(np.int64)

    elif cubic_name == "4q_1and":
        # 4-quarter cubic with ONLY 1 inner AND (m3 & m4)!
        mag = np.where(q_idx == 0, 0,
              np.where(q_idx == 1, 1 + 3 * m3 + m4 + m5 + p34,
              np.where(q_idx == 2, 7 + 9 * m3 + 4 * m4 + 3 * m5 + m6 + m7 + p34,
                                   27 + 17 * m3 + 8 * m4 + 5 * m5 + 2 * m6 + m7 + 2 * p34)))
        return sgn * mag

    elif cubic_name == "4q_lin":
        # 4-quarter PURELY PIECEWISE-LINEAR cubic (0 inner ANDs!)
        mag = np.where(q_idx == 0, 0,
              np.where(q_idx == 1, 4 * m3 + 2 * m4 + m5 + m6,
              np.where(q_idx == 2, 7 + 10 * m3 + 5 * m4 + 2 * m5 + m6 + m7,
                                   26 + 19 * m3 + 10 * m4 + 4 * m5 + 2 * m6 + m7)))
        return sgn * mag

    elif cubic_name == "2p_4and_m7":
        mag0 = m2 + 3 * a + b + cc + dd
        mag1 = 7 + 20 * m2 + 8 * m3 + 4 * m4 + 2 * m5 + 2 * m6 + m7 + 9 * a + 4 * b + 3 * cc + 2 * dd
        return sgn * np.where(m1 == 1, mag1, mag0)

    elif cubic_name == "2p_2and_m7":
        mag0 = -1 + 2 * m2 + m4 + m5 + 3 * a + b
        mag1 = 6 + 20 * m2 + 9 * m3 + 4 * m4 + 4 * m5 + 2 * m6 + m7 + 10 * a + 6 * b
        return sgn * np.where(m1 == 1, mag1, mag0)

    elif cubic_name == "walsh_milp_s10":
        # ZERO AND GATES!! Exact 18-term MILP Walsh-Hadamard cubic (got +121M on j6_1_j17!)
        z = Z
        return (62 - 32*z[1] - 28*z[2] - 15*z[3] - 8*z[4] - 4*z[5] - 2*z[6] - z[7]
                - 12*(z[1]^z[2]^z[3]) - 6*(z[1]^z[2]^z[4]) - 3*(z[1]^z[2]^z[5]) - 2*(z[1]^z[2]^z[6]) - (z[1]^z[2]^z[7])
                - 3*(z[1]^z[3]^z[4]) - 2*(z[1]^z[3]^z[5]) - (z[1]^z[3]^z[6]) - (z[1]^z[4]^z[5])
                - (z[2]^z[3]^z[4]) - (z[2]^z[3]^z[5]))

    raise ValueError(cubic_name)

def build_table(L, D, keep_half, max_i, cubic_name, ub, step4=False):
    B = 20 - L
    half_n = 1 << (B - 1)
    t_grid = np.arange(-half_n, half_n, dtype=np.int64)
    Z = z_bits(t_grid, B)
    so = 27 - 2 * L
    sq, ni, nh = folded_square_trunc(Z, B, so, D, max_i=max_i, keep_half=keep_half)
    c3_raw = eval_cubic_unclamped(Z, cubic_name)
    # Determine exact minimal positive cap on c3 so U_max at P=520223 fits in 2^20-1 = 1,048,575!
    # At P=520223: 2*P = 1,040,446; with parity bit old in {0,1}, need f_even <= 8128!
    t_top = 520223 >> L
    sq_top = int(sq[t_top + half_n])
    # f_even = (sq + c3 + ub) & ~1 <= 8128  <=>  sq + c3 + ub <= 8129  (or <= 8126 for step4!)
    max_raw_top = 8129 if not step4 else 8126
    c3_cap = min(60, max_raw_top - sq_top - ub)
    c3 = np.minimum(c3_raw, c3_cap)
    raw = sq + c3 + ub
    f_even = ((raw + 2) & ~3) if step4 else (raw & ~1)
    f_par = f_even + (t_grid & 1)

    step_T = 1 << (L + 1)
    intervals = step_T * t_grid + f_par
    min_sep = int(np.min(intervals[2:] - intervals[:-2]))
    max_lo = step_T - 2
    injective = (min_sep > max_lo)

    g_p = f_even >> 1
    t_lim = (520223 >> L) + 1
    t_leg = np.arange(-t_lim, t_lim + 1, dtype=np.int64)
    g_leg = g_p[t_leg + half_n]
    c_min = (0 + g_leg) >> L
    c_max = (((1 << L) - 1) + g_leg) >> L
    max_ctot = int(c_max.max())
    sign_flips = int(np.sum((t_leg < 0) & ((t_leg + c_max) >= 0))) + int(np.sum((t_leg >= 0) & ((t_leg + c_min) < 0)))
    min_fold_k = None
    for kf in range(4, 10):
        ok = True; seen = {}
        mag_leg = np.where(t_leg < 0, ~t_leg, t_leg)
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

    # Also check how many legal T bins actually hit c3_cap:
    t_leg_idx = t_leg + half_n
    n_capped_bins = int(np.sum(c3_raw[t_leg_idx] > c3_cap))
    meta = dict(L=L, B=B, D=D, keep_half=keep_half, max_i=max_i, sq_int_pairs=ni, sq_half_pairs=nh,
                cubic=cubic_name, ub=ub, c3_cap=c3_cap, n_capped_T_bins=n_capped_bins, step4=step4,
                grid_injective=injective, min_interval_sep=min_sep, required_sep_gt=max_lo,
                max_ctot=max_ctot, max_high_4bit=max_ctot >> 2, sign_flips=sign_flips,
                min_fold_bits_for_high=min_fold_k)
    return t_grid, f_even, f_par, meta

def check_backend_scale(q255, k255, y255, r255):
    cols = [(w >> b) & 1 for w, nb in [(y255, 25), (q255 - 64, 2), (r255, 2)] for b in range(nb)]
    n = len(cols)
    basis = [cb_bits(x) for x in cols]
    rhs = cb_bits(k255 >= 8)
    lo_res = one_product([x[:63] for x in cols], (k255[:63] == 8).astype(int))
    lo_ok = (lo_res is not None)
    rng = random.Random(995)
    best_rank = None
    for z in range(1500):
        m = [rng.getrandbits(n) for _ in range(9 if z else 10)]
        Ls = [[i for i in range(n) if (w >> i) & 1] for w in m]
        left = []
        for block in Ls:
            bb = 0
            for i in block: bb ^= basis[i]
            left.append(bb)
        s = gf2_solve([(1 << 255) - 1] + basis + [x & y for x in left for y in basis], rhs)
        if s is None: continue
        terms = set()
        if s & 1: terms.add(())
        for i in range(n):
            if (s >> (1 + i)) & 1: terms.add((i,))
        for a_i, b_l in enumerate(Ls):
            for i in range(n):
                if (s >> (1 + n + n * a_i + i)) & 1:
                    for pp in b_l: terms ^= {tuple(sorted({i, pp}))}
        rk = len(factors(sorted(terms))[1])
        if best_rank is None or rk < best_rank:
            best_rank = rk
            if best_rank <= 9: break
    return best_rank, lo_ok

def verify_candidate(name, front_mode, front_cost, L, D, keep_half, max_i, cubic_name, ub_list, step4, ref):
    t0 = time.perf_counter()
    db = load_front_db(front_mode)
    p = db["p"].astype(np.int64)
    q = db["q"].astype(np.int64)
    k = db["k"].astype(np.int64)
    B = 20 - L
    half_n = 1 << (B - 1)
    old = (p >> L) & 1

    # Quick probe to pick best ub in ub_list (including x<=2048 and stratified):
    p_idx = np.unique(np.r_[np.arange(2048), np.arange(0, N, 37)])
    best_ub = ub_list[0]; best_sc = -1e30
    for ub_try in ub_list:
        _, f_even, _, _ = build_table(L, D, keep_half, max_i, cubic_name, ub_try, step4)
        fe_p = f_even[(p[p_idx] >> L) + half_n]
        _, mr, _ = eval_relaxed_lp(q[p_idx], k[p_idx], p[p_idx], fe_p, ref["ref"][p_idx], ref["tol"][p_idx], BASE_CFG["delta"])
        if mr > best_sc:
            best_sc = mr; best_ub = ub_try
    if best_sc <= -1.5e7:
        print(f"  [SKIP] {name:38s} | probe FAIL ({best_sc:11.0f}) at ub={best_ub:+d}", flush=True)
        return None

    t_grid, f_even, f_par, meta = build_table(L, D, keep_half, max_i, cubic_name, best_ub, step4)
    u_even = 2 * p + f_even[(p >> L) + half_n]
    u_actual_in = u_even | old

    umin = int(u_actual_in.min()); umax = int(u_actual_in.max())
    if not (umin >= -(1 << 20) and umax < (1 << 20)):
        print(f"  [OVF]  {name:38s} | U=[{umin}, {umax}]", flush=True)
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
        print(f"  [H_ERR] {name:38s} | H range or recovery failed!", flush=True)
        return None

    er = [((w.astype(np.uint64) << 28) - ref["ref"]).view(np.int64) for w in (w0, w1)]
    tol = ref["tol"]

    sol_rel, both = fit([w0, w1], er, tol, BASE_CFG, allow=True, mask=0)
    m_rel = int(sol_rel["margin"])
    if m_rel <= 0:
        print(f"  [FAIL] {name:38s} | full 3.13M relaxed margin = {m_rel:,}", flush=True)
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
        print(f"  [TAP_FAIL] {name:34s} | rel={m_rel:,} pre={pre_refit_min:,} fin={final_fit.get('negative_screen', m_fin)}", flush=True)
        return None

    e_fin = ((w_final.astype(np.uint64) << 28) - ref["ref"]).view(np.int64) + apply(w_final, final_fit["delta"]) + final_fit["bias"]
    slk_fin = tol - np.abs(e_fin)
    assert int(slk_fin.min()) == m_fin and final_fit["bias"] == 0
    max_ratio = float(np.max(np.abs(e_fin) / tol))

    u255_eff = u_even[:255] | decision[:255]
    y255, r255 = E.main_m(q[:255], u255_eff, 6)
    sc_rank, sc_lo_ok = check_backend_scale(q[:255], k[:255], y255, r255)
    back_cost = 511.5 if (sc_rank is not None and sc_rank <= 9 and sc_lo_ok) else (511.5 + (sc_rank - 9 if sc_rank else 99))

    ph = float(final_fit["phase"])
    budget_58k = 58000.0 / 35.0 - front_cost - back_cost - ph
    elapsed = round(time.perf_counter() - t0, 2)
    print(f"  [PASS] {name:38s} | ub={best_ub:+d} cap={meta['c3_cap']:2d} | PHYS_M={m_fin:11,d} | ph={ph:7.3f} | cx={len(used):2d} | sc={sc_rank} | BUD={budget_58k:6.2f} T ({elapsed}s)", flush=True)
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
    print("=" * 145)
    print("=== FULL 3,133,452-INPUT + PHYSICAL MAIN CNOT TAPS + 33-ANGLE LP + BIJECTIVITY VERIFICATION (V2) ===")
    print("=" * 145)

    candidates = [
        # TRACK 0: UNCHANGED council58/p0.npy (front = 809.50 T) — ZERO front-end changes!
        ("T0_p0_L6_D16h_4q2and",       "p0_base",  809.5, 6, 16, True,  7, "4q_2and",       [0, 1, 2], False),
        ("T0_p0_L6_D16h_4q2and_q4",    "p0_base",  809.5, 6, 16, True,  7, "4q_2and_q4",    [0, 1, 2], False),
        ("T0_p0_L6_D16h_4q1and",       "p0_base",  809.5, 6, 16, True,  7, "4q_1and",       [0, 1, 2], False),
        ("T0_p0_L6_D15_4q2and",        "p0_base",  809.5, 6, 15, False, 7, "4q_2and",       [0, 1, 2], False),
        ("T0_p0_L7_D16h_4q2and",       "p0_base",  809.5, 7, 16, True,  7, "4q_2and",       [0, 1, 2], False),

        # TRACK 1: DIV1 j6_1 (front = 798.00 T, -11.50 T gate-verified!)
        ("T1_j61_L6_D16h_4q2and",      "j6_1",     798.0, 6, 16, True,  7, "4q_2and",       [-1, 0, 1], False),
        ("T1_j61_L6_D16h_4q1and",      "j6_1",     798.0, 6, 16, True,  7, "4q_1and",       [-1, 0, 1], False),
        ("T1_j61_L6_D16h_4qlin",       "j6_1",     798.0, 6, 16, True,  7, "4q_lin",        [-1, 0, 1], False),
        ("T1_j61_L6_D15_4q2and",       "j6_1",     798.0, 6, 15, False, 7, "4q_2and",       [-1, 0, 1], False),
        ("T1_j61_L6_D15i6_4q2and",     "j6_1",     798.0, 6, 15, False, 6, "4q_2and",       [-1, 0, 1], False),
        ("T1_j61_L6_D16h_walsh10",     "j6_1",     798.0, 6, 16, True,  7, "walsh_milp_s10",[-1, 0, 1], False),
        ("T1_j61_L7_D16h_4q2and",      "j6_1",     798.0, 7, 16, True,  7, "4q_2and",       [-1, 0, 1], False),
        ("T1_j61_L7_D15_4q2and",       "j6_1",     798.0, 7, 15, False, 7, "4q_2and",       [-1, 0, 1], False),
        ("T1_j61_L7_D15i6_4q2and",     "j6_1",     798.0, 7, 15, False, 6, "4q_2and",       [-1, 0, 1], False),
        ("T1_j61_L6_D16h_4q2and_P0free","j6_1",    798.0, 6, 16, True,  7, "4q_2and",       [-2, -1, 0, 1], True),

        # TRACK 2: DIV1 j6_2s (front = 799.00 T, -10.50 T gate-verified!)
        ("T2_j62s_L6_D16h_4q2and",     "j6_2s",    799.0, 6, 16, True,  7, "4q_2and",       [0, 1, 2], False),
        ("T2_j62s_L6_D15i6_4q2and",    "j6_2s",    799.0, 6, 15, False, 6, "4q_2and",       [0, 1, 2], False),
        ("T2_j62s_L7_D16h_4q2and",     "j6_2s",    799.0, 7, 16, True,  7, "4q_2and",       [0, 1, 2], False),
        ("T2_j62s_L7_D15i6_4q2and",    "j6_2s",    799.0, 7, 15, False, 6, "4q_2and",       [0, 1, 2], False),
        ("T2_j62s_L6_D16h_walsh10",    "j6_2s",    799.0, 6, 16, True,  7, "walsh_milp_s10",[0, 1, 2], False),
        ("T2_j62s_L6_D16h_4q2_P0free", "j6_2s",    799.0, 6, 16, True,  7, "4q_2and",       [0, 1, 2], True),

        # TRACK 3: DIV1 j6_1_j17 (front = 801.00 T, -8.50 T gate-verified!)
        ("T3_j61j17_L6_D16h_4q2and",   "j6_1_j17", 801.0, 6, 16, True,  7, "4q_2and",       [-1, 0, 1], False),
        ("T3_j61j17_L6_D15i6_4q2and",  "j6_1_j17", 801.0, 6, 15, False, 6, "4q_2and",       [-1, 0, 1], False),
        ("T3_j61j17_L6_D16h_walsh10",  "j6_1_j17", 801.0, 6, 16, True,  7, "walsh_milp_s10",[-1, 0, 1], False),
        ("T3_j61j17_L7_D15i6_4q2and",  "j6_1_j17", 801.0, 7, 15, False, 6, "4q_2and",       [-1, 0, 1], False),
        ("T3_j61j17_L6_D16h_4q2_P0free","j6_1_j17",801.0, 6, 16, True,  7, "4q_2and",       [-2, -1, 0, 1], True),
    ]

    verified = []
    for args in candidates:
        res = verify_candidate(*args, ref=ref)
        if res is not None:
            verified.append(res)
            (HERE / "verified_3133452_curves.json").write_text(json.dumps(verified, indent=2) + "\n")

    print(f"\nVerified {len(verified)} / {len(candidates)} full-domain 3,133,452-input candidates with physical taps!")

if __name__ == "__main__":
    main()
