# SPDX-License-Identifier: Apache-2.0
"""Full 3,133,452-input (NO drop63!) verification of:
  1. Zero-T D2_dm1 (-14.00 T in DIV2!) with top (j12, j13, ext, enc) tweaks on:
     aall (749.75 T), a17 (748.75 T), j61 (747.75 T), k9_18 (~748 T), k10_18 (~744 T), k10_17 (~743 T)!
  2. Early-drop + late-drop DIV1 on D2_base (240.50 T):
     k9_17, k10_17, k10_16, k9_15, k10_15, a13_d2base (with 0-T enc fix for x<=63)!
Tests BOTH L=6 and L=7 with FULL physical CNOT taps (solve_physical_taps)!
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
for _p in (ARCH/"council58", ARCH/"council58/engine", ARCH/"council58/engine/vendor",
           ARCH/"neon58_short", ARCH/"o35_curve", HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import explore_short as E
import test_centered as T
import full_domain_verify as FD
from short_parity import lp, apply, objective, N
from round_lp import fit as round_lp_fit, analyze
from short_body import inputs as body_inputs
from screen_v2 import z_bits, folded_square_trunc
from verify_full_domain_taps import eval_cubic_unclamped, check_backend_scale, batches, SN0, BASE_CFG
from screen_track_ab import div2_gen


def div1_mask(Q, delta, adapt_js):
    U = delta.astype(np.int64) << 5
    s = {1: (U < 0).astype(np.int64)}
    B_acc = Q.astype(np.int64).copy()
    wraps = 0
    for j in range(1, 19):
        sj = s[j]; bj = 1 - sj
        sq_pos = 6 - 2 * j
        if sq_pos >= -5:
            T_val = (B_acc << (14 - 2 * j)) + (bj << (sq_pos + 7)) + ((1 + 2 * sj) << (sq_pos + 5))
            cin = 0
        else:
            B_full = (B_acc << 1) | bj
            rsh = -(sq_pos + 7)
            if rsh == -1:
                T_val = B_full << 1; cin = 1
            elif rsh == 1:
                T_val = B_full >> 1; cin = sj
            else:
                T_val = B_full >> rsh
                d_m1 = (B_full >> (rsh - 1)) & 1
                d_m2 = (B_full >> (rsh - 2)) & 1
                cin = np.where(sj == s[7], d_m2, d_m1) if j in adapt_js else d_m1
        U_next = U - (1 - 2 * sj) * (T_val + cin)
        U_w = E._wrap(U_next, 21 - j)
        wraps += int(np.sum(U_next != U_w))
        U = U_w
        s[j + 1] = (U < 0).astype(np.int64)
        B_acc = (B_acc << 1) | bj
    return s, wraps


def div2_dm1_tweak(Q, V_in, j12="s", j13="v0", ext_mode="s13_v0"):
    d = 2 * Q + 1
    V = V_in.astype(np.int64) << 1
    s = {1: (V < 0).astype(np.int64)}
    wraps = 0
    for j in range(1, 20):
        sj = s[j]; sh = 11 - j
        if sh >= 0:
            T_val = d << (sh + 1); cin = 0; ext = 0
        elif sh == -1:
            T_val = (d >> 1) << 1
            if j12 == "s": cin = sj << 1
            elif j12 == "1ms": cin = (1 - sj) << 1
            elif j12 == "1": cin = 2
            elif j12 == "0": cin = 0
            ext = 0
        elif sh == -2:
            T_val = (d >> 2) << 1
            v0 = Q & 1
            if j13 == "v0": cin = v0 << 1
            elif j13 == "nv0": cin = (1 - v0) << 1
            elif j13 == "s": cin = sj << 1
            elif j13 == "1ms": cin = (1 - sj) << 1
            elif j13 == "1": cin = 2
            elif j13 == "0": cin = 0
            ext = 0
        else:
            rsh = -(sh + 1)
            T_val = d >> rsh
            cin = (d >> (rsh - 1)) & 1
            if sh == -3:
                s13 = s[13]; v0 = Q & 1
                if ext_mode == "s13_v0": ext = s13 ^ v0
                elif ext_mode == "1_s13_v0": ext = 1 ^ s13 ^ v0
                elif ext_mode == "0": ext = 0
                elif ext_mode == "1": ext = 1
                elif ext_mode == "s13": ext = s13
                elif ext_mode == "1_s13": ext = 1 ^ s13
                elif ext_mode == "v0": ext = v0
                elif ext_mode == "nv0": ext = 1 ^ v0
            else:
                ext = 0
        V_next = V + ext - (1 - 2 * sj) * (T_val + cin)
        V_w = E._wrap(V_next, max(1, 10 + sh))
        wraps += int(np.sum(V_next != V_w))
        V = V_w
        s[j + 1] = (V < 0).astype(np.int64)
    return s, wraps


def p_raw_from_z2(z2):
    P = -(z2[1] << 19)
    for jj in range(2, 21):
        P += (1 - z2[jj]) << (20 - jj)
    return P

ref = np.load(ARCH / "council58/base.npy", mmap_mode="r")
BACK_T = 500.50
TARGET_C = 58000.0 / 35.0


def build_db(tag, adapt_js, d2_type, j12="s", j13="v0", extm="s13_v0", enc=(1, 2)):
    """Build exact 3,133,452-input DB, check wraps=0, return (p, q, k, wraps)."""
    p_all = np.empty(N, np.int32)
    q_all = np.empty(N, np.uint8)
    k_all = np.empty(N, np.uint8)
    w1_tot = 0; w2_tot = 0
    a8, b9 = enc
    for sl in batches():
        xs = np.arange(sl.start + 1, sl.stop + 1, dtype=np.int64)
        k, n, q, dr = FD.norm_root_full_m(xs, 6, small_n=SN0)
        s1, w1 = div1_mask(q, dr, adapt_js)
        D = E.div2_dividend_m(s1, 18)
        if d2_type == "dm1":
            z2, w2 = div2_dm1_tweak(q, D, j12=j12, j13=j13, ext_mode=extm)
        elif d2_type == "base":
            z2, _, w2 = div2_gen(q, D, F2=1, mode="baseline")
        else:
            raise ValueError(d2_type)
        Praw = p_raw_from_z2(z2)
        P = Praw ^ np.where(k == 8, a8, np.where(k == 9, b9, 0))
        p_all[sl] = P.astype(np.int32)
        q_all[sl] = q.astype(np.uint8)
        k_all[sl] = k.astype(np.uint8)
        w1_tot += w1; w2_tot += w2
    return p_all.astype(np.int64), q_all.astype(np.int64), k_all.astype(np.int64), (w1_tot, w2_tot)


def save_db(tag, p, q, k):
    out = np.empty(N, dtype=[("k", "u1"), ("q", "u1"), ("p", "<i4")])
    out["k"] = k.astype(np.uint8); out["q"] = q.astype(np.uint8); out["p"] = p.astype(np.int32)
    np.save(HERE / f"p_{tag}.npy", out)


def eval_curve_3m(tag, front_T, p, q, k, L, ub, cmode="4q_2and", results_list=None):
    B = 20 - L; half_n = 1 << (B - 1); so = 27 - 2 * L
    tg = np.arange(-half_n, half_n, dtype=np.int64)
    Zg = z_bits(tg, B)
    sq_g, _, _ = folded_square_trunc(Zg, B, so, 16, keep_half=True)
    c3_g = eval_cubic_unclamped(Zg, cmode)
    p_max = int(p.max()); t_top = p_max >> L; sq_top = int(sq_g[t_top + half_n])
    c3_cap = min(60, ((1 << 20) - 2) - 2 * p_max + 1 - sq_top - ub)
    fe = (sq_g + np.minimum(c3_g, c3_cap) + ub) & ~1
    t_idx = (p >> L) + half_n
    old = (p >> L) & 1
    u_even = 2 * p + fe[t_idx]
    H_real = (fe >> 1)[t_idx]
    C_real = ((p & ((1 << L) - 1)) + H_real) >> L
    w0 = np.empty(N, np.int64); w1 = np.empty(N, np.int64)
    for sl in batches():
        qs = q[sl]; ks = k[sl]; us = u_even[sl]
        y0, _ = E.main_m(qs, us, 6); w0[sl] = T.obs_standard(y0, ks)
        y1, _ = E.main_m(qs, us | 1, 6); w1[sl] = T.obs_standard(y1, ks)
    e0 = ((w0.astype(np.uint64) << 28) - ref["ref"]).view(np.int64)
    e1 = ((w1.astype(np.uint64) << 28) - ref["ref"]).view(np.int64)
    sol, both = round_lp_fit([w0, w1], [e0, e1], ref["tol"], BASE_CFG, allow=True, mask=0)
    m_rel = int(sol["margin"])
    if m_rel <= 0:
        print(f"    [REL_FAIL] {tag:28s} L={L} ub={ub:+d} | rel={m_rel:+13,d}", flush=True)
        return None
    db_arr = np.empty(N, dtype=[("q", "u1"), ("k", "u1"), ("p", "i4")])
    db_arr["q"] = q.astype(np.uint8); db_arr["k"] = k.astype(np.uint8); db_arr["p"] = p.astype(np.int32)
    mins = both.min(0); lim = int(both.max(0).min())
    ix = np.flatnonzero(mins < lim)
    order_all = np.argsort(mins[ix])
    if len(order_all) > 4000:
        ix = ix[order_all[:4000]]; order = np.arange(len(ix))
    else:
        order = order_all
    keys, A_mat = body_inputs(db_arr[ix], u_even[ix])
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
            _, A1 = body_inputs(db_arr[sl], u_even[sl])
            decision[sl] ^= np.bitwise_xor.reduce(A1[:, used_idx], 1)
    w_fin = np.where(decision, w1, w0)
    final_fit = lp(w_fin, sol, ref, 0)
    m_fin = final_fit.get("margin", -1)
    if m_fin > 0 and final_fit.get("failures", 1) == 0:
        ph = float(final_fit["phase"])
        y255, r255 = E.main_m(q[:255], u_even[:255] | decision[:255], 6)
        sc_rank, _ = check_backend_scale(q[:255], k[:255], y255, r255)
        f_par_g = fe + (tg & 1)
        step_T = 1 << (L + 1)
        min_sep = int(np.min((step_T * tg + f_par_g)[2:] - (step_T * tg + f_par_g)[:-2]))
        inj = (min_sep > step_T - 2)
        out_T = front_T + BACK_T + ph
        bud = TARGET_C - out_T
        rec = dict(tag=tag, L=L, ub=ub, front_T=front_T, ph_T=round(ph, 4),
                   outer_T=round(out_T, 4), budget_T=round(bud, 4),
                   rel_M=m_rel, fin_M=int(m_fin), inj=bool(inj), sc=int(sc_rank),
                   c3_cap=int(c3_cap), H_real=[int(H_real.min()), int(H_real.max())],
                   C_real=[int(C_real.min()), int(C_real.max())], ntaps=len(used_idx))
        print(f"    [PASS_3M!] {tag:28s} L={L} ub={ub:+d} | H=[{int(H_real.min())},{int(H_real.max())}] C=[{int(C_real.min())},{int(C_real.max())}] | f={front_T:6.2f} ph={ph:6.3f} OUT={out_T:8.3f} BUD={bud:6.3f} | M={m_fin/1e6:5.2f}M inj={inj} sc={sc_rank}", flush=True)
        if results_list is not None:
            results_list.append(rec)
        return rec
    else:
        print(f"    [TAP_FAIL] {tag:28s} L={L} ub={ub:+d} | rel={m_rel/1e6:+.2f}M fin={final_fit.get('negative_screen', m_fin)}", flush=True)
        return None


# Candidate configurations:
# Exact front_T estimates:
#   j61 + D2_base = 761.75
#   D2_dm1 saves EXACTLY -14.00 T (240.50 -> 226.50)
#   DIV1 deltas vs j61 (345.75):
#     aall (8..18): +2.00  | a17 (8..17): +1.00 | j61 (8..16): 0.00
#     a15  (8..15): -3.00  | a14 (8..14): -6.50 | a13 (8..13): -9.50
#     k9_18 (9..18): ~+0.00 (j=8 dm1 saves ~2.0, j=17,18 +2.0)
#     k9_17 (9..17): ~-1.00 | k10_18 (10..18): ~-4.50 | k10_17 (10..17): ~-5.50
#     k10_16 (10..16): ~-6.50 | k10_15 (10..15): ~-9.50
CANDS = [
    # --- Track A1: Zero-T D2_dm1 (-14.00 T in DIV2!) ---
    ("aall_dm1_1ms_v0_v0_e12",    set(range(8, 19)),  "dm1",  "1ms", "v0",  "v0",       (1, 2), 749.75, [(6, 0), (6, 1), (7, 0), (7, 1)]),
    ("aall_dm1_1ms_s_n13v0_e13",  set(range(8, 19)),  "dm1",  "1ms", "s",   "1_s13_v0", (1, 3), 749.75, [(6, 0), (6, 1), (7, 0), (7, 1)]),
    ("aall_dm1_s_1ms_n13v0_e13",  set(range(8, 19)),  "dm1",  "s",   "1ms", "1_s13_v0", (1, 3), 749.75, [(6, 0), (6, 1), (7, 0), (7, 1)]),
    ("aall_dm1_1_v0_v0_e13",      set(range(8, 19)),  "dm1",  "1",   "v0",  "v0",       (1, 3), 749.75, [(6, 0), (7, 0)]),
    ("aall_dm1_1ms_v0_n13v0_e13", set(range(8, 19)),  "dm1",  "1ms", "v0",  "1_s13_v0", (1, 3), 749.75, [(6, 0), (6, 1), (7, 0), (7, 1)]),
    ("a17_dm1_1ms_v0_v0_e12",     set(range(8, 18)),  "dm1",  "1ms", "v0",  "v0",       (1, 2), 748.75, [(6, 0), (6, 1), (7, 0)]),
    ("a17_dm1_s_1ms_n13v0_e13",   set(range(8, 18)),  "dm1",  "s",   "1ms", "1_s13_v0", (1, 3), 748.75, [(6, 0), (6, 1), (7, 0)]),
    ("j61_dm1_1ms_v0_v0_e12",     set(range(8, 17)),  "dm1",  "1ms", "v0",  "v0",       (1, 2), 747.75, [(6, 0), (6, 1)]),
    ("j61_dm1_s_1ms_n13v0_e13",   set(range(8, 17)),  "dm1",  "s",   "1ms", "1_s13_v0", (1, 3), 747.75, [(6, 0), (6, 1)]),
    ("k9_18_dm1_1ms_v0_v0_e12",   set(range(9, 19)),  "dm1",  "1ms", "v0",  "v0",       (1, 2), 747.75, [(6, 0), (6, 1), (7, 0)]),
    ("k10_18_dm1_1ms_v0_v0_e12",  set(range(10, 19)), "dm1",  "1ms", "v0",  "v0",       (1, 2), 743.75, [(6, 0), (6, 1)]),
    # --- Track A2: Early-drop / late-drop DIV1 on D2_base ---
    ("k9_17_d2base",              set(range(9, 18)),  "base", "s",   "v0",  "s13_v0",   (1, 2), 760.75, [(6, 1), (7, 1)]),
    ("k10_17_d2base",             set(range(10, 18)), "base", "s",   "v0",  "s13_v0",   (1, 2), 756.25, [(6, 1), (7, 1)]),
    ("k10_16_d2base",             set(range(10, 17)), "base", "s",   "v0",  "s13_v0",   (1, 2), 755.25, [(6, 1), (7, 1)]),
    ("k10_15_d2base",             set(range(10, 16)), "base", "s",   "v0",  "s13_v0",   (1, 2), 752.25, [(6, 1), (7, 1)]),
    ("k10_14_d2base",             set(range(10, 15)), "base", "s",   "v0",  "s13_v0",   (1, 2), 748.75, [(6, 1)]),
    ("a13_d2base_e13",            set(range(8, 14)),  "base", "s",   "v0",  "s13_v0",   (1, 3), 752.25, [(6, 0), (6, 1), (7, 1)]),
]

results = []
t_start = time.time()
for tag, ajs, d2t, j12, j13, extm, enc, fT, tests in CANDS:
    t0 = time.time()
    p, q, k, (w1, w2) = build_db(tag, ajs, d2t, j12, j13, extm, enc)
    print(f"\n[{tag}] wraps=({w1},{w2}) front~{fT:.2f}T [{time.time()-t0:.1f}s]", flush=True)
    if w1 > 0 or w2 > 0:
        print("    SKIP (wraps > 0)", flush=True)
        continue
    any_pass = False
    for L, ub in tests:
        rec = eval_curve_3m(tag, fT, p, q, k, L, ub, results_list=results)
        if rec is not None:
            any_pass = True
    if any_pass:
        save_db(tag, p, q, k)

results.sort(key=lambda r: r["outer_T"])
print("\n" + "=" * 95)
print(f"TOP VERIFIED ALL-3,133,452-INPUT CHAMPIONS ({len(results)} passed) [{time.time()-t_start:.1f}s]")
print("=" * 95)
for r in results:
    print(f"  L={r['L']} ub={r['ub']:+d} | {r['tag']:28s} | f={r['front_T']:6.2f} ph={r['ph_T']:6.3f} OUT={r['outer_T']:8.3f} BUD={r['budget_T']:6.3f} | M={r['fin_M']/1e6:5.2f}M inj={r['inj']} sc={r['sc']}")

(HERE / "verified_d2dm1_3m.json").write_text(json.dumps(results, indent=2))
