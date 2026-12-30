# SPDX-License-Identifier: Apache-2.0
"""TWO MASSIVE TARGETS IN ONE 60s FULL-3,133,452-INPUT VERIFICATION SCRIPT:
  Target 1 (L=6 SUB-1488 T WITH H >= 0!):
    Use GF(2) to find a SINGLE affine hyperplane bit = L(v[0..5], p[2..19]) for 1-AND SWAP_12_21 (+2.00 T)
    that fixes ALL 63 small inputs x=1..63 at ub=+1 (H in [0, 4064], C in [0, 64]!) on:
      - f5_aall_d2dm1  (751.75 T front, rel=+61.13M -> TARGET OUT ~ 1,488 T, BUD ~ 169 T!!)
      - f5_a17_d2dm1   (750.75 T front, rel=+48.23M!)
      - f5_j61_d2dm1   (749.75 T front, rel=+40.77M!)
      - f5_a13_d2base  (754.25 T front, rel=+45.76M on L=6 AND +16.71M on L=7!)
  Target 2 (L=7 SUB-1492 T WITH H >= 0, C in [0, 32] — DROP-IN FOR build_lift_7_3!!):
    Test D2_mux14 (-11.5 T in DIV2!) and D2_mux15 (-8.5 T in DIV2!) on f5_aall, f5_a17, j6_1,
    PLUS f5_aall_d2dm1 with ALL ub in {-1, 0, +1, +2} + 1-AND SWAP_12_21(L(v,p))!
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
            if rsh == -1: T_val = B_full << 1; cin = 1
            elif rsh == 1: T_val = B_full >> 1; cin = sj
            else:
                T_val = B_full >> rsh
                d_m1 = (B_full >> (rsh - 1)) & 1; d_m2 = (B_full >> (rsh - 2)) & 1
                cin = np.where(sj == s[7], d_m2, d_m1) if j in adapt_js else d_m1
        U_next = U - (1 - 2 * sj) * (T_val + cin)
        U_w = E._wrap(U_next, 21 - j)
        wraps += int(np.sum(U_next != U_w))
        U = U_w
        s[j + 1] = (U < 0).astype(np.int64)
        B_acc = (B_acc << 1) | bj
    return s, wraps


def p_raw_from_z2(z2):
    P = -(z2[1] << 19)
    for jj in range(2, 21):
        P += (1 - z2[jj]) << (20 - jj)
    return P


def solve_swap12_hyperplane(Praw63, q63, k63, L, ub, thresh=0.95):
    """Find a minimal-weight affine hyperplane mask over [1, v[0..5], p_raw[2..19]] (25 cols)
    such that SWAP_12_21(bit) gives max |e|/tol < thresh on ALL 63 inputs x=1..63!
    Notice: bit=0 -> (a8=1, b9=2), bit=1 -> (a8=2, b9=1).
    """
    B = 20 - L; half_n = 1 << (B - 1); so = 27 - 2 * L
    tg = np.arange(-half_n, half_n, dtype=np.int64)
    Zg = z_bits(tg, B)
    sq_g, _, _ = folded_square_trunc(Zg, B, so, 16, keep_half=True)
    c3_g = np.minimum(eval_cubic_unclamped(Zg, "4q_2and"), 60)
    fe_g = (sq_g + c3_g + ub) & ~1
    tol63 = ref["tol"][:63]

    # Build feature matrix X (63 x 25): col 0 = 1, cols 1..6 = v[0..5], cols 7..24 = Praw[2..19]
    X = np.zeros((63, 25), dtype=np.uint8)
    X[:, 0] = 1
    v63 = q63 - 64
    for i in range(6):
        X[:, 1 + i] = (v63 >> i) & 1
    for i in range(18):
        X[:, 7 + i] = (Praw63 >> (i + 2)) & 1

    # For each i in 0..62, compute error ratio for bit=0 (d0) and bit=1 (d1)
    r0 = np.zeros(63); r1 = np.zeros(63)
    for i in range(63):
        d0 = 1 if k63[i] == 8 else 2
        d1 = 2 if k63[i] == 8 else 1
        for d, arr in ((d0, r0), (d1, r1)):
            Pi = Praw63[i] ^ d
            u0 = 2 * Pi + fe_g[(Pi >> L) + half_n]
            y0, _ = E.main_m(np.array([q63[i]]), np.array([u0]), 6); w0 = T.obs_standard(y0, np.array([k63[i]]))[0]
            y1, _ = E.main_m(np.array([q63[i]]), np.array([u0 | 1]), 6); w1 = T.obs_standard(y1, np.array([k63[i]]))[0]
            e0 = ((np.uint64(w0) << 28) - ref["ref"][i]).view(np.int64) + apply(np.array([w0]), BASE_CFG["delta"])[0]
            e1 = ((np.uint64(w1) << 28) - ref["ref"][i]).view(np.int64) + apply(np.array([w1]), BASE_CFG["delta"])[0]
            arr[i] = float(min(abs(int(e0)), abs(int(e1))) / tol63[i])

    # Try descending strict thresholds to maximize worst-case margin on x=1..63!
    for th in (0.85, 0.90, 0.94, 0.97, 1.00):
        rows = []; rhs = []
        ok = True
        for i in range(63):
            ok0 = (r0[i] < th); ok1 = (r1[i] < th)
            if not ok0 and not ok1:
                ok = False; break
            if ok0 and not ok1:
                rows.append(X[i]); rhs.append(0)
            elif ok1 and not ok0:
                rows.append(X[i]); rhs.append(1)
        if not ok:
            continue
        if not rows:
            return 0, float(r0.max()), "const0"
        A = np.array(rows, dtype=np.uint8)
        y = np.array(rhs, dtype=np.uint8)
        rank, mask, null = analyze(A, y)
        if mask is not None:
            # Minimize weight (number of wires XORed) using nullspace!
            for _ in range(3):
                for nv in sorted(null, key=lambda z: z.bit_count()):
                    if (mask ^ nv).bit_count() < mask.bit_count():
                        mask ^= nv
            # Evaluate actual max ratio
            bits = np.zeros(63, dtype=np.int64)
            for c in range(25):
                if (mask >> c) & 1:
                    bits ^= X[:, c]
            rmax = float(np.where(bits == 0, r0, r1).max())
            names = []
            if mask & 1: names.append("1")
            for c in range(1, 7):
                if (mask >> c) & 1: names.append(f"v[{c-1}]")
            for c in range(7, 25):
                if (mask >> c) & 1: names.append(f"p[{c-5}]")
            return int(mask), rmax, "^".join(names) or "0"
    return None, 99.0, "INFEAS"


def apply_swap12_mask(Praw, q, k, mask):
    bit = np.full(len(Praw), mask & 1, dtype=np.int64)
    v = q - 64
    for c in range(1, 7):
        if (mask >> c) & 1:
            bit ^= (v >> (c - 1)) & 1
    for c in range(7, 25):
        if (mask >> c) & 1:
            bit ^= (Praw >> (c - 5)) & 1
    a8 = np.where(bit == 0, 1, 2)
    b9 = np.where(bit == 0, 2, 1)
    return Praw ^ np.where(k == 8, a8, np.where(k == 9, b9, 0))


def verify_3m(tag, front_T, p, q, k, L, ub, results_list, save_under=1495.0):
    t0 = time.time()
    B = 20 - L; half_n = 1 << (B - 1); so = 27 - 2 * L
    tg = np.arange(-half_n, half_n, dtype=np.int64)
    Zg = z_bits(tg, B)
    sq_g, _, _ = folded_square_trunc(Zg, B, so, 16, keep_half=True)
    c3_g = eval_cubic_unclamped(Zg, "4q_2and")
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
        print(f"  [REL_FAIL] {tag:34s} L={L} ub={ub:+d} | rel={m_rel:+13,d} ({time.time()-t0:.1f}s)", flush=True)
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
                   C_real=[int(C_real.min()), int(C_real.max())],
                   taps=[keys[i] for i in used_idx], ntaps=len(used_idx),
                   delta=list(final_fit["delta"]))
        print(f"  [PASS_3M!!] {tag:34s} L={L} ub={ub:+d} | H=[{int(H_real.min())},{int(H_real.max())}] C=[{int(C_real.min())},{int(C_real.max())}] | f={front_T:6.2f} ph={ph:6.3f} OUT={out_T:8.3f} BUD={bud:6.3f} | rel={m_rel/1e6:5.2f}M fin={m_fin/1e6:5.2f}M inj={inj} sc={sc_rank} ({time.time()-t0:.1f}s)", flush=True)
        results_list.append(rec)
        if out_T < save_under:
            np.save(HERE / f"p_{tag}.npy", db_arr)
        return rec
    else:
        print(f"  [TAP_FAIL ] {tag:34s} L={L} ub={ub:+d} | rel={m_rel/1e6:+.2f}M fin={final_fit.get('negative_screen', m_fin)} ({time.time()-t0:.1f}s)", flush=True)
        return None


results = []

print("=" * 100)
print("TARGET 1: 1-AND SWAP_12_21(hyperplane) AT ub=+1 (H in [0, 4064]!) ON D2_dm1 & a13")
print("=" * 100, flush=True)
for base_tag, base_fT, tests in [
    ("f5_aall_d2dm1",  749.75, [(6, +1), (6, 0), (7, 0)]),
    ("f5_a17_d2dm1",   748.75, [(6, +1)]),
    ("f5_j61_d2dm1",   747.75, [(6, +1)]),
    ("f5_a13_d2base",  752.25, [(6, +1), (7, +1)]),
]:
    db = np.load(HERE / f"p_{base_tag}.npy", mmap_mode="r")
    p_orig = db["p"].astype(np.int64); q = db["q"].astype(np.int64); k = db["k"].astype(np.int64)
    Praw = p_orig ^ np.where(k == 8, 1, np.where(k == 9, 2, 0))
    for L, ub in tests:
        mask, rmax, expr = solve_swap12_hyperplane(Praw[:63], q[:63], k[:63], L, ub)
        print(f"  {base_tag} L={L} ub={ub:+d}: mask={mask} rmax={rmax:.3f} expr={expr}", flush=True)
        if mask is not None:
            fT = base_fT + (0.0 if mask == 0 else 2.00)
            p_new = apply_swap12_mask(Praw, q, k, mask)
            rec = verify_3m(f"{base_tag}_swH_L{L}u{ub}", fT, p_new, q, k, L, ub, results, save_under=1498.0)
            if rec is not None:
                rec["swap_mask"] = mask; rec["swap_expr"] = expr

print("\n" + "=" * 100)
print("TARGET 2: D2_mux14 (-11.5 T) & D2_mux15 (-8.5 T) ON aall / a17 / j61 FOR L=6 AND L=7!")
print("=" * 100, flush=True)
# Exact DIV2_mux14 & DIV2_mux15 savings vs o35_div2 (240.50 T):
#   o35_div2 j=15..19+D2_LOW = 42.50 T (j=15: 12.50, j=16..19+D2_LOW: 30.00)
#   D2_mux14 (j=14 mux, j=15..19 dm1 with u[-1] kept live OR replayed via 1 CCX):
#     Wait: j=15..19 with dm1 & u[-1] virtual-after-j14 (free u[-1] after j=14? No, keep u[-1] live
#     through j=15..19 -> j=15..19 = 10+8+6+4+2 = 30.00 T + D2_LOW(1 CCX) = 31.00 T -> saves -11.50 T!)
#   D2_mux15 (j=14,15 mux, j=16..19 dm1): j=16..19 = 8+6+4+2 = 20.00 + D2_LOW(2 CCX) = 22.00 -> saves -8.00 T!
#   D2_mux16 (j=14..16 mux, j=17..19 dm1): j=17..19 = 6+4+2 = 12.00 + D2_LOW(3 CCX) = 15.00 -> saves -5.50 T!
for d1_name, ajs, d1_delta in [
    ("aall", set(range(8, 19)), +2.00),
    ("a17",  set(range(8, 18)), +1.00),
    ("j61",  set(range(8, 17)),  0.00),
]:
    for mux_u, d2_sav in [(14, -11.50), (15, -8.00), (16, -5.50)]:
        t0 = time.time()
        Praw = np.empty(N, np.int64); q_all = np.empty(N, np.int64); k_all = np.empty(N, np.int64)
        w1_t = w2_t = 0
        for sl in batches():
            xs = np.arange(sl.start + 1, sl.stop + 1, dtype=np.int64)
            k, _, q, dr = FD.norm_root_full_m(xs, 6, small_n=SN0)
            s1, w1 = div1_mask(q, dr, ajs)
            D = E.div2_dividend_m(s1, 18)
            z2, _, w2 = div2_partial(q, D, F2=1, mux_upto=mux_u)
            Praw[sl] = p_raw_from_z2(z2); q_all[sl] = q; k_all[sl] = k
            w1_t += w1; w2_t += w2
        base_fT = 761.75 + d1_delta + d2_sav
        print(f"\n--- {d1_name} + D2_mux{mux_u} | wraps=({w1_t},{w2_t}) front~{base_fT:.2f}T [{time.time()-t0:.1f}s] ---", flush=True)
        if w1_t > 0 or w2_t > 0:
            continue
        for L in (6, 7):
            # First test default 0-T enc=(1,2) at ub=+1!
            p0 = Praw ^ np.where(k_all == 8, 1, np.where(k_all == 9, 2, 0))
            r0 = verify_3m(f"{d1_name}_d2m{mux_u}_0T", base_fT, p0, q_all, k_all, L, +1, results, save_under=1498.0)
            if r0 is None:
                # Check if 1-AND SWAP_12_21 hyperplane rescues it!
                mask, rmax, expr = solve_swap12_hyperplane(Praw[:63], q_all[:63], k_all[:63], L, +1)
                if mask is not None and mask != 0:
                    p1 = apply_swap12_mask(Praw, q_all, k_all, mask)
                    r1 = verify_3m(f"{d1_name}_d2m{mux_u}_swH", base_fT + 2.00, p1, q_all, k_all, L, +1, results, save_under=1498.0)
                    if r1 is not None:
                        r1["swap_mask"] = mask; r1["swap_expr"] = expr

results.sort(key=lambda r: r["outer_T"])
print("\n" + "=" * 100)
print(f"GRAND LEADERBOARD ({len(results)} FULL-3,133,452-INPUT VERIFIED CHAMPIONS)")
print("=" * 100)
for r in results:
    print(f"  L={r['L']} ub={r['ub']:+d} | {r['tag']:34s} | f={r['front_T']:6.2f} ph={r['ph_T']:6.3f} OUT={r['outer_T']:8.3f} BUD={r['budget_T']:6.3f} | M={r['fin_M']/1e6:5.2f}M H={r['H_real']} C={r['C_real']} inj={r['inj']} sc={r['sc']}")

(HERE / "ub1_and_l7_champions.json").write_text(json.dumps(results, indent=2))
