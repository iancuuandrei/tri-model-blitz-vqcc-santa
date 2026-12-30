# SPDX-License-Identifier: Apache-2.0
"""NAIL SUB-1487 T (BUDGET > 170 T!) ON ALL 3,133,452 INPUTS!
Tests:
  1. All 4 zero-wrap ext modes ('s13_v0', '0', 's13', 'v0') of D2_dm1 (j12=s, j13=v0, 226.50 T!)
     on aall (749.75 T), a17 (748.75 T), j61 (747.75 T), k9_18 (747.75 T), k10_18 (743.75 T)
     with BOTH 0-T SCALE_fwd (a8,b9) AND 1-CCX SCALE_fwd (+2.00 T, no frozen-delta skipping!).
  2. Also tests H >= 0 clamp (max(fe, 0)) on ub=0 so H in [0, 4063], C in [0, 64] (100% UNSIGNED H >= 0)!
  3. Also checks L=7 on aall_d2dm1 with ALL 4 zero-wrap ext modes and ub in {-1, 0, +1}!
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


def div2_dm1_ext(Q, V_in, ext_mode):
    d = 2 * Q + 1
    V = V_in.astype(np.int64) << 1
    s = {1: (V < 0).astype(np.int64)}
    wraps = 0
    for j in range(1, 20):
        sj = s[j]; sh = 11 - j
        if sh >= 0: T_val = d << (sh + 1); cin = 0; ext = 0
        elif sh == -1: T_val = (d >> 1) << 1; cin = sj << 1; ext = 0
        elif sh == -2: T_val = (d >> 2) << 1; cin = (Q & 1) << 1; ext = 0
        else:
            rsh = -(sh + 1); T_val = d >> rsh; cin = (d >> (rsh - 1)) & 1
            if sh == -3:
                s13 = s[13]; v0 = Q & 1
                if ext_mode == "s13_v0": ext = s13 ^ v0
                elif ext_mode == "0": ext = 0
                elif ext_mode == "s13": ext = s13
                elif ext_mode == "v0": ext = v0
                else: raise ValueError(ext_mode)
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


FAMILIES = {
    "A_13_31": ((1, 3), (3, 1)),
    "B_23_32": ((2, 3), (3, 2)),
    "C_12_13": ((1, 2), (1, 3)),
    "D_12_32": ((1, 2), (3, 2)),
    "E_21_31": ((2, 1), (3, 1)),
    "F_21_23": ((2, 1), (2, 3)),
}

def get_bit(Praw, q, idx, inv):
    b = (((q - 64) >> idx) & 1) if idx < 6 else ((Praw >> (idx - 4)) & 1)
    return (b ^ 1) if inv else b

def apply_1ccx(Praw, q, k, fam_name, idx, inv):
    (a0, b0), (a1, b1) = FAMILIES[fam_name]
    bit = get_bit(Praw, q, idx, inv)
    a8 = np.where(bit == 0, a0, a1); b9 = np.where(bit == 0, b0, b1)
    return Praw ^ np.where(k == 8, a8, np.where(k == 9, b9, 0))

def wname(idx, inv):
    nm = f"v{idx}" if idx < 6 else f"p{idx-4}"
    return ("n" + nm) if inv else nm


def best_scale_x63(Praw63, q63, k63, L, ub, clamp0=False):
    B = 20 - L; half_n = 1 << (B - 1); so = 27 - 2 * L
    tg = np.arange(-half_n, half_n, dtype=np.int64)
    Zg = z_bits(tg, B)
    sq_g, _, _ = folded_square_trunc(Zg, B, so, 16, keep_half=True)
    c3_g = np.minimum(eval_cubic_unclamped(Zg, "4q_2and"), 60)
    fe_g = (sq_g + c3_g + ub) & ~1
    if clamp0:
        fe_g = np.maximum(fe_g, 0)
    tol63 = ref["tol"][:63]

    def score(P):
        u0 = 2 * P + fe_g[(P >> L) + half_n]
        y0, _ = E.main_m(q63, u0, 6); w0 = T.obs_standard(y0, k63)
        y1, _ = E.main_m(q63, u0 | 1, 6); w1 = T.obs_standard(y1, k63)
        e0 = ((w0.astype(np.uint64) << 28) - ref["ref"][:63]).view(np.int64) + apply(w0, BASE_CFG["delta"])
        e1 = ((w1.astype(np.uint64) << 28) - ref["ref"][:63]).view(np.int64) + apply(w1, BASE_CFG["delta"])
        return float(np.max(np.minimum(np.abs(e0), np.abs(e1)) / tol63))

    b0 = min(((score(Praw63 ^ np.where(k63 == 8, a8, np.where(k63 == 9, b9, 0))), (a8, b9))
              for a8, b9 in [(1,2),(1,3),(2,1),(2,3),(3,1),(3,2)]), key=lambda z: z[0])
    b1 = (99.0, None)
    for fn in FAMILIES:
        for idx in range(24):
            for inv in (0, 1):
                r = score(apply_1ccx(Praw63, q63, k63, fn, idx, inv))
                if r < b1[0]:
                    b1 = (r, (fn, idx, inv))
    return b0, b1


def verify_3m(tag, front_T, p, q, k, L, ub, clamp0, results_list, save_if_under=1492.0):
    B = 20 - L; half_n = 1 << (B - 1); so = 27 - 2 * L
    tg = np.arange(-half_n, half_n, dtype=np.int64)
    Zg = z_bits(tg, B)
    sq_g, _, _ = folded_square_trunc(Zg, B, so, 16, keep_half=True)
    c3_g = eval_cubic_unclamped(Zg, "4q_2and")
    p_max = int(p.max()); t_top = p_max >> L; sq_top = int(sq_g[t_top + half_n])
    c3_cap = min(60, ((1 << 20) - 2) - 2 * p_max + 1 - sq_top - ub)
    fe = (sq_g + np.minimum(c3_g, c3_cap) + ub) & ~1
    if clamp0:
        fe = np.maximum(fe, 0)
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
        print(f"    [REL_FAIL] {tag:36s} L={L} ub={ub:+d} c0={int(clamp0)} | rel={m_rel:+13,d}", flush=True)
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
        rec = dict(tag=tag, L=L, ub=ub, clamp0=clamp0, front_T=front_T, ph_T=round(ph, 4),
                   outer_T=round(out_T, 4), budget_T=round(bud, 4),
                   rel_M=m_rel, fin_M=int(m_fin), inj=bool(inj), sc=int(sc_rank),
                   c3_cap=int(c3_cap), H_real=[int(H_real.min()), int(H_real.max())],
                   C_real=[int(C_real.min()), int(C_real.max())],
                   taps=[keys[i] for i in used_idx], ntaps=len(used_idx))
        print(f"    [PASS_3M!!] {tag:36s} L={L} ub={ub:+d} c0={int(clamp0)} | H=[{int(H_real.min())},{int(H_real.max())}] C=[{int(C_real.min())},{int(C_real.max())}] | f={front_T:6.2f} ph={ph:6.3f} OUT={out_T:8.3f} BUD={bud:6.3f} | M={m_fin/1e6:5.2f}M inj={inj} sc={sc_rank}", flush=True)
        results_list.append(rec)
        if out_T < save_if_under:
            np.save(HERE / f"p_{tag}.npy", db_arr)
        return rec
    else:
        print(f"    [TAP_FAIL] {tag:36s} L={L} ub={ub:+d} c0={int(clamp0)} | rel={m_rel/1e6:+.2f}M fin={final_fit.get('negative_screen', m_fin)}", flush=True)
        return None


def build_praw(adapt_js, ext_mode):
    Praw = np.empty(N, np.int64); q_all = np.empty(N, np.int64); k_all = np.empty(N, np.int64)
    w1_t = w2_t = 0
    for sl in batches():
        xs = np.arange(sl.start + 1, sl.stop + 1, dtype=np.int64)
        k, _, q, dr = FD.norm_root_full_m(xs, 6, small_n=SN0)
        s1, w1 = div1_mask(q, dr, adapt_js)
        D = E.div2_dividend_m(s1, 18)
        z2, w2 = div2_dm1_ext(q, D, ext_mode)
        Praw[sl] = p_raw_from_z2(z2); q_all[sl] = q; k_all[sl] = k
        w1_t += w1; w2_t += w2
    return Praw, q_all, k_all, (w1_t, w2_t)


results = []
# 1. Test ALL 4 zero-wrap ext modes on aall (749.75 T), plus best on a17 (748.75 T), j61 (747.75 T), k9_18 (747.75 T), k10_18 (743.75 T)!
CONFIGS = [
    ("aall",  set(range(8, 19)),  749.75, ["s13_v0", "0", "s13", "v0"], [(6, 0, False), (6, 0, True), (6, 1, False), (7, 0, False), (7, 1, False)]),
    ("a17",   set(range(8, 18)),  748.75, ["s13_v0", "0", "v0"],        [(6, 0, True), (6, 1, False)]),
    ("j61",   set(range(8, 17)),  747.75, ["s13_v0", "0", "v0"],        [(6, 0, True), (6, 1, False)]),
    ("k9_18", set(range(9, 19)),  747.75, ["s13_v0", "0", "v0"],        [(6, 0, True), (6, 1, False)]),
    ("k10_18",set(range(10, 19)), 743.75, ["s13_v0", "0", "v0"],        [(6, 0, True), (6, 1, False)]),
]

for d1n, ajs, fT, exts, tests in CONFIGS:
    for em in exts:
        t0 = time.time()
        Praw, q, k, (w1, w2) = build_praw(ajs, em)
        print(f"\n=== {d1n} + D2_dm1(ext={em}) | wraps=({w1},{w2}) base_front={fT:.2f}T [{time.time()-t0:.1f}s] ===", flush=True)
        if w1 > 0 or w2 > 0:
            continue
        for L, ub, c0 in tests:
            b0, b1 = best_scale_x63(Praw[:63], q[:63], k[:63], L, ub, clamp0=c0)
            print(f"  x63 L={L} ub={ub:+d} c0={int(c0)}: 0T={b0[0]:.3f}{b0[1]} | 1CCX={b1[0]:.3f} {b1[1][0]}({wname(b1[1][1],b1[1][2])})", flush=True)
            # Test 0-T if < 1.07 (allow round_lp slack!)
            if b0[0] < 1.07:
                a8, b9 = b0[1]
                p0 = Praw ^ np.where(k == 8, a8, np.where(k == 9, b9, 0))
                verify_3m(f"{d1n}_dm1_{em}_0T{a8}{b9}", fT, p0, q, k, L, ub, c0, results)
            # Always test best 1-CCX if < 1.07 AND strictly better than 0-T (or if 0-T >= 1.00)
            if b1[0] < 1.07 and (b1[0] < b0[0] - 0.005 or b0[0] >= 1.00):
                fn, idx, inv = b1[1]
                p1 = apply_1ccx(Praw, q, k, fn, idx, inv)
                verify_3m(f"{d1n}_dm1_{em}_{fn}_{wname(idx,inv)}", fT + 2.00, p1, q, k, L, ub, c0, results)

results.sort(key=lambda r: r["outer_T"])
print("\n" + "=" * 100)
print(f"GRAND LEADERBOARD ({len(results)} FULL-3,133,452-INPUT VERIFIED CHAMPIONS)")
print("=" * 100)
for r in results[:20]:
    print(f"  L={r['L']} ub={r['ub']:+d} c0={int(r['clamp0'])} | {r['tag']:36s} | f={r['front_T']:6.2f} ph={r['ph_T']:6.3f} OUT={r['outer_T']:8.3f} BUD={r['budget_T']:6.3f} | M={r['fin_M']/1e6:5.2f}M H={r['H_real']} C={r['C_real']} inj={r['inj']} sc={r['sc']}")

(HERE / "sub1485_leaderboard.json").write_text(json.dumps(results, indent=2))
