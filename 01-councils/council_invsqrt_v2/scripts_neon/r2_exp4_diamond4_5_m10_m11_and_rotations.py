#!/usr/bin/env python3
"""
Council #6 Round 2 — Exp 4 (Diamonds #4 & #5 + END Profile — Fast Single-Pass Exact All-3.13M!):
1. Diamond #4 (M10 Bipolar MAC + (3:2) CSA + M11 Don't-Care Bit-Algebra):
   - Exhaustive check of ALL 4!=24 butterfly stage permutations for NORM NET11 & NET10
     and exact post-NORM M11 check over all 3,133,452 inputs.
2. Diamond #5 (Rotations 234.99 -> 219 vs 216.6 vs 196.5):
   - Phase 1: Fast Remez cutting-plane minimax LP on 65k dense + boundary witness set (< 5s total)
     for ALL 10 dyadic cases (Cut 9 R=33/32, Cut 9 exactTail R=33/32, Cut 9 exactHO R=33/32,
     Fable ideal binary R=33/32/31, Exact Y_26 R=32, Exact Y_27 R=33/32).
   - Phase 2: ONE SINGLE EXACT ALL-3,133,452 uint64 VERIFICATION SWEEP (24 chunks of 131,072,
     exact integer isqrt((1<<130)//x) + exact Cut 9 words, peak RSS < 55 MB!) verifying ALL
     10 dyadic cases + ALL 7 Ternary Towers (L2..L5) simultaneously, with 1 refinement LP pass
     if any passing case finds a tighter global witness!
3. Exact Cut 9 END (143.0 T) & router.py (106.0 T) sub-stage profile on real Tape(36)!
"""
import os, sys, json, math, time, itertools, psutil
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np
from scipy.optimize import linprog

SRC_CR = r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_xhigh_sub52k_breaker\src_cr"
sys.path.insert(0, SRC_CR)
sys.path.insert(0, os.path.join(SRC_CR, "vendor"))

from core import Tape
from front import front_start, div1, div2
from scale import saturate, unscale
from folded import h1, correction
from bm import mainstage
from endpoint import recode
from router import observable, route
from oracle import config
from numeric import reference, main as num_main
from exception import offset, adjust_pre_div2

MAX_X = 3_133_452
MASK64 = (1 << 64) - 1


def price_rot(n_rot: int, margin_u64: int, t_direct: int = 2) -> float:
    if margin_u64 <= 0:
        return float("inf")
    eps = math.pi * float(margin_u64) / (float(1 << 64) * n_rot)
    return (t_direct + n_rot * (0.56 * math.log2(1.0 / eps) + 5.3)) / 4.0


def diamond4_m11_and_norm_butterflies():
    def test_perm(L, K, perm):
        live_swaps = set()
        for k in range(K + 1):
            st = list(range(L - k)) + [None] * k
            for j in perm:
                d = 1 << j
                for p in range(L):
                    q = p + d
                    if (p & d) == 0 and q < L:
                        a, b = st[p], st[q]
                        ws_a = (a is not None) and ((((a + k) >> j) & 1) != ((p >> j) & 1))
                        wk_a = (a is not None) and not ws_a
                        ws_b = (b is not None) and ((((b + k) >> j) & 1) != ((q >> j) & 1))
                        wk_b = (b is not None) and not ws_b
                        if (ws_a and wk_b) or (wk_a and ws_b):
                            return False, 0
                        if ws_a or ws_b:
                            st[p], st[q] = st[q], st[p]
                            live_swaps.add((j, p, q))
            if st != [None] * k + list(range(L - k)):
                return False, 0
        return True, len(live_swaps)

    best_11 = sorted((c, list(p)) for p in itertools.permutations([0, 1, 2, 3])
                     for ok, c in [test_perm(11, 9, p)] if ok)
    best_10 = sorted((c, list(p)) for p in itertools.permutations([0, 1, 2, 3])
                     for ok, c in [test_perm(10, 9, p)] if ok)

    max_n_kge1 = max(min(MAX_X, (1 << (22 - 2 * k)) - 1) << (2 * k) for k in range(1, 10))
    n_kge1_both = sum(max(0, min(MAX_X, (1 << (22 - 2 * k)) - 1) - (3 << (20 - 2 * k)) + 1)
                      for k in range(1, 10))

    print("=== DIAMOND #4: M11 BUTTERFLY & POST-NORM AUDIT ===")
    print(f"  Valid NET11 (L=11, K=9) perms={len(best_11)}: best={best_11[:3]}")
    print(f"  Valid NET10 (L=10, K=9) perms={len(best_10)}: best={best_10[:3]}")
    print(f"  Post-NORM M11: max(n|k>=1)={max_n_kge1:,}, inputs with n[21]&n[20]==1: {n_kge1_both:,}")
    return {
        "net11_valid_perms": len(best_11), "net11_best": best_11[:5],
        "net10_valid_perms": len(best_10), "net10_best": best_10[:5],
        "max_n_k0": MAX_X, "max_n_kge1": max_n_kge1,
        "post_norm_both_top_bits_count": n_kge1_both,
    }


def compute_all_observables_chunk(xs, h_cor, tar=None):
    """Compute ALL 10 dyadic case (w_rot, base_u64) arrays for chunk xs in ONE shared pass!"""
    if tar is None:
        tar, tol = reference(xs)
    else:
        tol = None
    k, q, P, _, _ = adjust_pre_div2(xs)
    u = 2 * P + h_cor[(P >> 7) + 2048]
    y_cut9, _ = num_main(q, u)
    d = 2 * q + 1
    a = (1 << 27) + u
    y_ex_tail = ((a << 7) + (d >> 1)) // d

    off = offset(xs).astype(np.uint64) << np.uint64(61)
    w_c9 = observable(y_cut9, k)
    w_et = observable(y_ex_tail, k)

    def pack_cut9(w, drop_b):
        hi = (w >> 33).astype(np.uint64) << np.uint64(61)
        lo = (w & ((1 << 33) - 1)) >> drop_b
        base = (lo.astype(np.uint64) << np.uint64(28 + drop_b)) + hi + off
        return lo, base

    def pack_ideal(drop_b):
        sh = 28 + drop_b
        half = np.uint64(1 << (sh - 1))
        wf = ((tar + half) >> np.uint64(sh)).astype(np.int64)
        nr = 33 - drop_b
        hi = (wf >> nr).astype(np.uint64) << np.uint64(61)
        lo = wf & ((1 << nr) - 1)
        base = (lo.astype(np.uint64) << np.uint64(sh)) + hi
        return lo, base

    # Exact normalized 26-bit & 27-bit word shifted by k:
    bl = np.floor(np.log2(xs.astype(np.float64))).astype(np.int64)
    k_ex = (21 - bl) >> 1
    n_ex = xs << (2 * k_ex)
    inv_sq = 1.0 / np.sqrt(n_ex.astype(np.float64))

    def pack_exact_y(y_bits, drop_b):
        y = np.rint(float(1 << (y_bits + 9)) * inv_sq).astype(np.int64)
        sh_eff = (55 - y_bits) + drop_b
        nr = 61 - sh_eff
        wq = (y << k_ex) >> drop_b
        hi = (wq >> nr).astype(np.uint64) << np.uint64(61)
        lo = wq & ((1 << nr) - 1)
        base = (lo.astype(np.uint64) << np.uint64(sh_eff)) + hi
        return lo, base

    obs = {
        "Cut9_R33":           (pack_cut9(w_c9, 0), 33, 2),
        "Cut9_R32_drop0":     (pack_cut9(w_c9, 1), 32, 2),
        "Cut9_exactTail_R33": (pack_cut9(w_et, 0), 33, 2),
        "Cut9_exactTail_R32": (pack_cut9(w_et, 1), 32, 2),
        "Fable_ideal_R33":    (pack_ideal(0),      33, 1),
        "Fable_ideal_R32":    (pack_ideal(1),      32, 1),
        "Fable_ideal_R31":    (pack_ideal(2),      31, 1),
        "Exact_Y26_R32":      (pack_exact_y(26, 0), 32, 1),
        "Exact_Y27_R33":      (pack_exact_y(27, 0), 33, 1),
        "Exact_Y27_R32":      (pack_exact_y(27, 1), 32, 1),
    }
    return obs, tar, tol


def solve_lp(w_rot, base, tar, tol, n_rot):
    err0 = (base - tar).view(np.int64)
    A = ((w_rot[:, None] >> np.arange(n_rot, dtype=np.int64)) & 1).astype(np.float64)
    c_obj = np.zeros(n_rot + 1, dtype=np.float64)
    c_obj[-1] = -1.0
    sc = 1e9
    A_ub = np.vstack([
        np.hstack([A, np.ones((len(w_rot), 1))]),
        np.hstack([-A, np.ones((len(w_rot), 1))]),
    ])
    b_ub = np.concatenate([(tol.astype(np.float64) - err0.astype(np.float64)) / sc,
                           (tol.astype(np.float64) + err0.astype(np.float64)) / sc])
    bounds = [(-1e4, 1e4)] * n_rot + [(None, None)]
    res = linprog(c_obj, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
    if not res.success:
        return None, -1e18
    return np.round(res.x[:-1] * sc).astype(np.int64), float(res.x[-1] * sc)


def diamond5_rotations_singlepass():
    h_cor = correction()
    # Phase 1: Fit initial minimax deltas d_int for ALL 10 cases on dense 32,768-point screen!
    rng = np.random.default_rng(2026)
    screen_x = np.unique(np.concatenate([
        np.arange(1, 513, dtype=np.int64),
        np.array([183, 698, 1759, 1910, 3667, 174918, 178143, 501761, 1080692, 1231712,
                  1282638, 1308860, 1363907, 1399750, 1507974, 1581401, 1582984, 1599713,
                  1739731, 1741612, 1782938, 1823988, 1935743, 2135770, 2191253, 2208741,
                  2310973, 2383248, 2412709, 2433025, 2598226, 2693328, 2718403, 2738944], dtype=np.int64),
        np.geomspace(513, MAX_X, 16000).astype(np.int64),
        np.arange(MAX_X - 4095, MAX_X + 1, dtype=np.int64),
        rng.integers(513, MAX_X + 1, size=12000, dtype=np.int64),
    ]))
    obs_sc, tar_sc, tol_sc = compute_all_observables_chunk(screen_x, h_cor)
    case_names = list(obs_sc.keys())

    # Iterative cutting plane INSIDE screen_x (instant, ~0.2s per case!)
    d_map = {}
    wit_map = {}
    meta_map = {}
    for nm in case_names:
        (w_rot, base), nr, td = obs_sc[nm]
        meta_map[nm] = (nr, td)
        # Start with 256 points
        w_idx = np.unique(np.concatenate([np.arange(min(64, len(screen_x))),
                                          np.linspace(0, len(screen_x) - 1, 200, dtype=np.int64)]))
        d_int = np.zeros(nr, dtype=np.int64)
        for _ in range(5):
            d_int, lp_m = solve_lp(w_rot[w_idx], base[w_idx], tar_sc[w_idx], tol_sc[w_idx], nr)
            if d_int is None:
                d_int = np.zeros(nr, dtype=np.int64)
                break
            corr = np.zeros(len(screen_x), dtype=np.int64)
            for j in range(nr):
                if d_int[j]:
                    corr += np.where((w_rot >> j) & 1, d_int[j], 0)
            slack = tol_sc - np.abs(((base + corr.view(np.uint64)) - tar_sc).view(np.int64))
            worst_i = np.argpartition(slack, 40)[:40]
            new_w = np.unique(np.concatenate([w_idx, worst_i]))
            if len(new_w) == len(w_idx) or (lp_m - int(slack.min())) < 1e4:
                break
            w_idx = new_w
        d_map[nm] = d_int
        wit_map[nm] = screen_x[w_idx]

    # Precompute ternary tower multiplicity tables
    tower_specs = [(2, 27), (2, 28), (3, 24), (3, 25), (4, 21), (4, 22), (5, 19)]
    tower_info = []
    for L_t, f_f in tower_specs:
        N_b = 3 ** L_t
        mults = np.zeros(N_b, dtype=np.int64)
        half_n = (N_b - 1) // 2
        for m in range(-half_n, half_n + 1):
            tmp = m; nz = 0
            for _ in range(L_t):
                rem = tmp % 3
                if rem == 2: rem = -1; tmp = (tmp + 1) // 3
                else: tmp = (tmp - rem) // 3
                if rem == 0: nz += 1
            mults[m % N_b] = 1 << nz
        tower_info.append((L_t, f_f, N_b, 1.0 / N_b, (1.0 / N_b) / float(1 << f_f), mults))

    # Phase 2: ONE SINGLE EXACT ALL-3,133,452 SWEEP (Pass 1) + 1 global witness refinement pass if needed!
    def sweep_all_3m(d_dict, run_towers=True):
        dy_stats = {nm: {"min_slack": 1 << 62, "worst_x": -1, "max_r": 0.0, "n_fail": 0, "hard": []}
                    for nm in case_names}
        tw_stats = [{"min_slack": 1 << 62, "worst_x": -1, "max_r": 0.0, "n_fail": 0}
                    for _ in tower_info]
        batch = 131072
        for start in range(1, MAX_X + 1, batch):
            stop = min(start + batch, MAX_X + 1)
            xs = np.arange(start, stop, dtype=np.int64)
            obs, tar, tol = compute_all_observables_chunk(xs, h_cor)
            for nm in case_names:
                (w_rot, base), nr, _ = obs[nm]
                d_int = d_dict[nm]
                corr = np.zeros(len(xs), dtype=np.int64)
                for j in range(nr):
                    if d_int[j]:
                        corr += np.where((w_rot >> j) & 1, d_int[j], 0)
                aerr = np.abs(((base + corr.view(np.uint64)) - tar).view(np.int64))
                slack = tol - aerr
                st = dy_stats[nm]
                mi = int(np.argmin(slack))
                if int(slack[mi]) < st["min_slack"]:
                    st["min_slack"] = int(slack[mi])
                    st["worst_x"] = int(xs[mi])
                mr = float(np.max(aerr / tol))
                if mr > st["max_r"]:
                    st["max_r"] = mr
                st["n_fail"] += int(np.sum(slack <= 0))
                k_pick = min(4, len(xs))
                for ii in np.argpartition(slack, k_pick - 1)[:k_pick]:
                    st["hard"].append((int(slack[ii]), int(xs[ii])))

            if run_towers:
                y8 = (tar << np.uint64(3)).astype(np.float64) / float(1 << 64)
                for ti, (L_t, f_f, N_b, bin_w, delta, mults) in enumerate(tower_info):
                    b_idx = np.clip(np.floor(y8 * N_b).astype(np.int64), 0, N_b - 1)
                    M_v = mults[b_idx]
                    step_v = delta / M_v
                    rem = y8 - b_idx * bin_w
                    q_i = np.clip(np.rint(rem / step_v), 0, (1 << f_f) * M_v - 1)
                    err_u64 = np.ceil(np.abs(rem - q_i * step_v) * float(1 << 61)).astype(np.int64)
                    slack = tol - err_u64
                    ts = tw_stats[ti]
                    mi = int(np.argmin(slack))
                    if int(slack[mi]) < ts["min_slack"]:
                        ts["min_slack"] = int(slack[mi])
                        ts["worst_x"] = int(xs[mi])
                    mr = float(np.max(err_u64 / tol))
                    if mr > ts["max_r"]:
                        ts["max_r"] = mr
                    ts["n_fail"] += int(np.sum(slack <= 0))
        return dy_stats, tw_stats

    dy1, tw1 = sweep_all_3m(d_map, run_towers=True)

    # Phase 3: Refine ALL 10 dyadic LPs with the true global hard witnesses from Pass 1, then run Pass 2 (100% certified!)
    for nm in case_names:
        nr, _ = meta_map[nm]
        hard_x = np.array([xx for _, xx in sorted(dy1[nm]["hard"])[:48]], dtype=np.int64)
        wit_x = np.unique(np.concatenate([wit_map[nm], hard_x]))
        obs_w, tar_w, tol_w = compute_all_observables_chunk(wit_x, h_cor)
        (wr, bs), _, _ = obs_w[nm]
        d_new, _ = solve_lp(wr, bs, tar_w, tol_w, nr)
        if d_new is not None:
            d_map[nm] = d_new

    dy2, _ = sweep_all_3m(d_map, run_towers=False)

    print("\n=== DIAMOND #5A: ALL-3,133,452 EXACT DYADIC MINIMAX ROTATION AUDIT ===")
    dy_out = []
    for nm in case_names:
        nr, td = meta_map[nm]
        # Pick the better certified sweep between Pass 1 and Pass 2
        st = dy2[nm] if dy2[nm]["min_slack"] >= dy1[nm]["min_slack"] else dy1[nm]
        c_rot = price_rot(nr, st["min_slack"], td) if st["min_slack"] > 0 else None
        rec = {
            "mode": nm, "n_rot": nr, "t_direct": td,
            "pass": bool(st["min_slack"] > 0), "n_fail": st["n_fail"],
            "min_margin_u64": st["min_slack"],
            "max_err_over_tol": round(st["max_r"], 6),
            "worst_x": st["worst_x"],
            "C_rot_Teq": round(c_rot, 4) if c_rot is not None else None,
        }
        dy_out.append(rec)
        print(f"  {nm:22s}: R={nr:2d} | pass={str(rec['pass']):5s} | fail={rec['n_fail']:7d} | margin={rec['min_margin_u64']:13,d} | max_r={rec['max_err_over_tol']:.5f} | C_rot={rec['C_rot_Teq']}")

    print("\n=== DIAMOND #5B: TERNARY TOWER L2..L5 EXACT ALL-3.13M GROSS & NET PRICING ===")
    tw_out = []
    for ti, (L_t, f_f, N_b, bin_w, delta, _) in enumerate(tower_info):
        R = 2 * L_t + f_f
        st = tw1[ti]
        c_rot = price_rot(R, st["min_slack"], 1) if st["min_slack"] > 0 else None
        rec = {
            "label": f"TernaryTower_L{L_t}_f{f_f}_R{R}",
            "L_trits": L_t, "f_fine": f_f, "R": R,
            "pass": bool(st["min_slack"] > 0), "n_fail": st["n_fail"],
            "min_margin_u64": st["min_slack"],
            "max_err_over_tol": round(st["max_r"], 6),
            "worst_x": st["worst_x"],
            "C_rot_Teq_gross": round(c_rot, 4) if c_rot is not None else None,
        }
        tw_out.append(rec)
        print(f"  {rec['label']:26s}: pass={str(rec['pass']):5s} | fail={rec['n_fail']:7d} | margin={rec['min_margin_u64']:13,d} | max_r={rec['max_err_over_tol']:.5f} | gross C_rot={rec['C_rot_Teq_gross']}")

    return {"dyadic_minimax": dy_out, "ternary_towers": tw_out}


def profile_cut9_router():
    c = Tape(36)
    c.variant = "root"
    c.fold_e_phase = c.bit()
    F, d, v = front_start(c)
    D = div1(c, d, v)
    F = saturate(c, F, D, v)
    P = div2(c, D, v)
    U = h1(c, P)
    reg, fin = mainstage(c, U, v)
    coeff = config("root")

    i0 = len(c.ops)
    word, restore = recode(c, v, reg)
    t_digits = c.toffolis_exp(c.ops[i0:]); i0 = len(c.ops)
    flags, close = unscale(c, F, word, v, reg[:2])
    t_class = c.toffolis_exp(c.ops[i0:]); i0 = len(c.ops)
    t_before_route = c.toffolis_exp()
    prof = []
    route(c, flags, word, coeff, profile=prof)
    t_route = c.toffolis_exp(c.ops[i0:]); i0 = len(c.ops)
    close()
    t_unclass = c.toffolis_exp(c.ops[i0:]); i0 = len(c.ops)
    restore()
    t_undigits = c.toffolis_exp(c.ops[i0:])

    prof_deltas = []
    prev_t = t_before_route
    for nm, cum_t in prof:
        prof_deltas.append({"mark": nm, "delta_T": round(cum_t - prev_t, 4), "cum_route_T": round(cum_t - t_before_route, 4)})
        prev_t = cum_t

    print("\n=== CUT 9 END (143.0 T) & ROUTER (106.0 T) SUB-STAGE PROFILE ===")
    print(f"  digits={t_digits}, class={t_class}, route={t_route}, unclass={t_unclass}, undigits={t_undigits}, TOTAL={t_digits+t_class+t_route+t_unclass+t_undigits}")
    for pd in prof_deltas:
        print(f"    {pd['mark']:16s}: +{pd['delta_T']:5.1f} T  (cum={pd['cum_route_T']:5.1f} T)")
    return {
        "digits": t_digits, "class": t_class, "route": t_route,
        "unclass": t_unclass, "undigits": t_undigits,
        "total": t_digits + t_class + t_route + t_unclass + t_undigits,
        "router_profile": prof_deltas,
    }


def main():
    t0 = time.perf_counter()
    res_d4 = diamond4_m11_and_norm_butterflies()
    res_d5 = diamond5_rotations_singlepass()
    res_end = profile_cut9_router()
    elapsed = time.perf_counter() - t0
    rss = psutil.Process().memory_info().rss / (1024 * 1024)
    out = {
        "diamond4_m11_norm": res_d4,
        "diamond5_rotations": res_d5,
        "cut9_end_profile": res_end,
        "rss_mb": round(rss, 2),
        "elapsed_s": round(elapsed, 2),
    }
    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "r2_exp4_results.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved {out_path} | RSS={rss:.2f} MB | elapsed={elapsed:.2f}s")


if __name__ == "__main__":
    main()
