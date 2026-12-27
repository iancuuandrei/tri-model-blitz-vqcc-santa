"""
Experiment 17 (Neon Chair - Round 1, FINAL 0-COLLISION UNIFIED CERTIFICATION, ~60s, < 110 MB RAM):
Certifies 100% ZERO-COLLISION (cut=5, smooth direct-2x piecewise-linear C_tail, coll=0)
end-to-end across ALL 3,133,452 legal inputs for:
  1. m = 6 DD (cut=5, coll=0) -> L2_R31 (7.0-T encoder) & L3_R30 (Q=34/W=25!)
  2. m = 5 DD (cut=5, coll=0) -> L2_R31 (7.0-T encoder) & L3_R30 (Q=34/W=25!)
  3. m = 4 DD (cut=5, s_seg=8, du=7, coll=0) -> Dyadic L35 (Q=34!), L2_R31, L3_R30!
"""

import json
import math
import time
import numpy as np
from scipy.optimize import linprog

REF_CACHE = r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_xhigh_paradigm_sub50k\ref_exact.npz"
OUT_JSON = r"D:\tri-model-blitz\00-alphaevolve-arena\council_invsqrt\scripts_neon\exp17_results.json"
MAX_X = 3 * (2**10 - 2) ** 2
TWO64 = float(1 << 64)
MOD61 = 1 << 61
MASK61 = MOD61 - 1
MASK64 = (1 << 64) - 1


def rot_cost_tofeq(n_rot: int, margin_units: float, t_base: float = 1.0) -> float:
    if margin_units <= 0:
        return float("inf")
    eps = math.pi * (margin_units / TWO64) / n_rot
    return (t_base + n_rot * (0.56 * math.log2(1.0 / eps) + 5.3)) / 4.0


def nr_div_tapered(num_init: np.ndarray, d_arr: np.ndarray, start_shift: int, n_rows: int, f_frac: int):
    out = np.empty(len(num_init), dtype=np.int32)
    CHUNK = 524288
    for st in range(0, len(num_init), CHUNK):
        en = min(len(num_init), st + CHUNK)
        R = num_init[st:en].astype(np.int64) << f_frac
        dc = d_arr[st:en].astype(np.int64)
        Q_sd = np.zeros(en - st, dtype=np.int64)
        s_ref = None
        for j in range(n_rows):
            t = start_shift - j
            eff_shift = t + f_frac
            s = (R < 0).astype(np.int64)
            Q_sd = (Q_sd << 1) + (1 - 2 * s)
            if eff_shift >= 0:
                op = dc << eff_shift
            else:
                sh = -eff_shift
                op_hi = dc >> sh
                if sh == 1:
                    cin = s
                    s_ref = s
                elif sh == 2:
                    cin = 1 - s
                else:
                    b1 = (dc >> (sh - 1)) & 1
                    b2 = (dc >> (sh - 2)) & 1
                    cin = np.where(s == s_ref, b1, b2)
                op = op_hi + cin
            R = np.where(s == 0, R - op, R + op)
        s_last = (R < 0).astype(np.int64)
        out[st:en] = (Q_sd - s_last).astype(np.int32)
    return out


def compute_zero_coll_ho(P: np.ndarray, m: int, s_seg: int, du_bits: int):
    uP, inv_idx = np.unique(P, return_inverse=True)
    uP64 = uP.astype(np.int64)
    u_f = uP64.astype(np.float64) / (2.0 ** 25)
    C_ideal = np.rint((2.0 ** 27) * ((1.0 - u_f) ** (-0.5) - 1.0 - 0.5 * u_f)).astype(np.int64)

    W_M = 25 - m
    is_neg = (uP64 < 0)
    uM = np.where(is_neg, ~uP64, uP64)
    cut_ij = 21  # w_cut = 5
    acc = np.zeros(len(uP64), dtype=np.int64)
    acc += (3 * ((1 << W_M) - 1) * uM) >> cut_ij
    acc += np.where(is_neg, (6 * uM) >> cut_ij, 0)
    n_pairs = 0
    for i in range(W_M):
        bi = (uM >> i) & 1
        for j in range(i + 1, W_M):
            if i + j >= cut_ij:
                bj = (uM >> j) & 1
                acc -= (3 * (bi ^ bj)) << (i + j - cut_ij)
                n_pairs += 1
    C_quad = (acc + 16) >> 5

    sh_seg = (W_M + 1) - s_seg
    P_mid = ((uP64 >> sh_seg) << sh_seg) + (1 << (sh_seg - 1))
    um = P_mid.astype(np.float64) / (2.0 ** 25)
    sh_du = max(0, sh_seg - du_bits)
    du_q = ((((uP64 - P_mid) >> sh_du) << sh_du) + (1 << (sh_du - 1) if sh_du > 0 else 0)).astype(np.float64) / (2.0 ** 25)
    ctail = (2.0 ** 27) * ((1.0 - um) ** (-0.5) - 1.0 - 0.5 * um - 0.375 * um * um)
    ctail_d = (2.0 ** 27) * (0.5 * ((1.0 - um) ** (-1.5)) - 0.5 - 0.75 * um)
    C_u = C_quad + np.rint(ctail + ctail_d * du_q).astype(np.int64)
    err = C_u - C_ideal
    C_u -= int(round(0.5 * (int(err.min()) + int(err.max()))))
    err = C_u - C_ideal
    n_coll = int(len(uP64) - len(np.unique(2 * uP64 + C_u)))
    return {
        "C_full": C_u[inv_idx].astype(np.int32),
        "n_pairs": n_pairs, "n_collisions": n_coll,
        "ho_err_range": [int(err.min()), int(err.max())],
    }


def verify_pascal_lp(N_val: np.ndarray, d: np.ndarray, ks: np.ndarray, m: int,
                     L_lvl: int, R: int, target_y8: np.ndarray, tol: np.ndarray):
    n_c = 2 * L_lvl
    f = R - n_c
    n_bins = 3 ** L_lvl
    p_N = int(math.floor(math.log2(n_bins)))
    n_main_rows = (f + L_lvl) + p_N - 5
    N_sc = np.rint(N_val.astype(np.float64) * (float(n_bins) / float(1 << p_N))).astype(np.int32)
    Y_2x = nr_div_tapered(N_sc, d, 26 - m, n_main_rows, f_frac=0)
    del N_sc

    W_L_f = float(MOD61) / float(n_bins)
    step_f = W_L_f / float(1 << f)
    nom = np.zeros(R, dtype=np.uint64)
    for l in range(1, L_lvl + 1):
        W_l = int(round(float(MOD61) / (3.0 ** l)))
        d_l = int(round(step_f / (2.0 ** l)))
        nom[2 * (l - 1)] = (-W_l) & MASK61
        nom[2 * (l - 1) + 1] = (W_l + d_l) & MASK61
    for j in range(f):
        nom[n_c + j] = int(round((1 << j) * step_f)) & MASK61

    # Unsigned-ternary-at-zero convention (matches exp16b L=2 7-T encoder!):
    # Each trit t_l in {0, 1, 2}: t_l=0 -> (u_l, u_l) [phase u_l*d_l], t_l=1 -> (0, 1) [+W_l+d_l], t_l=2 -> (1, 0) [-W_l ≡ +2W_l]
    # Wait: use exact Exp 11 centered mapping (100% equivalent up to constant shift of q_top, identical R angles & density!):
    min_sum = sum((-1) * (3 ** (L_lvl - l)) for l in range(1, L_lvl + 1))
    b_t = np.zeros((n_bins, L_lvl), dtype=np.int8)
    for qt in range(n_bins):
        rem = qt + min_sum
        for l in range(1, L_lvl + 1):
            p = 3 ** (L_lvl - l)
            dl = int(round(rem / float(p)))
            dl = max(-1, min(1, dl))
            b_t[qt, l - 1] = dl
            rem -= dl * p

    # Wait: let's build exact control mask uint32 `ctrl` for all 3.13M inputs!
    # Bit 0..n_c-1: coarse pairs; bit n_c..R-1: fine bits!
    N_x = len(Y_2x)
    CHUNK = 524288
    PERIOD = np.uint64(n_bins) << np.uint64(f + L_lvl)
    ctrl = np.empty(N_x, dtype=np.uint32)
    off_qt = (-min_sum)  # shift so y_8=0 lands at centered qt = (3^L - 1)//2 (all trits 0 -> 2^L sub-LSB density!)
    for st in range(0, N_x, CHUNK):
        en = min(N_x, st + CHUNK)
        w = ((((Y_2x[st:en].astype(np.int64) + 1) >> 1) << ks[st:en].astype(np.int64)).astype(np.uint64)) % PERIOD
        qt = ((w >> np.uint64(f + L_lvl)).astype(np.int64) + off_qt) % n_bins
        sub = (w & np.uint64((1 << L_lvl) - 1)).astype(np.uint32)
        rf = ((w >> np.uint64(L_lvl)) & np.uint64((1 << f) - 1)).astype(np.uint32)
        cm = rf << np.uint32(n_c)
        for l in range(1, L_lvl + 1):
            dl = b_t[qt, l - 1]
            ul = (sub >> np.uint32(L_lvl - l)) & np.uint32(1)
            a_l = np.where(dl == -1, np.uint32(1), np.where(dl == 0, ul, np.uint32(0)))
            b_l = np.where(dl == +1, np.uint32(1), np.where(dl == 0, ul, np.uint32(0)))
            cm |= (a_l << np.uint32(2 * (l - 1))) | (b_l << np.uint32(2 * (l - 1) + 1))
        ctrl[st:en] = cm
    del Y_2x

    # Split R <= 31 bits into 3 LUTs (11 + 10 + 10)
    def eval_angs(angs: np.ndarray, collect: bool = False, thresh: float = 0.0):
        l0 = np.zeros(1 << 11, dtype=np.uint64)
        l1 = np.zeros(1 << 10, dtype=np.uint64)
        l2 = np.zeros(1 << 10, dtype=np.uint64)
        ap = [int(x) for x in angs.tolist()]
        for m11 in range(1 << 11):
            s0 = 0
            for b in range(11):
                if (m11 >> b) & 1:
                    s0 = (s0 + ap[b]) & MASK61
            l0[m11] = s0
        for m10 in range(1 << 10):
            s1 = s2 = 0
            for b in range(10):
                if (m10 >> b) & 1:
                    if 11 + b < R:
                        s1 = (s1 + ap[11 + b]) & MASK61
                    if 21 + b < R:
                        s2 = (s2 + ap[21 + b]) & MASK61
            l1[m10], l2[m10] = s1, s2
        min_m = 1 << 62
        nf = 0
        wx = 0
        wl = []
        for st in range(0, N_x, CHUNK):
            en = min(N_x, st + CHUNK)
            c = ctrl[st:en]
            ph = (l0[c & 2047] + l1[(c >> 11) & 1023] + l2[(c >> 21) & 1023]) & np.uint64(MASK61)
            diff = ((ph - target_y8[st:en]) & np.uint64(MASK61)).astype(np.int64)
            diff = np.where(diff >= (1 << 60), diff - MOD61, diff)
            sl = tol[st:en].astype(np.int64) - np.abs(diff)
            nf += int((sl < 0).sum())
            cm = int(sl.min())
            if cm < min_m:
                min_m = cm
                wx = st + int(np.argmin(sl)) + 1
            if collect:
                v = np.flatnonzero(sl < thresh)
                if len(v) > 0:
                    wl.append(st + (v[np.argpartition(sl[v], 60)[:60]] if len(v) > 60 else v))
        return int(min_m), nf, wx, (np.concatenate(wl) if wl else np.array([], dtype=np.int64))

    raw_min, _, _, bad0 = eval_angs(nom, True, 2.0e8)
    rng = np.random.default_rng(42)
    active = np.unique(np.concatenate([np.arange(0, 128, dtype=np.int64), bad0, rng.choice(N_x, 300, replace=False)]))
    cur = nom.copy()
    for _ in range(15):
        ca = ctrl[active]
        Ba = np.empty((len(active), R), dtype=np.float64)
        for b in range(R):
            Ba[:, b] = ((ca >> np.uint32(b)) & np.uint32(1)).astype(np.float64)
        ph_a = np.zeros(len(active), dtype=np.uint64)
        for b in range(R):
            ph_a = (ph_a + np.where((ca >> np.uint32(b)) & np.uint32(1), nom[b], np.uint64(0))) & np.uint64(MASK61)
        d0 = ((ph_a - target_y8[active]) & np.uint64(MASK61)).astype(np.int64)
        d0 = np.where(d0 >= (1 << 60), d0 - MOD61, d0).astype(np.float64)
        ta = tol[active].astype(np.float64)
        mc = len(active)
        c_obj = np.zeros(R + 1)
        c_obj[-1] = -1.0
        A_ub = np.empty((2 * mc, R + 1), dtype=np.float64)
        A_ub[:mc, :R] = Ba
        A_ub[:mc, R] = 1.0
        A_ub[mc:, :R] = -Ba
        A_ub[mc:, R] = 1.0
        res = linprog(c_obj, A_ub=A_ub, b_ub=np.concatenate([ta - d0, ta + d0]),
                      bounds=[(-1e13, 1e13)] * R + [(None, None)], method="highs")
        if not res.success:
            break
        cur = ((nom.astype(np.int64) + np.rint(res.x[:R]).astype(np.int64)) & MASK61).astype(np.uint64)
        _, _, _, nv = eval_angs(cur, True, float(res.x[-1]) - 10.0)
        if len(nv) == 0:
            break
        mg = np.unique(np.concatenate([active, nv]))
        if len(mg) == len(active):
            break
        active = mg
    lp_min, lp_nf, lp_wx, _ = eval_angs(cur, False)
    del ctrl
    return {
        "L_lvl": L_lvl, "R_paid": R, "raw_min": raw_min, "lp_min_margin": lp_min,
        "lp_fail": lp_nf, "lp_worst_x": lp_wx,
        "C_rot_tofeq": round(rot_cost_tofeq(R, lp_min, 1.0), 4) if lp_min > 0 else None,
    }


def solve_dyadic35(N_val: np.ndarray, d: np.ndarray, ks: np.ndarray, m: int, target: np.ndarray, tol: np.ndarray):
    Y_26 = nr_div_tapered(N_val, d, 25 - m, 26, f_frac=0)
    W35 = (((Y_26.astype(np.int64) + 1) >> 1) << ks.astype(np.int64)).astype(np.uint64) & np.uint64((1 << 35) - 1)
    del Y_26
    nom = np.array([np.uint64(1 << (64 - 35 + b)) for b in range(32)], dtype=np.uint64)
    W_top3 = ((W35 >> np.uint64(32)) & np.uint64(7)) << np.uint64(61)
    W_bot = (W35 & np.uint64((1 << 32) - 1))
    def ev(angs, collect=False, thresh=0.0):
        l0 = np.zeros(1 << 11, dtype=np.uint64); l1 = np.zeros(1 << 11, dtype=np.uint64); l2 = np.zeros(1 << 10, dtype=np.uint64)
        ap = [int(x) for x in angs.tolist()]
        for m11 in range(1 << 11):
            s0 = s1 = 0
            for b in range(11):
                if (m11 >> b) & 1: s0 = (s0 + ap[b]) & MASK64; s1 = (s1 + ap[11+b]) & MASK64
            l0[m11], l1[m11] = s0, s1
        for m10 in range(1 << 10):
            s2 = 0
            for b in range(10):
                if (m10 >> b) & 1: s2 = (s2 + ap[22+b]) & MASK64
            l2[m10] = s2
        min_m = 1 << 62; nf = 0; wx = 0; wl = []
        for st in range(0, len(W35), 524288):
            en = min(len(W35), st + 524288); wb = W_bot[st:en]
            ph = W_top3[st:en] + l0[wb & 2047] + l1[(wb >> 11) & 2047] + l2[(wb >> 22) & 1023]
            sl = tol[st:en].astype(np.int64) - np.abs((ph - target[st:en]).view(np.int64))
            nf += int((sl < 0).sum()); cm = int(sl.min())
            if cm < min_m: min_m = cm; wx = st + int(np.argmin(sl)) + 1
            if collect:
                v = np.flatnonzero(sl < thresh)
                if len(v) > 0: wl.append(st + (v[np.argpartition(sl[v], 60)[:60]] if len(v) > 60 else v))
        return int(min_m), nf, wx, (np.concatenate(wl) if wl else np.array([], dtype=np.int64))
    _, _, _, bad0 = ev(nom, True, 2.0e8)
    rng = np.random.default_rng(7)
    active = np.unique(np.concatenate([np.arange(0, 128, dtype=np.int64), bad0, rng.choice(len(W35), 300, replace=False)]))
    cur = nom.copy()
    for _ in range(15):
        wb_a = W_bot[active]
        Ba = np.empty((len(active), 32), dtype=np.float64)
        for b in range(32): Ba[:, b] = ((wb_a >> np.uint64(b)) & np.uint64(1)).astype(np.float64)
        e0 = ((W35[active] << np.uint64(29)) - target[active]).view(np.int64).astype(np.float64)
        ta = tol[active].astype(np.float64); mc = len(active)
        c_obj = np.zeros(33); c_obj[-1] = -1.0
        A_ub = np.empty((2*mc, 33), dtype=np.float64)
        A_ub[:mc,:32] = Ba; A_ub[:mc,32] = 1.0; A_ub[mc:,:32] = -Ba; A_ub[mc:,32] = 1.0
        res = linprog(c_obj, A_ub=A_ub, b_ub=np.concatenate([ta-e0, ta+e0]), bounds=[(-1e13,1e13)]*32+[(None,None)], method="highs")
        if not res.success: break
        cur = (nom.astype(np.int64) + np.rint(res.x[:32]).astype(np.int64)).astype(np.uint64)
        _, _, _, nv = ev(cur, True, float(res.x[-1]) - 10.0)
        if len(nv) == 0: break
        mg = np.unique(np.concatenate([active, nv]))
        if len(mg) == len(active): break
        active = mg
    lp_min, lp_nf, lp_wx, _ = ev(cur, False)
    del W35, W_top3, W_bot
    return {"L": 35, "n_rot": 32, "lp_min_margin": lp_min, "lp_fail": lp_nf, "lp_worst_x": lp_wx,
            "C_rot_tofeq": round(rot_cost_tofeq(32, lp_min, 1.0), 4) if lp_min > 0 else None}


def main():
    t0 = time.time()
    d_ref = np.load(REF_CACHE)
    target = d_ref["target"]
    target_y8 = target & np.uint64(MASK61)
    tol = d_ref["tol"]
    xs = np.arange(1, MAX_X + 1, dtype=np.int32)
    ks = ((21 - np.floor(np.log2(xs.astype(np.float64))).astype(np.int32)) // 2).astype(np.int32)
    ns = (xs << (2 * ks)).astype(np.int32)
    del xs
    r_n = np.floor(np.sqrt(ns.astype(np.float64))).astype(np.int32)
    r_n = np.where((r_n + 1) * (r_n + 1) <= ns, r_n + 1, np.where(r_n * r_n > ns, r_n - 1, r_n)).astype(np.int32)

    print("=== EXPERIMENT 17: ZERO-COLLISION (cut=5) + PASCAL L2_R31 / L3_R30 & m=4 s_seg=8 CERTIFICATION ===", flush=True)
    out = []
    for m, f1, f2, r1, r2, s_seg, du_b, do_dy35 in [
        (6, 5, 2, 19, 19, 5, 5, False),
        (5, 5, 2, 20, 20, 6, 5, False),
        (4, 5, 2, 21, 21, 8, 7, True),
    ]:
        q = r_n >> (10 - m)
        d = (2 * q + 1).astype(np.int32)
        a = (d << (9 - m)).astype(np.int32)
        delta = (ns - a * a).astype(np.int32)
        D1 = nr_div_tapered(-delta, d, 19 - 2 * m, r1, f1)
        P = nr_div_tapered(D1, d, r1 - m - 3, r2, f2)
        del D1, delta, a, q
        ho = compute_zero_coll_ho(P, m, s_seg=s_seg, du_bits=du_b)
        N_val = ((1 << 27) + 2 * P + ho["C_full"]).astype(np.int32)
        ho.pop("C_full")
        del P

        rec = {"m": m, "s_seg": s_seg, "du_bits": du_b, "HO": ho}
        print(f"  [m={m} cut=5 s_seg={s_seg} du={du_b}] HO:{ho['n_pairs']}p coll={ho['n_collisions']} err={ho['ho_err_range']}", flush=True)
        if do_dy35:
            dy = solve_dyadic35(N_val, d, ks, m, target, tol)
            rec["Dyadic_L35"] = dy
            print(f"    -> Dyadic_L35(32r): {'PASS!!!' if dy['lp_fail']==0 else 'FAIL'} LP={dy['lp_min_margin']:+12,d} C_rot={dy['C_rot_tofeq']}", flush=True)
        for L_lvl, R in [(2, 31), (3, 30)]:
            res = verify_pascal_lp(N_val, d, ks, m, L_lvl, R, target_y8, tol)
            rec[f"L{L_lvl}_R{R}"] = res
            print(f"    -> Pascal L{L_lvl}_R{R}: {'PASS!!!' if res['lp_fail']==0 else 'FAIL'} LP={res['lp_min_margin']:+12,d} (x={res['lp_worst_x']}) C_rot={res['C_rot_tofeq']}", flush=True)
        del N_val, d
        out.append(rec)

    with open(OUT_JSON, "w") as fp:
        json.dump({"results": out, "elapsed_sec": time.time() - t0}, fp, indent=2)
    print(f"\nSaved {OUT_JSON} in {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()
