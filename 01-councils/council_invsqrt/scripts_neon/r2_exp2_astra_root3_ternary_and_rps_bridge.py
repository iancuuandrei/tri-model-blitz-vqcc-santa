"""
Round 2 Experiment 2 (Neon Chair):
BRIDGE 2 — 3-WAY FUSION OF ASTRA's sqrt(a^2 + 3*Delta) + NEON's BASE-3 TERNARY PASCAL + FABLE's RPS-1/RPS-2!
Also extends Astra's sqrt(a^2 + 3*Delta) to m = 5 and m = 4 to test HO collapse vs Root3/Tripler scaling!
All checks run over ALL 3,133,452 legal inputs in exact uint64 arithmetic (< 130 MB RAM).
"""

import json
import math
import time
import numpy as np
from scipy.optimize import linprog

REF_CACHE = r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_xhigh_paradigm_sub50k\ref_exact.npz"
OUT_JSON = r"D:\tri-model-blitz\00-alphaevolve-arena\council_invsqrt\scripts_neon\r2_exp2_results.json"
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


def sg(x: np.ndarray, w: int) -> np.ndarray:
    return ((x + (1 << (w - 1))) & ((1 << w) - 1)) - (1 << (w - 1))


def astra_cr_div2_chunked(ns: np.ndarray, r_n: np.ndarray, m: int, F: int, f: int, e: int,
                          f2: int, r2: int, cut: int, mode: int, bias: int, L_N: int = 25,
                          drop_d2: int = 0, rps_mod: int = 1, tilt_shift: int = 0):
    """
    Exact chunked reproduction of Astra's root3.py (sqrt(a^2 + 3*Delta) -> DIV2 -> parity-encoded cubic HO),
    extended to arbitrary m in {4, 5, 6, 7} and optional RPS-1/RPS-2 (drop_d2, rps_mod, tilt_shift)!
    Returns N_hi (= 3*2^L_N + U), d, and exact HO/collision stats.
    """
    N_x = len(ns)
    h = 9 - m
    d_out = np.empty(N_x, dtype=np.int32)
    P_out = np.empty(N_x, dtype=np.int32)
    l_cr = h + e + F
    b0 = 22 - m + f + e + 1
    sh_d2 = L_N - 1 - F - h - drop_d2
    t_d2 = h + e + F - m - 2
    wrap_cr = wrap_d2 = 0
    z_min, z_max = 10**15, -10**15

    CHUNK = 262144
    for st in range(0, N_x, CHUNK):
        en = min(N_x, st + CHUNK)
        nc = ns[st:en].astype(np.int64)
        q = (r_n[st:en] >> (10 - m)).astype(np.int64)
        dc = 2 * q + 1
        ac = dc << h
        delta = nc - ac * ac
        # Optional tiny tilt (1 - 2^-tilt_shift) on delta for 0-collision RPS-2 with 1 dropped DIV2 row!
        if tilt_shift > 0:
            delta_use = ((delta << tilt_shift) - delta) >> tilt_shift
        else:
            delta_use = delta
        # Astra CR on sqrt(a^2 + 3*delta):
        rem = 3 * (delta_use << f)
        ctr = ac << F
        z = np.zeros(en - st, dtype=np.int64)
        for i in range(l_cr):
            j = l_cr - i - 1
            neg = (rem < 0).astype(np.int64)
            s = 1 - 2 * neg
            v = 2 * ctr + (s << j)
            t = 2 * F - f - j
            if t <= 0:
                u = v << (-t)
            else:
                rr = (v >> (t - 1)) & 1
                u = (v >> t) + rr
            ctr += s << j
            z = 2 * z + (1 - neg)
            rem -= s * u
            wrap_cr += int(np.sum(sg(rem, b0 - i - 1) != rem))
            rem = sg(rem, b0 - i - 1)
        z = 2 * z + (rem >= 0) - (1 << l_cr)
        z_min = min(z_min, int(z.min()))
        z_max = max(z_max, int(z.max()))

        # Astra DIV2:
        r = ((~z) << f2) + (1 << (f2 - 1))
        u_div = np.minimum(r // (2 * dc), (1 << (t_d2 + f2)) - 1)
        r -= (2 * u_div + 1) * dc
        y = 2 * u_div + (r >= 0)
        s1 = None
        for j in range(1, sh_d2 - f2 + 1):
            s = (r < 0).astype(np.int64)
            if j == 1:
                s1 = s
            aa = (dc >> (j - 1)) & 1
            bb = (dc >> max(0, j - 2)) & 1
            v_c = s if j == 1 else (1 - s if j == 2 else np.where(s == s1, aa, bb))
            r -= (1 - 2 * s) * ((dc >> j) + v_c)
            wrap_d2 += int(np.sum(sg(r, m + 3 - j) != r))
            r = sg(r, m + 3 - j)
            y = 2 * y + (r >= 0)
        d_out[st:en] = dc.astype(np.int32)
        P_out[st:en] = y.astype(np.int32)

    # Exact cubic HO on unique P (checking 0 collisions & table address count!):
    uP, inv_idx = np.unique(P_out, return_inverse=True)
    uP64 = uP.astype(np.int64)
    step_mult = 2 << drop_d2
    tilt_inv = (float(1 << tilt_shift) / float((1 << tilt_shift) - 1)) if tilt_shift > 0 else 1.0
    if cut > 0 and rps_mod == 1:
        p0 = ((uP64 >> cut) << cut) + (1 << (cut - 1))
        n_addr = int(len(np.unique(uP64 >> cut)))
    else:
        p0 = uP64
        n_addr = int(len(np.unique(uP64 >> max(1, cut - drop_d2))))
        if cut > drop_d2:
            c_eff = cut - drop_d2
            p0 = ((uP64 >> c_eff) << c_eff) + (1 << (c_eff - 1))
    u = -(p0.astype(np.float64) * (1 << drop_d2) * tilt_inv) / float(1 << (L_N - 1))
    # Exact ideal U = 3*2^L_N * ((1 + (2u+u^2)/3)^(-1/2) - 1):
    V_exact = 3.0 * (1 << L_N) * ((1.0 + (2.0 * u + u * u) / 3.0) ** (-0.5) - 1.0)
    V_corr = V_exact - step_mult * p0.astype(np.float64) + float(bias)
    if rps_mod == 1 and mode == 3:
        e0 = (uP64 >> cut) & 1
        C_u = 2 * np.rint((V_corr - e0) * 0.5).astype(np.int64) + e0
    else:
        C_u = (np.rint(V_corr / float(rps_mod)).astype(np.int64)) * rps_mod
    U_u = step_mult * uP64 + C_u
    n_coll = int(len(uP64) - len(np.unique(U_u)))
    # Check exact total U error vs ideal U on exact P (not midpoint p0!):
    u_true = -(uP64.astype(np.float64) * (1 << drop_d2) * tilt_inv) / float(1 << (L_N - 1))
    U_ideal = np.rint(3.0 * (1 << L_N) * ((1.0 + (2.0 * u_true + u_true * u_true) / 3.0) ** (-0.5) - 1.0)).astype(np.int64)
    u_err = U_u - U_ideal
    N_hi = ((3 << L_N) + U_u[inv_idx]).astype(np.int32)
    del P_out
    return N_hi, d_out, {
        "wrap_cr": wrap_cr, "wrap_d2": wrap_d2, "z_range": [z_min, z_max],
        "p_range": [int(uP64.min()), int(uP64.max())],
        "C_range": [int(C_u.min()), int(C_u.max())],
        "n_addr": n_addr, "n_collisions": n_coll,
        "U_err_range": [int(u_err.min()), int(u_err.max())],
    }


def astra_main_chunked(N_in: np.ndarray, d_arr: np.ndarray, m: int, sh3: int, f3: int = 1):
    N_x = len(N_in)
    y_out = np.empty(N_x, dtype=np.int32)
    t_main = 25 - sh3
    CHUNK = 262144
    for st in range(0, N_x, CHUNK):
        en = min(N_x, st + CHUNK)
        dc = d_arr[st:en].astype(np.int64)
        r = N_in[st:en].astype(np.int64) << f3
        u_div = np.minimum(r // (2 * dc), (1 << (t_main + f3)) - 1)
        r -= (2 * u_div + 1) * dc
        y = 2 * u_div + (r >= 0)
        for j in range(1, sh3 - f3 + 1):
            s = (r < 0).astype(np.int64)
            aa = (dc >> (j - 1)) & 1
            v_c = s if j == 1 else (1 - s if j == 2 else aa)  # r3 = 4 (Astra's exact MAIN rule!)
            r -= (1 - 2 * s) * ((dc >> j) + v_c)
            r = sg(r, m + 3 - j)
            y = 2 * y + (r >= 0)
        y_out[st:en] = y.astype(np.int32)
    return y_out


def solve_lp_pascal_general(W_raw: np.ndarray, L_lvl: int, R: int, target_y8: np.ndarray, tol: np.ndarray):
    """
    Exact all-3.13M HiGHS LP for Neon's Base-3 Ternary Pascal Tower (L_lvl=1,2,3; R=30,31,32)
    applied to W_raw in [0, 3^L * 2^(f + L) * 8) where 1 turn of y_8 == 3^L * 2^(f + L)!
    Supports R up to 32 (splits into 11 + 11 + 10 LUTs).
    """
    N_x = len(W_raw)
    n_c = 2 * L_lvl
    f = R - n_c
    n_bins = 3 ** L_lvl
    PERIOD = np.uint64(n_bins) << np.uint64(f + L_lvl)
    CHUNK = 524288

    W_L_f = float(MOD61) / float(n_bins)
    step_f = W_L_f / float(1 << f)
    nom = np.zeros(R, dtype=np.uint64)
    if L_lvl == 1:
        # Exact 1.0-T zero-shift encoder: q=0 -> (u1, u1), q=1 -> (1, 0), q=2 -> (0, 1)
        W1 = int(round(float(MOD61) / 3.0))
        d1 = int(round(step_f * 0.5))
        nom[0] = W1 & MASK61
        nom[1] = ((-W1) + d1) & MASK61
        for j in range(f):
            nom[2 + j] = int(round((1 << j) * step_f)) & MASK61
        ctrl = np.empty(N_x, dtype=np.uint32)
        for st in range(0, N_x, CHUNK):
            en = min(N_x, st + CHUNK)
            w = W_raw[st:en] % PERIOD
            qt = (w >> np.uint64(f + 1)).astype(np.uint32)
            q0, q1 = qt & np.uint32(1), (qt >> np.uint32(1)) & np.uint32(1)
            u1 = (w & np.uint64(1)).astype(np.uint32)
            t = (np.uint32(1) ^ q1 ^ q0) & u1
            a1, b1 = q0 ^ t, q1 ^ t
            rf = ((w >> np.uint64(1)) & np.uint64((1 << f) - 1)).astype(np.uint32)
            ctrl[st:en] = a1 | (b1 << np.uint32(1)) | (rf << np.uint32(2))
    else:
        for l in range(1, L_lvl + 1):
            W_l = int(round(float(MOD61) / (3.0 ** l)))
            d_l = int(round(step_f / (2.0 ** l)))
            nom[2 * (l - 1)] = (-W_l) & MASK61
            nom[2 * (l - 1) + 1] = (W_l + d_l) & MASK61
        for j in range(f):
            nom[n_c + j] = int(round((1 << j) * step_f)) & MASK61
        min_sum = sum((-1) * (3 ** (L_lvl - l)) for l in range(1, L_lvl + 1))
        b_t = np.zeros((n_bins, L_lvl), dtype=np.int8)
        for qt in range(n_bins):
            rem = qt + min_sum
            for l in range(1, L_lvl + 1):
                p = 3 ** (L_lvl - l)
                dl = max(-1, min(1, int(round(rem / float(p)))))
                b_t[qt, l - 1] = dl
                rem -= dl * p
        ctrl = np.empty(N_x, dtype=np.uint32)
        off_qt = -min_sum
        for st in range(0, N_x, CHUNK):
            en = min(N_x, st + CHUNK)
            w = W_raw[st:en] % PERIOD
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

    def ev(angs, collect=False, thresh=0.0):
        l0 = np.zeros(1 << 11, dtype=np.uint64)
        l1 = np.zeros(1 << 11, dtype=np.uint64)
        l2 = np.zeros(1 << 10, dtype=np.uint64)
        ap = [int(x) for x in angs.tolist()]
        for m11 in range(1 << 11):
            s0 = s1 = 0
            for b in range(11):
                if (m11 >> b) & 1:
                    if b < R: s0 = (s0 + ap[b]) & MASK61
                    if 11 + b < R: s1 = (s1 + ap[11 + b]) & MASK61
            l0[m11], l1[m11] = s0, s1
        for m10 in range(1 << 10):
            s2 = 0
            for b in range(10):
                if (m10 >> b) & 1 and 22 + b < R:
                    s2 = (s2 + ap[22 + b]) & MASK61
            l2[m10] = s2
        min_m = 1 << 62; nf = 0; wx = 0; wl = []
        for st in range(0, N_x, CHUNK):
            en = min(N_x, st + CHUNK); c = ctrl[st:en]
            ph = (l0[c & 2047] + l1[(c >> 11) & 2047] + l2[(c >> 22) & 1023]) & np.uint64(MASK61)
            diff = ((ph - target_y8[st:en]) & np.uint64(MASK61)).astype(np.int64)
            diff = np.where(diff >= (1 << 60), diff - MOD61, diff)
            sl = tol[st:en].astype(np.int64) - np.abs(diff)
            nf += int((sl < 0).sum()); cm = int(sl.min())
            if cm < min_m: min_m = cm; wx = st + int(np.argmin(sl)) + 1
            if collect:
                v = np.flatnonzero(sl < thresh)
                if len(v) > 0: wl.append(st + (v[np.argpartition(sl[v], 60)[:60]] if len(v) > 60 else v))
        return int(min_m), nf, wx, (np.concatenate(wl) if wl else np.array([], dtype=np.int64))

    raw_min, _, _, bad0 = ev(nom, True, 2.0e8)
    rng = np.random.default_rng(31)
    active = np.unique(np.concatenate([np.arange(0, 128, dtype=np.int64), bad0, rng.choice(N_x, 300, replace=False)]))
    cur = nom.copy()
    for _ in range(15):
        ca = ctrl[active]
        Ba = np.empty((len(active), R), dtype=np.float64)
        for b in range(R): Ba[:, b] = ((ca >> np.uint32(b)) & np.uint32(1)).astype(np.float64)
        ph_a = np.zeros(len(active), dtype=np.uint64)
        for b in range(R): ph_a = (ph_a + np.where((ca >> np.uint32(b)) & np.uint32(1), nom[b], np.uint64(0))) & np.uint64(MASK61)
        d0 = ((ph_a - target_y8[active]) & np.uint64(MASK61)).astype(np.int64)
        d0 = np.where(d0 >= (1 << 60), d0 - MOD61, d0).astype(np.float64)
        ta = tol[active].astype(np.float64); mc = len(active)
        c_obj = np.zeros(R + 1); c_obj[-1] = -1.0
        A_ub = np.empty((2 * mc, R + 1), dtype=np.float64)
        A_ub[:mc, :R] = Ba; A_ub[:mc, R] = 1.0; A_ub[mc:, :R] = -Ba; A_ub[mc:, R] = 1.0
        res = linprog(c_obj, A_ub=A_ub, b_ub=np.concatenate([ta - d0, ta + d0]),
                      bounds=[(-1e13, 1e13)] * R + [(None, None)], method="highs")
        if not res.success: break
        cur = ((nom.astype(np.int64) + np.rint(res.x[:R]).astype(np.int64)) & MASK61).astype(np.uint64)
        _, _, _, nv = ev(cur, True, float(res.x[-1]) - 10.0)
        if len(nv) == 0: break
        mg = np.unique(np.concatenate([active, nv]))
        if len(mg) == len(active): break
        active = mg
    lp_min, lp_nf, lp_wx, _ = ev(cur, False)
    del ctrl
    return {"L_lvl": L_lvl, "R_paid": R, "raw_min": raw_min, "lp_min_margin": lp_min,
            "lp_fail": lp_nf, "lp_worst_x": lp_wx,
            "C_rot_tofeq": round(rot_cost_tofeq(R, lp_min, 1.0), 4) if lp_min > 0 else None}


def main():
    t0 = time.time()
    d_ref = np.load(REF_CACHE)
    target_y8 = d_ref["target"] & np.uint64(MASK61)
    tol = d_ref["tol"]
    xs = np.arange(1, MAX_X + 1, dtype=np.int32)
    ks = ((21 - np.floor(np.log2(xs.astype(np.float64))).astype(np.int32)) // 2).astype(np.int32)
    ns = (xs << (2 * ks)).astype(np.int32)
    del xs
    r_n = np.floor(np.sqrt(ns.astype(np.float64))).astype(np.int32)
    r_n = np.where((r_n + 1) * (r_n + 1) <= ns, r_n + 1, np.where(r_n * r_n > ns, r_n - 1, r_n)).astype(np.int32)
    pass1 = (ks >= 4).astype(np.int32)
    pass2 = (((ks >= 4).astype(np.int32) << 1) | ((ks >> 1) & 1).astype(np.int32)).astype(np.int32)

    out = {"part1_astra_plus_ternary": [], "part2_astra_m5_m4": [], "part3_astra_rps_3way": []}

    print("=== PART 1: BRIDGE 2a — ASTRA EXACT A (m=6) & C (m=7) + NEON 1.0-T L1_R32 / L1_R31 / L2_R31 ===", flush=True)
    for lbl, m, f2, cut, sh3 in [
        ("Astra_A_m6_exact", 6, 3, 11, 6),
        ("Astra_C_m7_exact", 7, 2, 12, 7),
    ]:
        N_hi, d, stats = astra_cr_div2_chunked(ns, r_n, m, F=13, f=5, e=2, f2=f2, r2=1, cut=cut, mode=3, bias=2)
        y = astra_main_chunked(N_hi, d, m, sh3=sh3, f3=1)
        W32 = (y.astype(np.int64) << ks.astype(np.int64)).astype(np.uint64)
        W31 = (((y.astype(np.int64) + 1) >> 1) << ks.astype(np.int64)).astype(np.uint64)
        del y
        lp_l1_32 = solve_lp_pascal_general(W32, 1, 32, target_y8, tol)
        lp_l1_31 = solve_lp_pascal_general(W31, 1, 31, target_y8, tol)
        del W32, W31
        # Also test L2_R31 (scale Astra's 3*2^25 by 3/2 -> 9*2^24, giving G_0 = 9*2^29!)
        N_l2 = np.rint(N_hi.astype(np.float64) * 0.75).astype(np.int32)  # 3*2^25 * 3/4 = 9*2^23 -> shift sh3+1 -> 9*2^29!
        y_l2 = astra_main_chunked(N_l2, d, m, sh3=sh3 + 1, f3=1)
        W_l2 = (((y_l2.astype(np.int64) + 1) >> 1) << ks.astype(np.int64)).astype(np.uint64)
        del N_l2, y_l2
        lp_l2_31 = solve_lp_pascal_general(W_l2, 2, 31, target_y8, tol)
        del W_l2, N_hi, d

        rec = {"label": lbl, "m": m, "stats": stats, "L1_R32_1T": lp_l1_32, "L1_R31_1T": lp_l1_31, "L2_R31_7T": lp_l2_31}
        out["part1_astra_plus_ternary"].append(rec)
        print(f"  [{lbl}] C={stats['C_range']} addr={stats['n_addr']} coll={stats['n_collisions']} U_err={stats['U_err_range']}", flush=True)
        print(f"    -> L1_R32 (1-T!): {'PASS!!!' if lp_l1_32['lp_fail']==0 else 'FAIL'} LP={lp_l1_32['lp_min_margin']:+12,d} C_rot={lp_l1_32['C_rot_tofeq']} (vs Astra 255.3/261.4!)", flush=True)
        print(f"    -> L1_R31 (1-T!): {'PASS!!!' if lp_l1_31['lp_fail']==0 else 'FAIL'} LP={lp_l1_31['lp_min_margin']:+12,d} C_rot={lp_l1_31['C_rot_tofeq']}", flush=True)
        print(f"    -> L2_R31 (7-T!): {'PASS!!!' if lp_l2_31['lp_fail']==0 else 'FAIL'} LP={lp_l2_31['lp_min_margin']:+12,d} C_rot={lp_l2_31['C_rot_tofeq']}", flush=True)

    print("\n=== PART 2: EXTENDING ASTRA's sqrt(a^2 + 3*Delta) TO m = 5 & m = 4 ===", flush=True)
    for lbl, m, f2, cut, sh3 in [
        ("Astra_m5", 5, 3, 10, 5),
        ("Astra_m4", 4, 3, 9, 4),
    ]:
        N_hi, d, stats = astra_cr_div2_chunked(ns, r_n, m, F=13, f=5, e=2, f2=f2, r2=1, cut=cut, mode=3, bias=2)
        y = astra_main_chunked(N_hi, d, m, sh3=sh3, f3=1)
        W32 = (y.astype(np.int64) << ks.astype(np.int64)).astype(np.uint64)
        del y, N_hi, d
        lp_l1_32 = solve_lp_pascal_general(W32, 1, 32, target_y8, tol)
        del W32
        rec = {"label": lbl, "m": m, "stats": stats, "L1_R32_1T": lp_l1_32}
        out["part2_astra_m5_m4"].append(rec)
        print(f"  [{lbl}] C={stats['C_range']} addr={stats['n_addr']} coll={stats['n_collisions']} wrap={stats['wrap_cr']}/{stats['wrap_d2']} U_err={stats['U_err_range']}", flush=True)
        print(f"    -> L1_R32 (1-T!): {'PASS!!!' if lp_l1_32['lp_fail']==0 else 'FAIL'} LP={lp_l1_32['lp_min_margin']:+12,d} C_rot={lp_l1_32['C_rot_tofeq']}", flush=True)

    print("\n=== PART 3: 3-WAY FUSION (ASTRA sqrt(a^2+3*Delta) + FABLE RPS-1/RPS-2 + NEON L1_R32!) ===", flush=True)
    for lbl, m, f2, cut, sh3, drop_d2, rps_mod, tilt_sh, p_arr in [
        ("3Way_AstraA_m6_RPS1_1drop",        6, 3, 11, 6, 1, 2,  0, pass1),
        ("3Way_AstraA_m6_RPS2_1drop_tilt11", 6, 3, 11, 6, 1, 4, 11, pass2),
        ("3Way_AstraC_m7_RPS1_1drop",        7, 2, 12, 7, 1, 2,  0, pass1),
        ("3Way_AstraC_m7_RPS2_1drop_tilt13", 7, 2, 12, 7, 1, 4, 13, pass2),
    ]:
        N_hi, d, stats = astra_cr_div2_chunked(ns, r_n, m, F=13, f=5, e=2, f2=f2, r2=1, cut=cut, mode=0, bias=2,
                                               drop_d2=drop_d2, rps_mod=rps_mod, tilt_shift=tilt_sh)
        N_parked = (N_hi + p_arr).astype(np.int32)
        y = astra_main_chunked(N_parked, d, m, sh3=sh3, f3=1)
        W32 = (y.astype(np.int64) << ks.astype(np.int64)).astype(np.uint64)
        del y, N_hi, N_parked, d
        lp_l1_32 = solve_lp_pascal_general(W32, 1, 32, target_y8, tol)
        del W32
        rec = {"label": lbl, "m": m, "rps_mod": rps_mod, "tilt_shift": tilt_sh, "stats": stats, "L1_R32_1T": lp_l1_32}
        out["part3_astra_rps_3way"].append(rec)
        print(f"  [{lbl}] coll={stats['n_collisions']} C={stats['C_range']} U_err={stats['U_err_range']} "
              f"| L1_R32: {'PASS!!!' if lp_l1_32['lp_fail']==0 else 'FAIL'} LP={lp_l1_32['lp_min_margin']:+12,d} C_rot={lp_l1_32['C_rot_tofeq']}", flush=True)

    with open(OUT_JSON, "w") as fp:
        json.dump(out, fp, indent=2)
    print(f"\nSaved {OUT_JSON} in {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()
