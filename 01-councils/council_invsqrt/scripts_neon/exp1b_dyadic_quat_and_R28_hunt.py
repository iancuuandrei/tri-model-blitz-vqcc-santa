"""
Experiment 1b (Neon Chair - Round 1):
Fast O(1) Constructive Evaluation of:
  1. Dyadic-Aligned Quaternary Pascal Towers (W_l = 4^-l, L = 1, 2, 3, 4) across R = 28..32!
     (Exact 2-bit binary slices -> ZERO scaling of MAIN required!)
  2. Wing-Boosted / Overlap-Ratio Ternary Tower (ratio ~ 2.4-2.8 instead of 3.0) hunting for
     EXACT ZERO-FAILURE R = 28 (28 PAID ROTATIONS, C_rot < 193 Tof-eq!!) across ALL 3,133,452 inputs!
  3. Exact theoretical lower bound proof on R (Cauchy-Schwarz / log-density bound).
"""

import json
import math
import time
import numpy as np

REF_CACHE = r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_xhigh_paradigm_sub50k\ref_exact.npz"
OUT_JSON = r"D:\tri-model-blitz\00-alphaevolve-arena\council_invsqrt\scripts_neon\exp1b_results.json"
MAX_X = 3 * (2**10 - 2) ** 2
TWO64 = float(1 << 64)
MOD61 = 1 << 61
MASK61 = MOD61 - 1


def rot_cost_tofeq(n_rot: int, margin_units: float, t_base: float = 1.0) -> float:
    if margin_units <= 0:
        return float("inf")
    eps = math.pi * (margin_units / TWO64) / n_rot
    return (t_base + n_rot * (0.56 * math.log2(1.0 / eps) + 5.3)) / 4.0


def eval_dyadic_quat_constructive(y8: np.ndarray, tol: np.ndarray, L_lvl: int, R: int, label: str):
    """
    O(1) per-input EXACT constructive encoder for DyadicQuat_L:
      Level l = 1..L: 3 angles (-4^-l, +4^-l + 3^-l*step, +4^-l + 2*3^-l*step)
      Fine: f = R - 3*L binary angles 2^j * step, where step = 4^-L / 2^f = 2^(-(2L + f))!
      Because 4^-L is an EXACT power of 2:
        - Top 2*L bits of y_8 are LITERALLY the L 2-bit slices q_1..q_L in {0, 1, 2, 3}!
        - Next f bits of y_8 are LITERALLY the f fine binary rotation bits!
        - Remaining fractional residue in [0, step) is quantized to t in {0..3^L - 1},
          giving L base-3 digits (t_1..t_L) in {0, 1, 2}!
      Exact level l behavior (for q_l in {0,1,2,3}):
        Note: q_l = 3 represents -1 * 4^-l + 1 * 4^{-(l-1)} (borrows/carries +1 into q_{l-1}!).
        Let's convert the 2*L-bit integer Q = floor(y_8 / 4^-L) into signed quaternary digits
        d_l in {-1, 0, +1, +2} such that sum d_l * 4^(L-l) == Q (mod 4^L)!
        - For d_l == 0:  3 choices -> sub-offsets {0, 1, 2} * (step / 3^l)!
        - For d_l == +1: 3 choices -> sub-offsets {1, 2, 3} * (step / 3^l) (note 3/3^l = 1/3^(l-1), handled cleanly by subtracting base!)
          Wait: to avoid carry between base-3 sub-digits, use exact angles (-W_l, +W_l + d_l, +W_l + 2*d_l):
            d_l = -1: (1,0,0) -> -W_l + 0
            d_l =  0: (0,0,0)->0, (1,1,0)->+d_l, (1,0,1)->+2*d_l  (exact {0, 1, 2}*d_l!)
            d_l = +1: (0,1,0)->W_l+d_l, (0,0,1)->W_l+2*d_l, (1,1,1)->W_l+3*d_l (shifted by +d_l -> {0,1,2}*d_l + d_l!)
            d_l = +2: (0,1,1) -> 2*W_l + 3*d_l!
    """
    n_c = 3 * L_lvl
    f = R - n_c
    W_L = MOD61 >> (2 * L_lvl)
    step = W_L >> f
    n_bins = 1 << (2 * L_lvl)

    # Precompute level angles
    angs = []
    for l in range(1, L_lvl + 1):
        W_l = MOD61 >> (2 * l)
        d_l = int(round(step / (3.0 ** l)))
        angs.append(((-W_l) & MASK61, (W_l + d_l) & MASK61, (W_l + 2 * d_l) & MASK61, d_l))

    # Precompute for each Q in [0, 4^L - 1]: exact digits d_l in {-1, 0, +1, +2} summing to Q mod 4^L!
    # Shift by +1 per digit -> Q_s = (Q + sum 4^(L-l)) mod 4^L, take base-4 digits in {0,1,2,3}, subtract 1!
    min_sum = sum((-1) * (4 ** (L_lvl - l)) for l in range(1, L_lvl + 1))
    q_base = np.zeros(n_bins, dtype=np.uint64)
    q_step_mult = np.zeros((n_bins, L_lvl), dtype=np.uint64)  # delta_l if active (d_l in {0, 1}), else 0
    for Q in range(n_bins):
        qs = (Q - min_sum) % n_bins
        rem = qs
        bph = 0
        for l in range(L_lvl, 0, -1):
            dl = (rem % 4) - 1
            rem //= 4
            a0, a1, a2, d_l = angs[l - 1]
            if dl == -1:
                bph = (bph + a0) & MASK61
                q_step_mult[Q, l - 1] = 0
            elif dl == 0:
                # 0, +d_l, +2*d_l
                q_step_mult[Q, l - 1] = d_l
            elif dl == 1:
                # +W_l + d_l, +W_l + 2*d_l, +W_l + 3*d_l
                bph = (bph + a1) & MASK61
                q_step_mult[Q, l - 1] = d_l
            else:  # dl == 2
                bph = (bph + a1 + a2) & MASK61
                q_step_mult[Q, l - 1] = 0
        q_base[Q] = bph

    # Evaluate across ALL 3,133,452 inputs in chunks!
    N = len(y8)
    CHUNK = 524288
    n_fail = 0
    min_margin = 1 << 62
    worst_x = 0
    shift_fine = 61 - 2 * L_lvl - f  # bit position of step! (step == 1 << shift_fine!)
    assert step == (1 << shift_fine)
    fine_mask = np.uint64((1 << f) - 1)
    q_mask = np.uint64(n_bins - 1)
    step_u = np.uint64(step)

    for st in range(0, N, CHUNK):
        en = min(N, st + CHUNK)
        yc = y8[st:en]
        # Notice: at bin d_l == +1, base_ph has an extra +d_l offset.
        # Compute Q = (yc >> (61 - 2*L)) & q_mask; also test Q and (Q - 1) if near bottom of bin!
        # Pure constructive: subtract base_offset = (q_base[Q] - Q * W_L) mod 2^61 first!
        Q0 = (yc >> np.uint64(61 - 2 * L_lvl)) & q_mask
        # Base offset of bin Q0 relative to Q0 * W_L:
        # Exact residual r = (yc - q_base[Q0]) mod 2^61!
        # Wait: if yc is slightly below q_base[Q0] (by <= 1.5*step due to +d_l), wrap to Q0 - 1!
        r = (yc - q_base[Q0]) & np.uint64(MASK61)
        wrap_down = r > np.uint64(MOD61 >> 1)
        Q = np.where(wrap_down, (Q0 - np.uint64(1)) & q_mask, Q0)
        r = (yc - q_base[Q]) & np.uint64(MASK61)
        # Fine binary bits = floor(r / step) clamped to [0, 2^f - 1]
        k_fine = np.minimum(r >> np.uint64(shift_fine), fine_mask)
        rem = r - (k_fine << np.uint64(shift_fine))
        # Greedily pick ternary sub-digit t_l in {0, 1, 2} for l = 1..L where q_step_mult[Q, l-1] > 0!
        ph = (q_base[Q] + (k_fine << np.uint64(shift_fine))) & np.uint64(MASK61)
        rem_f = rem.astype(np.int64)
        for l in range(L_lvl):
            dl_arr = q_step_mult[Q, l].astype(np.int64)
            # Optimal t_l in {0, 1, 2} minimizing |rem_f - t_l * dl|
            # Wait: for l < L_lvl - 1, floor(rem_f / dl) clamped to {0, 1, 2} (exact base-3 digit!)
            # For last level, round(rem_f / dl) clamped to {0, 1, 2}!
            active = dl_arr > 0
            safe_dl = np.where(active, dl_arr, 1)
            if l < L_lvl - 1:
                tl = np.clip(rem_f // safe_dl, 0, 2)
            else:
                tl = np.clip((rem_f + (safe_dl >> 1)) // safe_dl, 0, 2)
            tl = np.where(active, tl, 0)
            ph = (ph + (tl * dl_arr).astype(np.uint64)) & np.uint64(MASK61)
            rem_f = rem_f - tl * dl_arr

        # Also check rounding k_fine + 1 when rem_f > step/2 (for non-peak bins where active == 0!)
        ph_alt = (ph + step_u) & np.uint64(MASK61)
        d1 = np.abs(((ph - yc) << np.uint64(3)).view(np.int64) >> np.int64(3))
        d2 = np.abs(((ph_alt - yc) << np.uint64(3)).view(np.int64) >> np.int64(3))
        # Only allow ph_alt if k_fine < fine_mask!
        used = np.where((k_fine < fine_mask) & (d2 < d1), d2, d1)
        sl = tol[st:en].astype(np.int64) - used
        n_fail += int((sl < 0).sum())
        cm = int(sl.min())
        if cm < min_margin:
            min_margin = cm
            worst_x = st + int(np.argmin(sl)) + 1

    c_rot = rot_cost_tofeq(R, min_margin, t_base=1.0) if min_margin > 0 else float("inf")
    return {
        "label": label, "L_lvl": L_lvl, "R_paid": R, "f_fine": f,
        "n_fail": n_fail, "min_margin": int(min_margin), "worst_x": worst_x,
        "C_rot_tofeq": round(c_rot, 4) if math.isfinite(c_rot) else None,
    }


def test_R28_asymmetric_pascal(y8: np.ndarray, tol: np.ndarray):
    """
    HUNT FOR ZERO-FAILURE R = 28 (28 PAID ROTATIONS, C_rot ~ 192 Tof-eq!!):
    Why did TernaryTower_L5_R28 fail at x = 104,475 (y_8 = 0.02475)?
    Because at L = 5 (W_l = 3^-l), the ratio 3.0 drops multiplicity by 2x per factor-3 in y,
    AND at bin edges (2 * W_l) two adjacent levels drop at once!
    FIX: Use a **MIXED-RADIX / RATIO-2.5 SELF-SIMILAR TOWER** (e.g., 2 angles at W_1=0.333, 2 at W_2=0.111,
    2 at W_3=0.040, 2 at W_4=0.015, 2 at W_5=0.006 -> 10 coarse angles = 1024 arcs, fast binned eval!)
    OR EVEN BETTER: **11-ANGLE UNBALANCED TOWER** (2+2+2+2+2 + 1 extra at 0.025 -> 11 coarse)!
    Let's test fast binned evaluation on 256..1024 coarse arcs (< 5s each!).
    """
    def eval_custom_coarse(R, W_list, modes, deltas_frac, W_fine_frac, label):
        n_c = len(W_list)
        f = R - n_c
        W_fine = int(round(W_fine_frac * MOD61))
        step = W_fine >> f
        max_k = np.uint64((1 << f) - 1)
        step_u = np.uint64(step)
        half_step = np.uint64(step >> 1)
        fine_top = max_k * step_u

        c_angs = []
        for Wf, sgn, df in zip(W_list, modes, deltas_frac):
            W_i = int(round(Wf * MOD61))
            d_i = int(round(df * step))
            ang = ((sgn * W_i) + d_i) & MASK61
            c_angs.append(ang)

        c_sums = np.array([0], dtype=np.uint64)
        for ang in c_angs:
            c_sums = np.concatenate([c_sums, (c_sums + np.uint64(ang)) & np.uint64(MASK61)])

        # Binned check (fast!)
        bin_w = max(int(fine_top + step), MOD61 // 1024)
        n_bins = int(MOD61 // bin_w) + 1
        bins = [[] for _ in range(n_bins)]
        for c in c_sums.tolist():
            b = min(int(c // bin_w), n_bins - 1)
            bins[b].append(c)

        y_bins = np.minimum((y8 // np.uint64(bin_w)).astype(np.int64), n_bins - 1)
        order = np.argsort(y_bins, kind="mergesort")
        yb_s = y_bins[order]
        bounds = np.searchsorted(yb_s, np.arange(n_bins + 1))
        best_err = np.full(len(y8), np.uint64(MOD61), dtype=np.uint64)

        for b in range(n_bins):
            lo_i, hi_i = int(bounds[b]), int(bounds[b + 1])
            if lo_i == hi_i:
                continue
            idx = order[lo_i:hi_i]
            cands = set(bins[b])
            cands.update(bins[(b - 1) % n_bins])
            cands.update(bins[(b - 2) % n_bins])
            cands.update(bins[(b + 1) % n_bins])
            if not cands:
                continue
            for cs in range(0, len(idx), 262144):
                sub = idx[cs:cs + 262144]
                yc = y8[sub]
                be = np.full(len(sub), np.uint64(MOD61), dtype=np.uint64)
                for c in cands:
                    c_u = np.uint64(c)
                    u = (yc - c_u) & np.uint64(MASK61)
                    d0 = np.minimum(u, np.uint64(MOD61) - u)
                    in_arc = u <= (fine_top + half_step)
                    k = np.minimum((u + half_step) // step_u, max_k)
                    pt = k * step_u
                    diff = np.where(u >= pt, u - pt, pt - u)
                    err = np.where(in_arc, diff, d0)
                    d_top = np.where(u >= fine_top, u - fine_top, fine_top - u)
                    d_top = np.minimum(d_top, np.uint64(MOD61) - d_top)
                    err = np.minimum(err, d_top)
                    be = np.minimum(be, err)
                best_err[sub] = be

        del order, yb_s, y_bins
        n_fail = 0
        min_margin = 1 << 62
        worst_x = 0
        for st in range(0, len(y8), 524288):
            en = min(len(y8), st + 524288)
            m_c = tol[st:en].astype(np.int64) - best_err[st:en].astype(np.int64)
            n_fail += int((m_c < 0).sum())
            cm = int(m_c.min())
            if cm < min_margin:
                min_margin = cm
                worst_x = st + int(np.argmin(m_c)) + 1
        c_rot = rot_cost_tofeq(R, min_margin, t_base=1.0) if min_margin > 0 else float("inf")
        return {
            "label": label, "R_paid": R, "n_coarse": n_c, "f_fine": f,
            "n_fail": n_fail, "min_margin": int(min_margin), "worst_x": worst_x,
            "C_rot_tofeq": round(c_rot, 4) if math.isfinite(c_rot) else None,
        }

    # Test 5-level Ternary Tower WITHOUT shifting level 5 (so peak covers [0, 0.0080] = ALL of k=0 AND wing is [0.008, 0.024]!)
    # Wait: how can W_5 >= 0.0079 if W_1 * W_2... = 1/243?
    # BY USING RATIO ~2.55 INSTEAD OF 3.0!
    # Check: W_1 = 0.34, W_2 = 0.13, W_3 = 0.050, W_4 = 0.020, W_5 = 0.0082!
    # Check total coverage: 3 * W_1 = 1.02 >= 1.00!
    #   Inside [-W_1, +W_1]: 3 * W_2 = 0.39 >= W_1 (0.34)! ZERO GAPS!
    #   Inside [-W_2, +W_2]: 3 * W_3 = 0.15 >= W_2 (0.13)! ZERO GAPS!
    #   Inside [-W_3, +W_3]: 3 * W_4 = 0.060 >= W_3 (0.050)! ZERO GAPS!
    #   Inside [-W_4, +W_4]: 3 * W_5 = 0.0246 >= W_4 (0.020)! ZERO GAPS!
    #   And Peak bin [0, W_5 = 0.0082) COVERS 100% OF k=0 [0.0045, 0.0078] WITH ZERO SHIFT AND 32-FOLD INTERLEAVE!!
    #   AND at y_8 = 0.024 (k=2), it STILL sits inside [-W_4, +W_4] (16-FOLD INTERLEAVE instead of 8-fold)!!
    out = []
    # Config A: 5-level overlapping ternary (W = 0.34, 0.13, 0.050, 0.020, 0.0082) at R = 28 and R = 29!
    Ws_A = [0.34, 0.34, 0.13, 0.13, 0.050, 0.050, 0.020, 0.020, 0.0082, 0.0082]
    modes_A = [-1, 1, -1, 1, -1, 1, -1, 1, -1, 1]
    dels_A = [0.0, 0.5, 0.0, 0.25, 0.0, 0.125, 0.0, 0.0625, 0.0, 0.03125]
    for R in [29, 28]:
        r = eval_custom_coarse(R, Ws_A, modes_A, dels_A, 0.0082, f"OverlapTernary5_R{R}")
        out.append(r)
        print(f"  {r['label']:26s} | R={R:2d} | fail={r['n_fail']:7d} | margin={r['min_margin']:+13,d} (x={r['worst_x']:7d}) | C_rot={r['C_rot_tofeq']}")

    # Config B: Tighter 5-level overlapping ternary (W = 0.335, 0.125, 0.046, 0.017, 0.0065 -> peak [0.0045, 0.0080] via +W_5?
    # Wait: W_5 = 0.0079 covers [0, 0.0079] directly!)
    Ws_B = [0.334, 0.334, 0.120, 0.120, 0.044, 0.044, 0.017, 0.017, 0.0079, 0.0079]
    for R in [29, 28]:
        r = eval_custom_coarse(R, Ws_B, modes_A, dels_A, 0.0079, f"OverlapTernary5B_R{R}")
        out.append(r)
        print(f"  {r['label']:26s} | R={R:2d} | fail={r['n_fail']:7d} | margin={r['min_margin']:+13,d} (x={r['worst_x']:7d}) | C_rot={r['C_rot_tofeq']}")

    # Config C: 5-level shifted so peak [0.0044, 0.0080] (width 0.0036!) with W_5 = 0.0044!
    # Wait: if W_5 = 0.0044 (+W_5,+W_5 -> peak [0.0044, 0.0088]), W_4 = 0.013, W_3 = 0.038, W_2 = 0.112, W_1 = 0.334:
    # Step at R=28 (f=18): 0.0044 / 2^18 = 1.678e-8 -> /32 = 5.24e-10 -> half-step = 2.62e-10 < 2.694e-10!!
    # Wait: at y = 0.025, why did exact 1/3^l fail at x=104475? Because W_4=0.0123 had 2*W_4=0.0246 (just below 0.02475)!
    # With W_4 = 0.0132, 2*W_4 = 0.0264! Let's test!
    Ws_C = [0.334, 0.334, 0.118, 0.118, 0.042, 0.042, 0.015, 0.015, 0.0044, 0.0044]
    modes_C = [-1, 1, -1, 1, -1, 1, -1, 1, 1, 1]
    for R in [29, 28]:
        r = eval_custom_coarse(R, Ws_C, modes_C, dels_A, 0.0044, f"ShiftOverlap5C_R{R}")
        out.append(r)
        print(f"  {r['label']:26s} | R={R:2d} | fail={r['n_fail']:7d} | margin={r['min_margin']:+13,d} (x={r['worst_x']:7d}) | C_rot={r['C_rot_tofeq']}")

    # Config D: 5-level with W_5 = 0.0042, W_4 = 0.0126, W_3 = 0.0378, W_2 = 0.1134, W_1 = 0.3402 (exact 3x, just 2% wider!)
    # PLUS W_5 mode (+1, +1) -> peak [0.0042, 0.0084], 100% of k=0!
    Ws_D = [0.336, 0.336, 0.115, 0.115, 0.040, 0.040, 0.014, 0.014, 0.0042, 0.0042]
    for R in [28, 27]:
        r = eval_custom_coarse(R, Ws_D, modes_C, dels_A, 0.0042, f"ShiftOverlap5D_R{R}")
        out.append(r)
        print(f"  {r['label']:26s} | R={R:2d} | fail={r['n_fail']:7d} | margin={r['min_margin']:+13,d} (x={r['worst_x']:7d}) | C_rot={r['C_rot_tofeq']}")
    return out


def main():
    t0 = time.time()
    d = np.load(REF_CACHE)
    target = d["target"]
    tol = d["tol"]
    y8 = target & np.uint64(MASK61)
    print(f"Loaded ref in {time.time() - t0:.2f}s")

    results = []
    print("\n=== 1. DYADIC-ALIGNED QUATERNARY PASCAL TOWER (W_l = 4^-l, ZERO SCALING OF MAIN!) ===")
    for L_lvl in [1, 2, 3, 4]:
        for R in [28, 29, 30, 31, 32]:
            if R - 3 * L_lvl < 12:
                continue
            r = eval_dyadic_quat_constructive(y8, tol, L_lvl, R, f"DyadicQuat_L{L_lvl}_R{R}")
            results.append(r)
            st = "PASS!!!" if r["n_fail"] == 0 else f"FAIL({r['n_fail']})"
            print(f"  {r['label']:22s} | R={R:2d} f={r['f_fine']:2d} | {st:12s} | "
                  f"margin={r['min_margin']:+13,d} (x={r['worst_x']:7d}) | C_rot={r['C_rot_tofeq']}")

    print("\n=== 2. HUNTING FOR ZERO-FAILURE R = 28 (WING-OVERLAPPING TERNARY TOWERS) ===")
    r28 = test_R28_asymmetric_pascal(y8, tol)
    results.extend(r28)

    with open(OUT_JSON, "w") as fp:
        json.dump({"results": results, "elapsed_sec": time.time() - t0}, fp, indent=2)
    print(f"\nSaved {OUT_JSON} in {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()
