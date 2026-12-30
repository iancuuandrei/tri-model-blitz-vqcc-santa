# SPDX-License-Identifier: Apache-2.0
"""Focused 3.13M screen of high-accuracy (<= 2.5 U) algebraic (3/2)p^2 + (5/2)p^3 curves
with proper P + 0.5 centering (u = 2*P + h_odd_parity) and BOTH P^(0,1,2) and P^(0,2,1)!
Tests:
  - t5_dm1 (240.5 T) + D2_dm1@C6 (235.0 T)  = 475.5 T
  - t5_dm1 (240.5 T) + D2_mux17@C6 (248.0 T) = 488.5 T
  - t6_dm1 (254.0 T) + D2_dm1@C6 (235.0 T)  = 489.0 T
  - t6_dm1 (254.0 T) + D2_mux17@C6 (248.0 T) = 502.0 T
Checks BOTH 33 rotations AND TRUE 32 rotations (w & ~1)!
"""
from __future__ import annotations

import os, sys, time, json
for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ARCH = HERE.parent
SKIP = ARCH / "council58" / "skip"
Q36M8 = ARCH / "q36_m8"
for _p in (HERE, SKIP, SKIP / "vendor", Q36M8):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from screen_front import (
    load_reference, norm_root_m7_full, div2_m7_from_D19,
    main_m, obs_std, eval_relaxed, check_skip_dropin_invariants, MAX_X, offset,
)
from screen_p021_3m import div1_tapered_m7


def build_h_tight(q_mode, c_mode, shift=0, L=7):
    """Build tight (<= 2.5 U error) algebraic h(T) for m=7, L=7 (B=12), centered for u = 2*P + h!
    Note: since true P_mid = P + 0.5, u_exact = 2*P + 1 + 1.5*p^2*2^27 + 2.5*p^3*2^27!
    Here we build the exact integer half-U or U sum and apply parity (h ^ t) & 1 == 0!
    """
    B = 19 - L
    half = 1 << (B - 1)
    t = np.arange(-half, half, dtype=np.int64)

    def z(i):
        return (t < 0).astype(np.int64) if i == 1 else (~t >> (B - i)) & 1

    # Compute in QUARTER-P units (= HALF-U units, 2x U-units!) so 0.5 U = 1 unit, then >> 1!
    # Exact (3/2)p^2 in HALF-U units (* 2^28): 6144 - sum (z_i^z_j) * 3 * 2^(13 - s)
    #   4*S: 2^(15 - s) half-U units (s=14 -> 2 half-U = 1 U = 0.5 P; s=15 -> 1 half-U = 0.5 U)
    #   -S : 2^(13 - s) half-U units (s=12 -> 2 half-U = 1 U; s=13 -> 1 half-U = 0.5 U)
    if q_mode == "exact_q":
        p_mid = (t + 0.5) * (1 << L) / (2.0**26)
        wq2 = np.rint(1.5 * (p_mid**2) * (2.0**28)).astype(np.int64)
    else:
        s4, s1 = {"4s13_s12": (13, 12), "4s14_s12": (14, 12), "4s14_s13": (14, 13), "4s15_s13": (15, 13)}[q_mode]
        wq2 = np.full_like(t, 6144)
        for i in range(1, B + 1):
            for j in range(i + 1, B + 1):
                s = i + j
                xij = z(i) ^ z(j)
                if s <= s4:
                    wq2 -= xij << (15 - s)
                if s <= s1:
                    wq2 += xij << (13 - s)

    # Cubic in HALF-U units (* 2^28, max = 40 half-U units = 20 U-units)!
    sgn = 1 - 2 * (t < 0).astype(np.int64)
    mag = np.where(t < 0, ~t, t)
    A = (mag >> (B - 2)) & 1; Bb = (mag >> (B - 3)) & 1; D = (mag >> (B - 4)) & 1; E = (mag >> (B - 5)) & 1
    s = [None] + [1 - 2 * z(i) for i in range(1, 7)]

    if c_mode == "exact_c":
        p_mid = (t + 0.5) * (1 << L) / (2.0**26)
        wc2 = np.rint(2.5 * (p_mid**3) * (2.0**28)).astype(np.int64)
    elif c_mode == "w0_10t":
        # ZERO CUBIC ANDs! Exact half-U Walsh (LP_inf = 0.98 U -> max|err| ~ 1.4 U!!):
        # 10*s1 + 9*s2 + 5*s3 + 2*s4 + 1*s5 + 4*s123 + 2*s124 + 1*s134 + 1*s234 + 1*s125 (max 36 half-U = 18 U!)
        wc2 = (10 * s[1] + 9 * s[2] + 5 * s[3] + 2 * s[4] + 1 * s[5]
               + 4 * (s[1] * s[2] * s[3]) + 2 * (s[1] * s[2] * s[4])
               + 1 * (s[1] * s[3] * s[4]) + 1 * (s[2] * s[3] * s[4]) + 1 * (s[1] * s[2] * s[5]))
    elif c_mode == "w0_8t":
        # ZERO CUBIC ANDs! 8 terms (max 34 half-U = 17 U!):
        wc2 = (10 * s[1] + 9 * s[2] + 5 * s[3] + 2 * s[4] + 1 * s[5]
               + 4 * (s[1] * s[2] * s[3]) + 2 * (s[1] * s[2] * s[4]) + 1 * (s[1] * s[3] * s[4]))
    elif c_mode == "w0_6t":
        # ZERO CUBIC ANDs! 6 terms (max 32 half-U = 16 U!):
        wc2 = (10 * s[1] + 8 * s[2] + 4 * s[3] + 2 * s[4]
               + 4 * (s[1] * s[2] * s[3]) + 2 * (s[1] * s[2] * s[4]))
    elif c_mode == "3and_abd":
        # 3 ANDs (ab, ad, abd): w = [-2, 4, 1, 1, 3, 6, 3, 3] in U-units (std=0.55 U, max=19 U!)
        ab = A & Bb; ad = A & D; abd = ab & D
        c_u = sgn * (-2 + 4 * A + 1 * Bb + 1 * D + 3 * E + 6 * ab + 3 * ad + 3 * abd)
        # Note at mag=0, -2 flips sign; zero out at top4==0 or keep pure affine!
        wc2 = 2 * c_u
    elif c_mode == "4and_abde":
        # 4 ANDs (ab, ad, abd, abe), NO constant -2! [4, 1, 2, 0, 4, 1, 3, 3] in U-units (max=18 U, max|err|=2.11 U!)
        ab = A & Bb; ad = A & D; abd = ab & D; abe = ab & E
        wc2 = 2 * sgn * (4 * A + 1 * Bb + 2 * D + 4 * ab + 1 * ad + 3 * abd + 3 * abe)
    else:
        raise ValueError(c_mode)

    # +2 in half-U = +1 in U (for P + 0.5 midpoint!), plus 2*shift
    h = ((wq2 + wc2 + 2 + 2 * shift) >> 1)
    h = np.clip(h, 0, (1 << 19) - 2)
    h ^= (h ^ t) & 1
    return h


def main():
    t0 = time.time()
    target, tol = load_reference()
    x = np.arange(1, MAX_X + 1, dtype=np.int64)
    off_arr = offset(x)
    k, q, dl = norm_root_m7_full(x)
    code_012 = np.array([0, 1, 2], dtype=np.int64)[np.maximum(0, k - 7)]
    code_021 = np.array([0, 2, 1], dtype=np.int64)[np.maximum(0, k - 7)]

    # First check exact P^(0,1,2) vs P^(0,2,1) on t5 + D2_mux17 and t5 + D2_dm1 with exact_q + exact_c!
    D5, w5 = div1_tapered_m7(q, dl, f=5); assert w5 == 0
    D6, w6 = div1_tapered_m7(q, dl, f=6); assert w6 == 0

    _, P5_dm1, _ = div2_m7_from_D19(q, D5, F2=1, mux_upto=0)
    _, P5_m17, _ = div2_m7_from_D19(q, D5, F2=1, mux_upto=17)
    _, P6_dm1, _ = div2_m7_from_D19(q, D6, F2=1, mux_upto=0)
    _, P6_m17, _ = div2_m7_from_D19(q, D6, F2=1, mux_upto=17)

    print("=== CHECKING P^(0,1,2) vs P^(0,2,1) WITH EXACT P+0.5 CENTERING ===", flush=True)
    h_ex = build_h_tight("exact_q", "exact_c", shift=-1, L=7)
    for fnm, P0 in [("t5+D2_dm1", P5_dm1), ("t5+D2_m17", P5_m17), ("t6+D2_dm1", P6_dm1), ("t6+D2_m17", P6_m17)]:
        for cnm, cx in [("P^012", code_012), ("P^021", code_021)]:
            P = P0 ^ cx
            u = 2 * P + h_ex[(P >> 7) + 2048]
            uo = int(np.sum((u < -524288) | (u >= 524288)))
            if uo:
                print(f"  OVF {fnm:10s} {cnm}: uo={uo} umax={u.max()}", flush=True)
                continue
            y0, _, wb = main_m(q, u, 7, 3)
            y1, _, _ = main_m(q, u ^ 1, 7, 3)
            m33r, c33r, m33, c33, wx33 = eval_relaxed(y0, y1, k, off_arr, target, tol, n_rot=33)
            m32r, c32r, m32, c32, wx32 = eval_relaxed(y0, y1, k, off_arr, target, tol, n_rot=32) if m33 > 85_000_000 else (-1, 999, -1, 999, -1)
            print(f"  {fnm:10s} {cnm}: R33={m33/1e6:+7.1f}M({c33:6.2f}T,raw={m33r/1e6:+7.1f}M,wx={wx33:7d}) | T32={m32/1e6:+5.1f}M({c32:6.2f}T)", flush=True)

    # Now screen tight algebraic curves on the winning CODE (P^012) across all 4 frontends!
    print("\n=== SCREENING TIGHT ALGEBRAIC CURVES (ALL 3,133,452 INPUTS, P^012) ===", flush=True)
    curves = [
        ("4s14_s13", "w0_10t",   -2),
        ("4s14_s13", "w0_8t",    -2),
        ("4s14_s13", "w0_6t",    -2),
        ("4s14_s13", "4and_abde",-2),
        ("4s14_s13", "3and_abd", -2),
        ("4s14_s12", "w0_10t",   -1),
        ("4s14_s12", "w0_8t",    -1),
        ("4s14_s12", "4and_abde",-1),
        ("4s13_s12", "w0_10t",   -4),
        ("4s13_s12", "w0_8t",    -4),
        ("4s13_s12", "4and_abde",-4),
        ("4s15_s13", "w0_10t",   -1),
    ]
    results = []
    inv_done = False
    for fnm, P0, f_cost in [
        ("t5+D2_dm1@C6",   P5_dm1, 475.5),
        ("t5+D2_mux17@C6", P5_m17, 488.5),
        ("t6+D2_dm1@C6",   P6_dm1, 489.0),
        ("t6+D2_mux17@C6", P6_m17, 502.0),
    ]:
        P = P0 ^ code_012
        T = P >> 7
        print(f"\n--- {fnm} (DIV1+DIV2 = {f_cost:.1f} T) ---", flush=True)
        for qm, cm, sh in curves:
            h = build_h_tight(qm, cm, shift=sh, L=7)
            hv = h[T + 2048]
            u = 2 * P + hv
            if int(u.max()) >= 524288:
                h = build_h_tight(qm, cm, shift=sh - 2, L=7)
                hv = h[T + 2048]
                u = 2 * P + hv
                sh_eff = sh - 2
            else:
                sh_eff = sh
            if int(u.max()) >= 524288 or int(u.min()) < -524288:
                print(f"  OVF {qm:8s} {cm:9s} sh={sh_eff:+2d}: umax={u.max()}", flush=True)
                continue
            y0, _, wb = main_m(q, u, 7, 3)
            yb = int(np.sum((y0 < (1 << 25)) | (y0 >= (1 << 26))))
            if wb or yb:
                print(f"  BAD {qm:8s} {cm:9s} sh={sh_eff:+2d}: wb={wb} yb={yb}", flush=True)
                continue
            hP = hv >> 1
            C_val = ((P & 127) + hP) >> 7
            y1, _, _ = main_m(q, u ^ 1, 7, 3)
            m33r, c33r, m33, c33, wx33 = eval_relaxed(y0, y1, k, off_arr, target, tol, n_rot=33)
            if m33 > 85_000_000:
                m32r, c32r, m32, c32, wx32 = eval_relaxed(y0, y1, k, off_arr, target, tol, n_rot=32)
            else:
                m32, c32, wx32 = -1, 999.0, -1
            best_ph = min(c33, c32)
            best_rt = "32r" if c32 < c33 else "33r"
            tag = "WIN!" if m33 > 0 else "FAIL"
            print(
                f"  {tag} {qm:8s} {cm:9s} sh={sh_eff:+2d} C=[{int(C_val.min()):2d},{int(C_val.max()):2d}] | "
                f"R33={m33/1e6:+6.1f}M({c33:6.2f}T,raw={m33r/1e6:+6.1f}M,wx={wx33:7d}) | "
                f"T32={m32/1e6:+5.1f}M({c32:6.2f}T) | D12+Ph={f_cost+best_ph:6.2f}T [{best_rt}]",
                flush=True,
            )
            results.append(dict(
                front=fnm, f_cost=f_cost, qm=qm, cm=cm, sh=sh_eff,
                C=[int(C_val.min()), int(C_val.max())], hP=[int(hP.min()), int(hP.max())],
                m33_raw=int(m33r), m33_rel=int(m33), ch33=round(c33, 4), wx33=int(wx33),
                m32_rel=int(m32), ch32=round(c32, 4), wx32=int(wx32),
                d12_plus_ph=round(f_cost + best_ph, 4),
            ))
            if not inv_done and m33 > 50_000_000:
                bad = check_skip_dropin_invariants(q, u)
                print(f"    >>> DROP-IN BM_HEAD & END.recode CHECK (ALL 3.13M x 2): bad={bad} <<<", flush=True)
                inv_done = True

    (HERE / "screen_exact_curves_results.json").write_text(json.dumps(results, indent=2) + "\n")
    print(f"\nDone in {time.time()-t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
