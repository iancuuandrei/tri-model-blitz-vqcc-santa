# SPDX-License-Identifier: Apache-2.0
"""Screen ultra-cheap hardware Mod-3x Sandwich bitgen curves on F5_1ms + D2_mux17 (ALL 3,133,452 inputs!)
for BOTH L = 6 (B = 13) and L = 5 (B = 14).

Enforces the exact 4 hardware invariants discovered for Q36 m=7:
  1. hP.min() >= 0         (unsigned C >= 0 in LIFT!)
  2. hP[top] <= 1528       (no U overflow on x = 2^20!)
  3. hP[x=15] >= 226       (exact w>>33 Clifford bucket on x=15!)
  4. hP[x=3] >= 516        (exact w>>33 Clifford bucket on x=3!)

Tests:
  - Quadratic precision:
      * s15_full (s<=15 all 6 pairs)
      * s15_3p   (s<=14 + 3 pairs of s=15 -> 1 FA!)
      * s15_0p   (s<=14 full, 0 pairs of s=15!)
      * s14_hw   (exact hardware FA compression of s=12,13,14 -> 6 FAs total!)
      * s15_hw3  (exact hardware FA compression of s=12,13,14 + 3 pairs s=15 -> 7 FAs total!)
      * s15_hw6  (exact hardware FA compression of s=12,13,14,15 -> 8 FAs total!)
  - Ultra-cheap single-rounding cubics (in half-P = 8/16 P units, capped <= 17):
      * c_ex     (exact cubic, reference ceiling)
      * c_b5     (5-bit table, reference)
      * c_5and   (5 ANDs: ab, ad, ae, abd, bd)
      * c_4and   (4 ANDs: ab, ad, ae, abd -> max err <= 0.5 P!)
      * c_3and   (3 ANDs: ab, ad, abd)
      * c_4mag   (4 ANDs: 4*(A&B)+2*(A&D)+(A&E)+(A|(B&D)) in P-units, shifted to 16th-P!)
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
    main_m, MAX_X, offset,
)
from screen_sandwich_3m import div1_f5_dm1
from screen_l6_l7_3m import eval_both_parity


def fa(a, b, c):
    return (a ^ b ^ c), ((a & b) | (a & c) | (b & c))


def main():
    t0 = time.time()
    target, tol = load_reference()
    x = np.arange(1, MAX_X + 1, dtype=np.int64)
    off_arr = offset(x).astype(np.uint64) << 61
    k, q, dl = norm_root_m7_full(x)
    D = div1_f5_dm1(q, dl, "1ms")
    _, P0, _ = div2_m7_from_D19(q, D, F2=1, mux_upto=17)
    code = np.array([0, 1, 2], dtype=np.int64)[np.maximum(0, k - 7)]
    P = P0 ^ code
    rand_idx = np.random.default_rng(12345).integers(256, MAX_X, 2500)

    results = []
    for L in (6, 5):
        B = 19 - L
        half = 1 << (B - 1)
        t = np.arange(-half, half, dtype=np.int64)
        def zb(i):
            return (t < 0).astype(np.int64) if i == 1 else (~t >> (B - i)) & 1
        a_mid = (t + 0.5) * (1 << L) / (2.0**25)
        ex_u = 1.0 + 1.5 * (a_mid**2) * (2.0**25) + 1.25 * (a_mid**3) * (2.0**25)
        ex_p = 0.5 * (ex_u - 0.5)

        # Exact (1 - x_ij) sums by diagonal s = 3..15
        S_eq = {}
        pairs = {}
        for sv in range(3, 16):
            plist = [1 - (zb(i) ^ zb(sv - i)) for i in range(1, B + 1) if i < sv - i <= B]
            pairs[sv] = plist
            S_eq[sv] = sum(plist) if plist else np.zeros_like(t)

        # Base s <= 11 (exact inside 3 * S_int!)
        S_int = np.zeros_like(t)
        for sv in range(3, 12):
            S_int += S_eq[sv] << (11 - sv)

        # Hardware exact FA trees on p12 (5), p13 (6), p14 (6), p15 (6)
        p12, p13, p14, p15 = pairs[12], pairs[13], pairs[14], pairs[15]
        # Exact 16th-P quadratic (0 at t=0):
        q16_s13 = 48 * S_int + 24 * S_eq[12] + 12 * S_eq[13]
        q16_s14 = q16_s13 + 6 * S_eq[14]
        q16_s15 = q16_s14 + 3 * S_eq[15]
        q16_s15_3 = q16_s14 + 3 * (p15[0] + p15[1] + p15[2]) + 4
        # Hardware-compressed s14 (ONLY carry-outs of p14! 2 FAs on p14 -> c14a, c14b weight 12/16 P each, dropping 2 sum bits of weight 6/16 P -> +/-0.375 P!):
        s14a, c14a = fa(p14[0], p14[1], p14[2])
        s14b, c14b = fa(p14[3], p14[4], p14[5])
        q16_s14_car = q16_s13 + 12 * (c14a + c14b) + 6  # mean of 6*(s14a+s14b) is 6!
        # Same + 1 FA carry on p15[0..2] (weight 6/16 P!):
        s15a, c15a = fa(p15[0], p15[1], p15[2])
        s15b, c15b = fa(p15[3], p15[4], p15[5])
        q16_s15_car = q16_s14 + 6 * (c15a + c15b) + 3   # ONLY 2 FAs on p15, dropping s15a, s15b!
        q16_s15_1fa = q16_s14 + 6 * c15a + 6            # ONLY 1 FA on p15!
        # Also s14_hw_full: keep s14a^s14b? No, s14a+s14b has 2 bits -> (s14a^s14b) + 2*(s14a&s14b)!
        # Check ALL 5 quadratic levels!
        q_modes = [
            ("s15_full", q16_s15 - int(q16_s15[half])),
            ("s15_car2", q16_s15_car - int(q16_s15_car[half])),
            ("s15_car1", q16_s15_1fa - int(q16_s15_1fa[half])),
            ("s14_full", q16_s14 - int(q16_s14[half])),
            ("s14_car2", q16_s14_car - int(q16_s14_car[half])),
        ]

        # Cubics in 16th-P units (capped <= 136 so positive tail doesn't overflow x=2^20!)
        sgn = 1 - 2 * (t < 0).astype(np.int64)
        z1 = (t < 0).astype(np.int64)
        mag = np.where(t < 0, ~t, t)
        A = (mag >> (B - 2)) & 1
        Bb = (mag >> (B - 3)) & 1
        D_b = (mag >> (B - 4)) & 1
        E = (mag >> (B - 5)) & 1
        F_b = (mag >> (B - 6)) & 1
        ab = A & Bb; ad = A & D_b; ae = A & E; bd = Bb & D_b; abd = ab & D_b; abe = ab & E

        c_ex = np.clip(np.rint(20.0 * (a_mid**3) * (2.0**24)).astype(np.int64), -160, 136)
        bin5 = (A << 4) | (Bb << 3) | (D_b << 2) | (E << 1) | F_b
        m5_ex = np.minimum(17, np.rint(20.0 * (((bin5 + 0.5) / 32.0)**3)).astype(np.int64))
        # Ultra-cheap AND cubics (in half-P = 8/16 P units!):
        m_4and = Bb + 3 * A + 5 * ab + 2 * ad + 4 * abd + 2 * ae              # 4 ANDs: ab, ad, ae, abd -> [0..17]
        m_5and = 3 * A + 6 * ab + 2 * ad + 3 * abd + 2 * ae + bd              # 5 ANDs: ab, ad, ae, abd, bd -> [0..17]
        m_3and = Bb + 3 * A + 6 * ab + 3 * ad + 3 * abd                       # 3 ANDs: ab, ad, abd -> [0..16]
        # 4-AND integer-P magic cubic (0..8 P = 0..16 half-P -> 16*P_val, ONLY 4 ANDs: ab, ad, ae, bd? Wait A|(B&D) = 2 ANDs -> 5 ANDs total? No: ~A & B & D -> 2 ANDs, or (A|(B&D)) = A ^ (~A & (B&D)) = 2 ANDs, total 5 ANDs!):
        # Wait: A & B, A & D, A & E, B & D -> 4 ANDs, and A | (B&D) = A + bd - abd!
        # Better: pure 4-AND in P-units (4*ab + 2*ad + ae + A + bd - abd? No, 4*ab + 2*ad + ae + A = [0..8] is ONLY 3 ANDs: ab, ad, ae!!):
        m_3and_P = 4 * ab + 2 * ad + ae + A  # ONLY 3 ANDs (ab, ad, ae)!! Values in P-units: A=0 -> 0; A=1,B=0 -> [1,2,3,4]; A=1,B=1 -> [5,6,7,8]!
        # Compare with exact cubic in P-units on bin4 = 0..15:
        #   exact: [0,0,0,0, 0,0.4,0.7,1.0,  1.5,2.1,2.8,3.7,  4.8,6.0,7.5,9.1]
        #   3andP: [0,0,0,0, 0,0,  0,  0,    1,  2,  3,  4,    5,  6,  7,  8  ]  (err <= 1.1 P = 2.2 U!)
        #   4andP (+ bd): [0,0,0,0, 0,0,1,1, 1,2,3,4, 5,6,8,9? cap 8 -> 4*ab + 2*ad + ae + A + (~A & bd)] -> 4 ANDs!
        #   3and_hP2: in half-P, 2*A + 6*ab + 4*ad + 2*ae + 2*abd? Wait:
        #   Look at `m_3and_P2 = 4*ab + 2*ad + ae + A` (ONLY 3 ANDs, AND it's ALREADY in integer P-units -> ZERO extra scaling/shift needed!!):
        c_modes = [
            ("c_ex    ", c_ex),
            ("c_b5    ", sgn * m5_ex * 8),
            ("c_5and  ", sgn * m_5and * 8),
            ("c_4and  ", sgn * m_4and * 8),
            ("c_3and  ", sgn * m_3and * 8),
            ("c_3andP ", sgn * m_3and_P * 16),  # ONLY 3 ANDs AND INTEGER P-UNITS!!
            ("c_4andP ", sgn * (4 * ab + 2 * ad + ae + (A | bd)) * 16),  # 4-5 ANDs, INTEGER P-UNITS!
        ]

        idx_top = (260615 >> L) + half
        idx_15 = (-100656 >> L) + half
        idx_3 = (151577 >> L) + half
        T_idx = (P >> L) + half

        print(f"\n================ L = {L} (B = {B}) ================", flush=True)
        for qnm, q16 in q_modes:
            for cnm, c16 in c_modes:
                if qnm not in ("s15_full", "s15_car1", "s14_full") and cnm not in ("c_b5    ", "c_4and  ", "c_3andP "):
                    continue
                # Find valid b16 in [-8..+16] minimizing max error while satisfying all 4 invariants!
                best_b = None
                for b16 in range(-8, 17):
                    hP = (q16 + c16 + b16) >> 4
                    if (
                        int(hP.min()) >= 0
                        and int(hP[idx_top]) <= 1528
                        and int(hP[idx_15]) >= 226
                        and int(hP[idx_3]) >= 516
                    ):
                        # Evaluate error on reachable bins
                        err = float(np.max(np.abs(hP[:idx_top + 1] - ex_p[:idx_top + 1])))
                        if best_b is None or err < best_b[0]:
                            best_b = (err, b16, hP)
                if best_b is None:
                    print(f"  NO_INV {qnm:8s} + {cnm}", flush=True)
                    continue
                err_p, b16, hP = best_b
                hv = hP[T_idx]
                u0 = 2 * (P + hv)
                if int((u0 ^ 1).max()) >= 524288 or int(u0.min()) < -524288:
                    print(f"  OVF    {qnm:8s} + {cnm} b16={b16:+3d} umax={u0.max()}", flush=True)
                    continue
                C_val = ((P & ((1 << L) - 1)) + hv) >> L
                y0, _, wb0 = main_m(q, u0, 7, 3)
                y1, _, wb1 = main_m(q, u0 ^ 1, 7, 3)
                if wb0 or wb1:
                    continue
                m33, c33, wx33 = eval_both_parity(y0, y1, k, off_arr, target, tol, rand_idx, 33)
                tag = "WIN!" if m33 > 45_000_000 else ("ok  " if m33 > 0 else "FAIL")
                print(
                    f"  {tag} L={L} {qnm:8s} + {cnm} b16={b16:+3d} C=[{int(C_val.min()):2d},{int(C_val.max()):2d}] "
                    f"max={err_p*2:4.2f}U | R33={m33/1e6:+6.1f}M ({c33:6.2f}T, wx={wx33:7d})",
                    flush=True,
                )
                results.append(dict(
                    L=L, q=qnm, c=cnm.strip(), b16=b16,
                    C=[int(C_val.min()), int(C_val.max())],
                    max_u=round(err_p * 2, 3),
                    m33=int(m33), ch33=round(c33, 4), wx33=int(wx33),
                ))

    (HERE / "screen_cheap_bitgen_results.json").write_text(json.dumps(results, indent=2) + "\n")
    print(f"\nDone in {time.time()-t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
