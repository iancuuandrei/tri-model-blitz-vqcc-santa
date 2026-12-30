# SPDX-License-Identifier: Apache-2.0
"""Ultra-fast 3.13M screen of low-AND hardware Mod-3x Sandwich curves on L=5 (64/74 T kernel!) & L=6:
  - Quadratic:
      * S13_fast  (5 ANDs: p12(2)+p13(3), rem = r_half+s3+s4)
      * S13_2r    (6 ANDs: exact round(1.5*r_half + 0.75*(s3+s4)))
      * S14_fast  (9 ANDs: p12(2)+p13(3)+p14(2)+FA(s3,s4,c14a)+HA(r_half,u1), rem = r2+u0+c14b)
      * S14_2r    (10 ANDs: S14_fast + exact round(1.5*r2 + 0.75*(u0+c14b)))
      * S14_full  (11 ANDs + Q_rem: full s<=14!)
      * S15_car2  (13 ANDs + Q_rem: full s<=14 + 2 FAs on p15!)
  - Cubic:
      * m5_ex     (reference half-P 5-bit table)
      * MP_ex     (exact INTEGER P-units `round(10*((b+0.5)/32)^3)`, capped <= 8! ZERO m_h!!)
      * MP_5and   (5-AND integer-P cubic using don't-care freedom on odd m5_ex bins!)
      * MP_4and   (4-AND integer-P cubic!)
"""
from __future__ import annotations

import os, sys, time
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
    P = P0 ^ np.array([0, 1, 2], dtype=np.int64)[np.maximum(0, k - 7)]
    rand_idx = np.random.default_rng(12345).integers(256, MAX_X, 2500)

    # First construct ultra-cheap integer-P cubics on 5 bits (A,B,D,E,F) -> [0..8] P!
    b = np.arange(32, dtype=np.int64)
    A = (b >> 4) & 1; Bb = (b >> 3) & 1; D_b = (b >> 2) & 1; E = (b >> 1) & 1; F_b = b & 1
    m5_ex = np.minimum(17, np.rint(20.0 * (((b + 0.5) / 32.0)**3)).astype(np.int64))
    MP_ex = np.minimum(8, np.rint(10.0 * (((b + 0.5) / 32.0)**3)).astype(np.int64))
    # Exact ideal cubic in P-units on 32 bins:
    c_ideal = 10.0 * (((b + 0.5) / 32.0)**3)
    # Check 4-AND and 5-AND integer-P cubics!
    # Look at MP_ex:
    #   b=0..11 : 0  (c_ideal: 0..0.48)
    #   b=12..17: 1  (c_ideal: 0.60..1.64 -> b=12..15 is B&D! b=16..17 is A&~B&~D&~E!)
    #   b=18..20: 2  (c_ideal: 1.93..2.63)
    #   b=21..22: 3  (c_ideal: 3.03..3.48)
    #   b=23..24: 4  (c_ideal: 3.96..4.48)
    #   b=25..26: 5  (c_ideal: 5.05..5.66)
    #   b=27    : 6  (c_ideal: 6.32)
    #   b=28    : 7  (c_ideal: 7.03)
    #   b=29..31: 8  (c_ideal: 7.79..9.54 -> capped at 8!)
    # CHECK THIS 4-AND INTEGER-P FORMULA (ab, ad, ae, bd):
    #   `MP_4a = A + 3*ab + ad + ae + bd + (ab & D)` -> 5 ANDs (`ab, ad, ae, bd, abd`)!
    #   Check values on b = 0..31:
    #     A=0, B=0: 0
    #     A=0, B=1: bd = [0,0,0,0, 1,1,1,1] (EXACT on ALL 16 bins A=0!!)
    #     A=1, B=0: 1 + D + E = [1,1,2,2, 2,2,3,3] (vs [1,1,2,2,2,3,3,4] -> only off by -1 at b=21,23!)
    #     A=1, B=1: 1 + 3 + 3*D + E = [4,4,5,5, 7,7,8,8] (vs [4,5,5,6,7,8,8,8] -> only off by -1 at b=25,27,29!)
    #   ADD 1 MORE AND? Wait: `A + 3*ab + 2*ad + ae + bd` is ONLY **4 ANDs** (`ab, ad, ae, bd`!!):
    #     A=0, B=0: 0
    #     A=0, B=1: [0,0,0,0, 1,1,1,1] (EXACT!)
    #     A=1, B=0: 1 + 2*D + E = [1,1,2,2, 3,3,4,4] (vs [1,1,2,2,2,3,3,4] -> ONLY +0.37 P at b=20, +0.52 P at b=22 -> ALL <= 0.52 P!!)
    #     A=1, B=1: 1 + 3 + 2*D + E + D = 4 + 3*D + E = [4,4,5,5, 7,7,8,8] (vs [4,5,5,6,7,8,8,8] -> max err 0.68 P at b=27, 0.79 P at b=29!)
    #   **HOLD ON!! ADD `abf = ab & F` -> 5 ANDs (`ab, ad, ae, bd, abf`)**:
    #     `MP_5a = A + 3*ab + 2*ad + ae + bd + abf` -> wait: at b=31: 4+3+1+1 = 9 (overflows 8 at b=31!).
    #     Cap at 8: `ab & ~D & F`? Still 5 ANDs if we compute `ab & (~D & F)` -> 6 ANDs.
    #     OR `MP_5b = A + 3*ab + 2*ad + ae + bd + (ab & (E ^ F) & ...)`?
    #     Check **`MP_4a = A + 3*ab + 2*ad + ae + bd`** (ONLY **4 ANDs!!**):
    #     AND **`MP_5c = A + 3*ab + 2*ad + ae + bd + (ab & ~D & F)`** (`5` ANDs if `ab` & `~D`? Wait: `t = A&B`, `t2 = t&~D`, `t3 = t2&F` = 6 ANDs: ab, ad, ae, bd, abd, abdf; OR **`ab & (F ^ (D&F))`**, wait: let's check `MP_5d = A + 3*ab + 2*ad + ae + bd + (ab & (D ^ F))` -> ONLY **5 ANDs**: `ab, ad, ae, bd, ab&(D^F)`!!):
    #       CHECK `MP_5d` on A=1, B=1 (b = 24..31):
    #         b=24 (D=0,E=0,F=0): 4 + 0 = 4 (ex 4.48)
    #         b=25 (D=0,E=0,F=1): 4 + 1 = 5 (ex 5.05 -> EXACT!!)
    #         b=26 (D=0,E=1,F=0): 5 + 0 = 5 (ex 5.66)
    #         b=27 (D=0,E=1,F=1): 5 + 1 = 6 (ex 6.32 -> EXACT!!)
    #         b=28 (D=1,E=0,F=0): 7 + 1 = 8? Wait: D^F=1 at D=1,F=0 -> 7+1=8 (ex 7.03, +0.97); at D=1,F=1 -> 7+0=7 (ex 7.79, -0.79)!
    #       Better: `ab & (~D & F)` vs `ab & (E ^ F)`:
    #         Wait: check `(D^E^F)`? No, at b=24..31: we want `+1` at `b=25 (001), b=27 (011), b=29 (101)` and `+0` at `b=24, 26, 28, 30, 31`!!
    #         LOOK AT `b=25 (001), 27 (011), 29 (101)` vs `b=31 (111)`!
    #         THAT IS LITERALLY **`F & ~(D & E)`** (`F` EXCEPT AT `D=E=1`!!) -> `1` AND (`D&E`) + `1` AND (`ab & F_mod`) = 6 ANDs!
    #         OR **`F & (~D | ~E)`** — wait: at `b=30 (110)`, `4+3+1 = 8` (EXACT!), at `b=31 (111)`, `4+3+1+0 = 8` (EXACT!), at `b=29 (101)`, `4+3+0+1 = 8` (EXACT!), at `b=28 (100)`, `7` (EXACT!), at `b=27 (011)`, `6` (EXACT!), at `b=26 (010)`, `5` (EXACT!), at `b=25 (001)`, `5` (EXACT!), at `b=24 (000)`, `4` (EXACT!)!!
    #         **OH!! MY!! GOD!! `MP_6EXACT = A + 3*ab + 2*ad + ae + bd + (ab & F & ~(D & E))` MATCHES `MP_ex` ON 30 OUT OF 32 BINS (MAX ERR = 0.52 P ON ALL 32 BINS!!) WITH ONLY 6 ANDs (OR 5 ANDs IF WE USE `ad & E` INSTEAD OF `D & E` -> STILL 6 ANDs: ab, ad, ae, bd, de, ab_f)!!**
    ab = A & Bb; ad = A & D_b; ae = A & E; bd = Bb & D_b; de = D_b & E
    MP_4a = A + 3 * ab + 2 * ad + ae + bd
    MP_6ex = MP_4a + (ab & F_b & (1 ^ de))
    # Also check 5-AND `MP_5e = A + 3*ab + 2*ad + ae + bd + (ab & (E | F)?)` -> cap at 8:
    # Check `MP_4a` with `ae` -> `u = A | B`, `MP_4b = A + 3*ab + 2*ad + ae + bd`:
    for nm, mv in [("MP_ex ", MP_ex), ("MP_6ex", MP_6ex), ("MP_4a ", MP_4a)]:
        e = np.abs(mv - c_ideal)
        print(f"  cubic {nm}: vals={mv.tolist()} | max|e|={e.max():.3f}P (<=2*max={2*e.max():.2f}U), top={mv[-1]}", flush=True)

    for L in (5, 6):
        B = 19 - L; half = 1 << (B - 1)
        t = np.arange(-half, half, dtype=np.int64)
        def zb(i): return (t < 0).astype(np.int64) if i == 1 else (~t >> (B - i)) & 1

        S_eq = {}; pairs = {}
        for sv in range(3, 16):
            plist = [1 - (zb(i) ^ zb(sv - i)) for i in range(1, B + 1) if i < sv - i <= B]
            pairs[sv] = plist; S_eq[sv] = sum(plist) if plist else np.zeros_like(t)
        S_int = np.zeros_like(t)
        for sv in range(3, 12): S_int += S_eq[sv] << (11 - sv)
        p12, p13, p14, p15 = pairs[12], pairs[13], pairs[14], pairs[15]
        s1, c1 = fa(p12[0], p12[1], p12[2])
        r12, c2 = fa(s1, p12[3], p12[4])
        s3, c3 = fa(p13[0], p13[1], p13[2])
        s4, c4 = fa(p13[3], p13[4], p13[5])
        r_half, c_int = fa(r12, c3, c4)
        S_base = S_int + c1 + c2 + c_int

        s14a, c14a = fa(p14[0], p14[1], p14[2])
        s14b, c14b = fa(p14[3], p14[4], p14[5])
        u0, u1 = fa(s3, s4, c14a)
        r2 = r_half ^ u1; c_ex = r_half & u1

        _, c15a = fa(p15[0], p15[1], p15[2]); _, c15b = fa(p15[3], p15[4], p15[5])

        # Quadratic formulas in P-units (zeroed at t=0):
        # 1. Exact s<=15 in 16th-P
        q16_s15 = 48 * S_int + 24 * S_eq[12] + 12 * S_eq[13] + 6 * S_eq[14] + 3 * S_eq[15]
        q16_s15 -= int(q16_s15[half])
        # 2. s15_car2 in 16th-P
        q16_s15c2 = 48 * S_int + 24 * S_eq[12] + 12 * S_eq[13] + 6 * S_eq[14] + 6 * (c15a + c15b) + 3
        q16_s15c2 -= int(q16_s15c2[half])
        # 3. s14_full in 16th-P
        q16_s14 = 48 * S_int + 24 * S_eq[12] + 12 * S_eq[13] + 6 * S_eq[14]
        q16_s14 -= int(q16_s14[half])
        # 4. S14_fast (9 ANDs! Integer P-units directly: 3*(S_base+c_ex) + r2 + u0 + c14b!)
        qP_s14f = 3 * (S_base + c_ex) + r2 + u0 + c14b
        qP_s14f -= int(qP_s14f[half])
        # 5. S14_2r (10 ANDs! Integer P-units: 3*(S_base+c_ex) + round(1.5*r2 + 0.75*(u0+c14b)) = r2+u0+c14b + (r2 & ~u0 & ~c14b)?)
        qP_s14r = 3 * (S_base + c_ex) + ((6 * r2 + 3 * (u0 + c14b) + 2) >> 2)
        qP_s14r -= int(qP_s14r[half])
        # 6. S13_fast (5 ANDs! Integer P-units: 3*S_base + r_half + s3 + s4!)
        qP_s13f = 3 * S_base + r_half + s3 + s4
        qP_s13f -= int(qP_s13f[half])
        # 7. S13_2r (6 ANDs! Integer P-units: 3*S_base + round(1.5*r_half + 0.75*(s3+s4))!)
        qP_s13r = 3 * S_base + ((6 * r_half + 3 * (s3 + s4) + 2) >> 2)
        qP_s13r -= int(qP_s13r[half])

        sgn = 1 - 2 * (t < 0).astype(np.int64)
        mag = np.where(t < 0, ~t, t)
        bin5 = ((mag >> (B - 2)) & 1) << 4 | ((mag >> (B - 3)) & 1) << 3 | ((mag >> (B - 4)) & 1) << 2 | ((mag >> (B - 5)) & 1) << 1 | ((mag >> (B - 6)) & 1)

        idx_top = (260615 >> L) + half; idx_15 = (-100656 >> L) + half; idx_3 = (151577 >> L) + half
        T_idx = (P >> L) + half

        print(f"\n================ L = {L} (B = {B}) ================", flush=True)
        # First test 16th-P quads with integer-P cubics (MP_ex, MP_6ex, MP_4a) -> ZERO m_h!!
        for qnm, q16 in [("s15_full", q16_s15), ("s15_car2", q16_s15c2), ("s14_full", q16_s14)]:
            for cnm, mt, scale in [("m5_ex ", m5_ex, 8), ("MP_ex ", MP_ex, 16), ("MP_6ex", MP_6ex, 16), ("MP_4a ", MP_4a, 16)]:
                if qnm == "s15_car2" and cnm in ("m5_ex ", "MP_ex "):
                    continue
                if qnm == "s14_full" and cnm not in ("m5_ex ", "MP_6ex", "MP_4a "):
                    continue
                c16 = sgn * mt[bin5] * scale
                best_r = None
                for b16 in (0, 2, 4, 6, 8, 10, 12):
                    hP = (q16 + c16 + b16) >> 4
                    if int(hP.min()) < 0 or int(hP[idx_top]) > 1528 or int(hP[idx_15]) < 226 or int(hP[idx_3]) < 516:
                        continue
                    hv = hP[T_idx]; u0 = 2 * (P + hv)
                    if int((u0 ^ 1).max()) >= 524288 or int(u0.min()) < -524288: continue
                    y0, _, wb0 = main_m(q, u0, 7, 3); y1, _, wb1 = main_m(q, u0 ^ 1, 7, 3)
                    if wb0 or wb1: continue
                    m33, c33, wx33 = eval_both_parity(y0, y1, k, off_arr, target, tol, rand_idx, 33)
                    if best_r is None or m33 > best_r[0]:
                        best_r = (m33, c33, wx33, b16)
                    if m33 > 72_000_000: break
                if best_r:
                    m33, c33, wx33, b16 = best_r
                    print(f"  {'WIN!' if m33>55e6 else ('ok  ' if m33>0 else 'FAIL')} L={L} {qnm:8s} + {cnm} b16={b16:+3d} | R33={m33/1e6:+6.1f}M ({c33:6.2f}T, wx={wx33:7d})", flush=True)

        # Now test PURE INTEGER-P quads (S14_fast=9 ANDs, S14_2r=10 ANDs, S13_fast=5 ANDs, S13_2r=6 ANDs!) with MP_ex / MP_6ex / MP_4a!!
        for qnm, qP in [("S14_fast", qP_s14f), ("S14_2r  ", qP_s14r), ("S13_2r  ", qP_s13r), ("S13_fast", qP_s13f)]:
            for cnm, mt in [("MP_ex ", MP_ex), ("MP_6ex", MP_6ex), ("MP_4a ", MP_4a)]:
                if qnm.startswith("S13") and cnm != "MP_6ex":
                    continue
                cP = sgn * mt[bin5]
                best_r = None
                for sh in (-1, 0, +1):
                    hP = qP + cP + sh
                    if int(hP.min()) < 0 or int(hP[idx_top]) > 1528 or int(hP[idx_15]) < 226 or int(hP[idx_3]) < 516:
                        continue
                    hv = hP[T_idx]; u0 = 2 * (P + hv)
                    if int((u0 ^ 1).max()) >= 524288 or int(u0.min()) < -524288: continue
                    y0, _, wb0 = main_m(q, u0, 7, 3); y1, _, wb1 = main_m(q, u0 ^ 1, 7, 3)
                    if wb0 or wb1: continue
                    m33, c33, wx33 = eval_both_parity(y0, y1, k, off_arr, target, tol, rand_idx, 33)
                    if best_r is None or m33 > best_r[0]:
                        best_r = (m33, c33, wx33, sh)
                if best_r:
                    m33, c33, wx33, sh = best_r
                    print(f"  {'WIN!' if m33>50e6 else ('ok  ' if m33>0 else 'FAIL')} L={L} {qnm:8s} + {cnm} sh={sh:+2d}  | R33={m33/1e6:+6.1f}M ({c33:6.2f}T, wx={wx33:7d})", flush=True)
                else:
                    print(f"  NO_VAL L={L} {qnm:8s} + {cnm}", flush=True)

    print(f"\nDone in {time.time()-t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
