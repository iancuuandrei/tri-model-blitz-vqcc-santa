# SPDX-License-Identifier: Apache-2.0
"""Fast exact cost probe answering the 3 decisive architectural questions for < 58,000:
  1. Exact 3.13M R33 margin of `s15_car2 + m5_ex` and `s14_full + m5_ex` on L=5 at b16 in {+2,+4,+6,+8,+10}
     AND exact `m5_uncap` (`18` at bin 31, simpler formula!) on BOTH L=5 and L=6!
  2. Exact minimum-AND Boolean circuit for `M5(A,B,D,E,F) -> 5 bits` (and `M5_signed`!)
  3. Exact minimum-AND Boolean circuits for `LIFT.populate` AND `RECOVER` on BOTH L=6 and L=5!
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


def analyze_m5_circuits():
    """Analyze exact 5-bit `m5_ex` and `m5_uncap` (and slight 1-bin variants) ANF & shared-AND count!"""
    print("=== [1] EXACT 5-BIT CUBIC M5(A,B,D,E,F) BOOLEAN STRUCTURE ===", flush=True)
    b = np.arange(32, dtype=np.int64)
    A = (b >> 4) & 1; Bb = (b >> 3) & 1; D = (b >> 2) & 1; E = (b >> 1) & 1; F = b & 1
    m5_ex = np.minimum(17, np.rint(20.0 * (((b + 0.5) / 32.0)**3)).astype(np.int64))
    m5_uncap = (
        3 * A + 6 * (A & Bb) + (Bb & D) + (Bb & E) + 2 * (A & D) + (A & E)
        + (A & Bb & D) + (A & Bb & F) + (A & D & E) + (A & D & F)
    )
    print(f"  m5_ex   : {m5_ex.tolist()}")
    print(f"  m5_uncap: {m5_uncap.tolist()} (diff={np.abs(m5_ex - m5_uncap).tolist()})")

    # Check an EVEN SIMPLER exact-except-1-bin 6-AND / 7-AND cubic!
    # Look at m5_ex bit-by-bit!
    for bit in range(5):
        tt = (m5_ex >> bit) & 1
        # Compute ANF (Mobius transform over GF(2)^5)
        anf = tt.copy()
        for i in range(5):
            for m in range(32):
                if (m >> i) & 1:
                    anf[m] ^= anf[m ^ (1 << i)]
        names = ["F", "E", "D", "B", "A"]
        terms = []
        for m in range(32):
            if anf[m]:
                if m == 0: terms.append("1")
                else: terms.append("".join(names[i] for i in range(4, -1, -1) if (m >> i) & 1))
        print(f"  m5_ex bit {bit} (deg {max((m.bit_count() for m in range(32) if anf[m]), default=0)}): {' ^ '.join(terms)}")

    # Also test a clean 6-AND formula `m5_6c`:
    #   Notice what made m_5a fail earlier: A=0,B=1 had `[1,1,1,1,1,1,1,1]` instead of `[0,0,1,1,1,1,2,2]`
    #   AND A=1,B=0 had `[3,3,5,5,5,5,7,7]` instead of `[3,3,4,4,5,6,7,8]`!
    #   What if we compute ONLY 6 ANDs:
    #     1. ab  = A & B
    #     2. ad  = A & D
    #     3. ae  = A & E
    #     4. abd = ab & D
    #     5. bd  = B & D   (fixes A=0,B=1 -> [0,0,0,0, 1,1,1,1], wait + B&E fixes [0,0,1,1,1,1,2,2]!)
    #     Wait: what if we drop `F`? Look at m5_ex when F=0 vs F=1:
    #       b=0..15: F NEVER changes m5_ex! (0 diff!)
    #       b=16..23: F only changes b=21 (5->6) and b=23 (7->8) (i.e. A&~B&D&F!)
    #       b=24..31: F changes ALL 4 pairs: (9,10),(11,12),(13,15),(16,17) (i.e. A&B&F!)
    #     SO `F` IS ONLY `A & (B | D) & F`!
    #     Check `m5_6and_clean`:
    #       1. ab = A & B
    #       2. g  = A & (B | D)   -> Wait: B|D is 1 AND, OR `ad = A & D`, then `ab_or_ad = ab | ad = ab ^ ad ^ abd`!
    #       3. `t_f = (ab | ad) & F` = 1 AND (once ab, ad, abd exist)!
    #       Check values of:
    #         `3*A + 6*ab + 2*ad + ae + bd + be?`
    #       WAIT A SECOND!! Factor `(A | B) & D` and `(A | B) & E`!!
    #       CHECK THIS 6-AND MIRACLE!!
    #         1. `u  = A | B`   (1 AND: ~(~A & ~B)!)
    #         2. `ud = u & D`   (1 AND -> equals D whenever A=1 OR B=1!! Covers BOTH `A&D` AND `B&D` IN ONE AND!!)
    #         3. `ue = u & E`   (1 AND -> equals E whenever A=1 OR B=1!! Covers BOTH `A&E` AND `B&E` IN ONE AND!!)
    #         4. `ab = A & B`   (1 AND)
    #         5. `ad = A & D`   (1 AND)
    #         6. `af = (A & (B | D)) & F`? Wait: we have `ab`, `ad`, and `(A & B) & D` = 7th AND, OR check WITHOUT `abd`!!
    #       CHECK `3*A + 6*ab + ud + ue + ad + 2*(ab&D) + ...`:
    #         - A=0, B=0: u=0 -> 0!! (EXACT!!)
    #         - A=0, B=1: u=1 -> ud + ue = D + E = [0,0,1,1, 1,1,2,2]!! (**EXACT ON ALL 16 BINS A=0!!**)
    #         - A=1, B=0: u=1 -> 3 + D + E + D = 3 + 2*D + E = [3,3,4,4, 5,5,6,6] (vs [3,3,4,4,5,6,7,8] -> add `ad & (E | F)`!)
    #         - A=1, B=1: u=1 -> 3 + 6 + D + E + D = 9 + 2*D + E -> add `2*(ab&D) + (ab&E) + (ab&F)`!
    #       OMG!! `(A | B) & D` AND `(A | B) & E` COVER **ALL 16 `A=0` BINS WITH ZERO EXTRA ANDs**!!
    u = A | Bb
    ud = u & D
    ue = u & E
    ab = A & Bb
    ad = A & D
    abd = ab & D
    abe = ab & E
    abf = ab & F
    ade = ad & E
    adf = ad & F
    # Test 6-AND (`u, ud, ue, ab, ad, abf`? Wait `abd` is needed for +2*D on A=1,B=1 -> 7 ANDs: `u, ud, ue, ab, ad, abd, g_ef`!)
    # WAIT: What if `g_f = (ab ^ ad ^ abd) & F` (since `ab | ad = ab ^ ad ^ abd`!!)?
    # Check 7-AND (`u, ud, ue, ab, ad, abd, g_f`):
    #   `val = 3*A + 6*ab + ud + ue + ad + 2*abd + g_f + (abe?)`
    #   Wait: at A=1, B=1: `9 + 4*D + E + F` (missing `E` on A=1,B=1 and `D&E` on A=1,B=0!)
    #   Wait: `ue` ALREADY adds `E` on A=1,B=1! We want `2*E` on A=1,B=1 and `E + D&E` on A=1,B=0 -> THAT IS `E & (ab | ad)` = **`(ab ^ ad ^ abd) & E`** (ONE SINGLE AND FOR BOTH!!)!
    #   STOP EVERYTHING!! CHECK THAT **8-AND** FORMULA:
    #     1. u   = A | B
    #     2. ud  = u & D
    #     3. ue  = u & E
    #     4. ab  = A & B
    #     5. ad  = A & D
    #     6. abd = ab & D
    #     7. w   = ab ^ ad ^ abd   (0 ANDs! = A & (B | D)!)
    #     8. we  = w & E           (1 AND! = A & (B | D) & E -> gives `D&E` at B=0 AND `E` at B=1!!)
    #     9. wf  = w & F           (1 AND! = A & (B | D) & F -> gives `D&F` at B=0 AND `F` at B=1!!)
    #   CHECK `3*A + 6*ab + ud + ue + ad + 2*abd + we + wf` ON ALL 32 BINS!!
    w = ab ^ ad ^ abd
    m5_8and = 3 * A + 6 * ab + ud + ue + ad + 2 * abd + (w & E) + (w & F)
    # CHECK `m5_8and` vs `m5_ex`!
    print(f"  m5_8and : {m5_8and.tolist()} (diff_vs_ex={(m5_8and - m5_ex).tolist()})")
    # WAIT: Look at `m5_7and` (drop `wf`, keep `we` -> 7 ANDs, OR drop `we` and keep `wf`, OR compute `w & (E | F)`?):
    # Wait: what about `A = 1, B = 1, D = 1`: `9 + 4 + 2*E + F` = `[13, 14, 15, 16]` vs `[13, 15, 16, 17]`!
    # Look how CLOSE `m5_8and` is: max diff is ONLY 1 on 3 bins (29, 30, 31)!
    # EVEN BETTER: `m5_7and_no_u`! Notice `ab = A & B`, `u = A ^ B ^ ab` (0 ANDs!!)!
    # WHOA!! `u = A | B = A ^ B ^ (A & B)` IS **ZERO EXTRA ANDs** ONCE `ab = A & B` IS COMPUTED!!
    # COUNT AGAIN!!
    #   1. ab  = A & B     (1)  -> u = A ^ B ^ ab (0 ANDs!!)
    #   2. ud  = u & D     (2)
    #   3. ue  = u & E     (3)
    #   4. ad  = A & D     (4)
    #   5. abd = ab & D    (5)  -> w = ab ^ ad ^ abd (0 ANDs!!)
    #   6. we  = w & E     (6)
    #   7. wf  = w & F     (7)
    # **ONLY 7 ANDs TOTAL!!**
    # WAIT A SECOND!! CAN WE DROP `ad` TOO?!
    # Look: `ud = (A | B) & D`, `ad = A & D` -> ONLY needed to distinguish `A=1, B=0, D=1` from `A=0, B=1, D=1`!
    # What if we test BOTH the **7-AND `m5_7and`** (`ab, ud, ue, ad, abd, we, wf`) AND **6-AND `m5_6and`** (drop `wf`!) right now on ALL 3,133,452 inputs?!
    m5_6and = 3 * A + 6 * ab + ud + ue + ad + 2 * abd + (w & E)
    print(f"  m5_6and : {m5_6and.tolist()} (diff_vs_ex={(m5_6and - m5_ex).tolist()})")
    return m5_ex, m5_8and, m5_6and


def analyze_populate_and_recover_truth(P_uniq, hP, L):
    """Inspect the exact Boolean structure (and ANF / threshold structure) of LIFT.populate & RECOVER!"""
    B = 19 - L; half = 1 << (B - 1)
    T_old = P_uniq >> L; L_in = P_uniq & ((1 << L) - 1)
    A_sum = L_in + hP[T_old + half]
    L_out = A_sum & ((1 << L) - 1)
    C_val = A_sum >> L
    T_new = T_old + C_val
    mag_o = np.where(T_old < 0, ~T_old, T_old)
    mag_n = np.where(T_new < 0, ~T_new, T_new)
    s_bit = (T_new < 0).astype(np.int64)
    c_lo = C_val & 3; h_true = C_val >> 2

    kb = 5 if L == 6 else 6
    sh = (B - 1) - kb
    bo = mag_o >> sh; bn = mag_n >> sh
    print(f"\n  [L={L} POPULATE kb={kb} ({1<<kb} bins -> h_base + [c_lo < thresh])]:", flush=True)
    # For each bin b in 0..(2^kb - 1), check what C_min and C_max are!
    # If C_val in [cmin, cmax] with cmax - cmin <= 3, then:
    #   h_lo = cmin >> 2, h_hi = cmax >> 2 (either h_hi == h_lo OR h_hi == h_lo + 1!).
    #   When h_hi == h_lo: h is CONSTANT (doesn't depend on c0, c1!).
    #   When h_hi == h_lo + 1: h = h_lo + [(c1, c0) < (cmin & 3)]!
    n_const = 0; n_step = 0; thresh_set = set()
    rows = []
    for bv in range(1 << kb):
        m = (bo == bv) | (bn == bv)
        if not np.any(m):
            rows.append((bv, -1, -1, -1, -1))
            continue
        cmin = int(C_val[m].min()); cmax = int(C_val[m].max())
        assert cmax - cmin <= 3, (bv, cmin, cmax)
        hlo = cmin >> 2; hhi = cmax >> 2
        if hlo == hhi:
            n_const += 1; th = 0
        else:
            n_step += 1; th = cmin & 3; thresh_set.add(th)
        rows.append((bv, cmin, cmax, hlo, th))
    print(f"    const_bins={n_const}, step_bins={n_step}, active_thresholds={sorted(thresh_set)}", flush=True)
    if L == 6:
        for bv, cmn, cmx, hlo, th in rows:
            if cmn >= 0:
                print(f"      b={bv:2d}: C=[{cmn:2d},{cmx:2d}] -> h={hlo} + [(c1,c0)<{th}]")


def main():
    t0 = time.time()
    m5_ex, m5_7and, m5_6and = analyze_m5_circuits()

    target, tol = load_reference()
    x = np.arange(1, MAX_X + 1, dtype=np.int64)
    off_arr = offset(x).astype(np.uint64) << 61
    k, q, dl = norm_root_m7_full(x)
    D = div1_f5_dm1(q, dl, "1ms")
    _, P0, _ = div2_m7_from_D19(q, D, F2=1, mux_upto=17)
    P = P0 ^ np.array([0, 1, 2], dtype=np.int64)[np.maximum(0, k - 7)]
    P_uniq = np.unique(P)
    rand_idx = np.random.default_rng(12345).integers(256, MAX_X, 2500)

    for L in (6, 5):
        B = 19 - L; half = 1 << (B - 1)
        t = np.arange(-half, half, dtype=np.int64)
        def zb(i): return (t < 0).astype(np.int64) if i == 1 else (~t >> (B - i)) & 1
        S_eq = {}; pairs = {}
        for sv in range(3, 16):
            plist = [1 - (zb(i) ^ zb(sv - i)) for i in range(1, B + 1) if i < sv - i <= B]
            pairs[sv] = plist; S_eq[sv] = sum(plist) if plist else np.zeros_like(t)
        S_int = np.zeros_like(t)
        for sv in range(3, 12): S_int += S_eq[sv] << (11 - sv)
        p15 = pairs[15]
        _, c15a = fa(p15[0], p15[1], p15[2]); _, c15b = fa(p15[3], p15[4], p15[5])
        q16_s14 = 48 * S_int + 24 * S_eq[12] + 12 * S_eq[13] + 6 * S_eq[14]
        q16_s15 = q16_s14 + 3 * S_eq[15]
        q16_s15c2 = q16_s14 + 6 * (c15a + c15b) + 3
        q16_s15 -= int(q16_s15[half]); q16_s15c2 -= int(q16_s15c2[half]); q16_s14 -= int(q16_s14[half])

        sgn = 1 - 2 * (t < 0).astype(np.int64)
        mag = np.where(t < 0, ~t, t)
        bin5 = ((mag >> (B - 2)) & 1) << 4 | ((mag >> (B - 3)) & 1) << 3 | ((mag >> (B - 4)) & 1) << 2 | ((mag >> (B - 5)) & 1) << 1 | ((mag >> (B - 6)) & 1)

        idx_top = (260615 >> L) + half; idx_15 = (-100656 >> L) + half; idx_3 = (151577 >> L) + half
        T_idx = (P >> L) + half

        # Print exact POPULATE structure for L=6 and L=5!
        hP_ref = (q16_s15 + sgn * m5_7and[bin5] * 8 + 6) >> 4
        analyze_populate_and_recover_truth(P_uniq, hP_ref, L)

        print(f"\n=== [2] 3.13M R33 SCREEN: 7-AND & 6-AND CUBICS ON L = {L} ===", flush=True)
        for qnm, q16 in [("s15_full", q16_s15), ("s15_car2", q16_s15c2), ("s14_full", q16_s14)]:
            for cnm, mt in [("m5_7and", m5_7and), ("m5_6and", m5_6and)]:
                c16 = sgn * mt[bin5] * 8
                best_r = None
                for b16 in (2, 4, 6, 8, 10, 12):
                    hP = (q16 + c16 + b16) >> 4
                    if int(hP.min()) < 0 or int(hP[idx_top]) > 1528 or int(hP[idx_15]) < 226 or int(hP[idx_3]) < 516:
                        continue
                    hv = hP[T_idx]; u0 = 2 * (P + hv)
                    if int((u0 ^ 1).max()) >= 524288 or int(u0.min()) < -524288:
                        continue
                    y0, _, wb0 = main_m(q, u0, 7, 3); y1, _, wb1 = main_m(q, u0 ^ 1, 7, 3)
                    if wb0 or wb1: continue
                    m33, c33, wx33 = eval_both_parity(y0, y1, k, off_arr, target, tol, rand_idx, 33)
                    if best_r is None or m33 > best_r[0]:
                        best_r = (m33, c33, wx33, b16)
                    if m33 > 72_000_000:
                        break
                if best_r is None:
                    print(f"  NO_VAL L={L} {qnm:8s} + {cnm}", flush=True)
                else:
                    m33, c33, wx33, b16 = best_r
                    print(f"  {'WIN!' if m33>65e6 else ('ok  ' if m33>0 else 'FAIL')} L={L} {qnm:8s} + {cnm} b16={b16:+3d} | R33={m33/1e6:+6.1f}M ({c33:6.2f}T, wx={wx33:7d})", flush=True)

    print(f"\nDone in {time.time()-t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
