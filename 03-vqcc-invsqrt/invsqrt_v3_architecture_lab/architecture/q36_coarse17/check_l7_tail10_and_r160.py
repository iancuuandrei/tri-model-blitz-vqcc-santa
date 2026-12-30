# SPDX-License-Identifier: Apache-2.0
"""Decisive 60-second check of the TOP L=7 and L=6 ultra-cheap curves + REAL PHYSICAL r160 taps:
  1. Check `tail10_halfP_m5` (10-AND tail + exact m5, ZERO 3*Q_rem, ZERO s15!) with capped top bin (<=1528)
     on BOTH L = 7 AND L = 6 (D2_m17 487 T & D2_m18 489 T)!
  2. Check `tail12_s15c2_halfP_m5` (12-AND tail with c15a,c15b + exact m5, ZERO 3*Q_rem!) on L = 7 & L = 6!
  3. Run REAL physical `r160` 0-T CNOT tap optimization (`taps_lin.optimize_r160_taps`) on the winners!
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np

HERE = Path(__file__).resolve().parent
ARCH = HERE.parent
SKIP = ARCH / "council58" / "skip"
PAIRCOST = ARCH / "paircost"
Q36LIN = ARCH / "q36_lin_sub58"
Q36BE = ARCH / "q36_back_end"
for _p in (SKIP / "vendor", SKIP, Q36BE, Q36LIN, PAIRCOST, HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import phase1_screen as ps
import phase1_deep as pd
import pairroute
import taps_lin


def fa(a, b, c):
    return (a ^ b ^ c), ((a & b) | (a & c) | (b & c))


def make_tail_curves(L):
    B = 19 - L; half = 1 << (B - 1)
    t = np.arange(-half, half, dtype=np.int64)
    s = (t < 0).astype(np.int64); sgn = 1 - 2 * s
    mag = np.where(t < 0, ~t, t)
    def zb(i): return s if i == 1 else (~t >> (B - i)) & 1

    # Use S_eq (1 - xor) so everything is UNSIGNED positive!!
    S_eq = {}; pairs = {}
    for sv in range(3, 16):
        plist = [1 - (zb(i) ^ zb(sv - i)) for i in range(1, B + 1) if i < sv - i <= B]
        pairs[sv] = plist; S_eq[sv] = sum(plist) if plist else np.zeros_like(t)
    S_int = np.zeros_like(t)
    for sv in range(3, 12): S_int += S_eq[sv] << (11 - sv)

    p12, p13, p14, p15 = pairs[12], pairs[13], pairs[14], pairs[15]
    s12a, c12a = fa(p12[0], p12[1], p12[2])
    s12b, c12b = fa(s12a, p12[3], p12[4])
    s13a, c13a = fa(p13[0], p13[1], p13[2])
    s13b, c13b = fa(p13[3], p13[4], p13[5])
    s123, m123 = fa(s12b, c13a, c13b)

    s14a, c14a = fa(p14[0], p14[1], p14[2])
    if len(p14) == 6:
        s14b, c14b = fa(p14[3], p14[4], p14[5])
        s14_sum = s14a + s14b
    else:
        s14b, c14b = fa(s14a, p14[3], p14[4])
        s14_sum = s14b

    s15a, c15a = fa(p15[0], p15[1], p15[2])
    if len(p15) == 6:
        s15b, c15b = fa(p15[3], p15[4], p15[5])
    else:
        s15b, c15b = p15[3] ^ p15[4], p15[3] & p15[4]

    # Exact base3 (using 3 cin slots c12a, c12b, m123):
    # Note: S_base = S_int + c12a + c12b + m123!
    # At t = 0: S_base[0] = 0 -> base3[0] = 0!
    base3 = 3 * (S_int + c12a + c12b + m123)
    # Wait: check base3[half] (t = 0):
    # At t=0: z(1)=0, z(2..B)=1 -> pairs with i=1 have z1^zj = 1 -> eq=0; pairs with i>=2 have eq=1!
    # So base3[half] is non-zero; subtract const `base3_off` (exact constant!).
    # In exact half-P units (*2):
    #   2*h_quad = 6*S_int + 3*S_12 + 1.5*S_13 + 0.75*S_14 + 0.375*S_15
    #            = 2*base3 + 3*s123 + 1.5*(s13a + s13b + c14a + c14b) + 0.75*(s14_sum + c15a + c15b) + 0.375*s15_sum
    # Compress N4 = s13a + s13b + c14a + c14b = 2*(u1 + u1b) + u0b (2 ANDs!)
    # Compress s123 + u1 + u1b = 2*v2 + v1 (1 AND!) -> 3*(2*v2 + v1) = 6*v2 + 3*v1!
    #   So 2*base3 + 6*v2 = 2*(base3 + 3*v2)  [EXACTLY +3*v2 in P-units!!]
    # Remaining half-P terms: `3*v1 + 1.5*u0b + 0.75*(s14_sum + c15a + c15b) + sgn*m5_ex`!
    u0, u1 = fa(s13a, s13b, c14a)
    u0b, u1b = u0 ^ c14b, u0 & c14b
    v1, v2 = fa(s123, u1, u1b)

    # Also compress `s14_sum + c15a + c15b` (3 or 4 bits -> 1 or 2 ANDs -> carry w1 weight 1.5 half-P!):
    if len(p14) == 5:  # L=7: s14b + c15a + c15b = 3 bits -> ONLY 1 FA!!
        r0_15, w1_15 = fa(s14b, c15a, c15b)
    else:              # L=6: s14a + s14b + c15a + c15b = 4 bits -> 1 FA + 1 HA (or 1 FA on s14a,s14b,c15a -> w1_15)
        r0a, w1a = fa(s14a, s14b, c15a)
        r0_15, w1b = r0a ^ c15b, r0a & c15b
        w1_15 = w1a + w1b  # in 0..2

    # Combine u0b + w1_15 (both weight 1.5 half-P!)!
    # For L=7: u0b + w1_15 = 2*(u0b & w1_15) + (u0b ^ w1_15) (1 AND!)
    #   -> 1.5*(2*(u0b&w1_15) + (u0b^w1_15)) = 3*(u0b&w1_15) + 1.5*(u0b^w1_15)!
    #   -> add (u0b&w1_15) with v1 -> `v1_2 = v1 ^ (u0b&w1_15)`, `v2_extra = v1 & (u0b&w1_15)` (weight +3 P!!)!
    # Notice: NO 3*Q_rem MULTIPLIER AT ALL!!
    # Check exact integer formula:
    #   tail10_halfP (NO s15, NO s14_sum):  base3 + 3*v2 + ((3*v1 + 2*u0b + sgn*m5 + b) >> 1) - off!
    #   tail12_s15_halfP (WITH c15a,c15b,s14_sum -> ONLY +2 ANDs!!):
    #     base3 + 3*v2 + ((3*v1 + (3*(u0b + w1_15) >> 1) + r0_15 + sgn*m5 + b) >> 1) - off!
    #   Exact s15+m5ex reference:
    q16_s15 = 48 * S_int + 24 * S_eq[12] + 12 * S_eq[13] + 6 * S_eq[14] + 3 * S_eq[15]
    q16_s15 -= int(q16_s15[half])
    q16_s14 = 48 * S_int + 24 * S_eq[12] + 12 * S_eq[13] + 6 * S_eq[14]
    q16_s14 -= int(q16_s14[half])

    top5 = mag >> (B - 6)
    m5_ex = np.minimum(17, np.rint(20.0 * (((np.arange(32) + 0.5) / 32.0)**3)).astype(np.int64))[top5]
    m5_s = sgn * m5_ex

    # Build properly shifted curves with h[0] == 0 and h[idx_top] <= 1528!
    c_dict = {}
    # 1. Exact s15+m5ex
    c_dict["s15_m5ex"] = (q16_s15 + 8 * m5_s + 6) >> 4
    # 2. Exact s14+m5ex
    c_dict["s14_m5ex"] = (q16_s14 + 8 * m5_s + 10) >> 4
    # 3. ULTRA-CHEAP `tail10_halfP` (ONLY 10 tail ANDs, ZERO s15, ZERO 3*Q_rem!!):
    #    base3 + 3*v2 + ((3*v1 + 2*u0b + m5_s + b) >> 1) - off
    raw10 = base3 + 3 * v2 + ((3 * v1 + 2 * u0b + m5_s + 1) >> 1)
    c_dict["tail10_hP"] = raw10 - int(raw10[half])
    # 4. ULTRA-CHEAP `tail12_s15_hP` (11-12 tail ANDs, WITH c15a,c15b,s14_sum, ZERO 3*Q_rem!!):
    #    exact half-P: `3*v1 + 1.5*(u0b + w1_15) + 0.75*r0_15 + m5_s`
    #    in quarter-P (*2 of half-P): `6*v1 + 3*(u0b + w1_15) + 2*r0_15 + 2*m5_s` >> 2!
    #    EVEN SIMPLER in half-P (`>> 1` ONLY!!): `3*v1 + 2*(u0b + w1_15) + r0_15?` No, 1.5*(u0b+w1_15):
    #    For L=7: u0b+w1_15 in {0,1,2} -> `3*(u0b&w1_15) + 2*(u0b^w1_15)` (err <= 0.25 P)!
    if L == 7:
        uw_and = u0b & w1_15; uw_xor = u0b ^ w1_15
        raw12 = base3 + 3 * v2 + ((3 * v1 + 3 * uw_and + 2 * uw_xor + r0_15 + m5_s + 0) >> 1)
    else:
        raw12 = base3 + 3 * v2 + ((6 * v1 + 3 * (u0b + w1_15) + 2 * r0_15 + 2 * m5_s + 2) >> 2)
    c_dict["tail12_s15"] = raw12 - int(raw12[half])

    # Check exact values at top bin & span!
    p_mid = (t.astype(float) + 0.5) / float(1 << (B + 6))
    ex_p = (2.0**26) * (0.375 * p_mid**2 + 0.3125 * p_mid**3)
    idx_top = (260615 >> L) + half
    reach = (t >= -(half)) & (t <= (260615 >> L))
    print(f"\n=== L = {L} (B = {B}) ULTRA-CHEAP CURVE DIAGNOSTICS ===", flush=True)
    for nm, hp in c_dict.items():
        # Adjust constant if h[idx_top] == 1529 by testing b-1!
        if int(hp[idx_top]) > 1528:
            hp = hp - (int(hp[idx_top]) - 1528)
            c_dict[nm] = hp
        d = (hp - ex_p)[reach]
        print(f"  {nm:12s}: span={d.max()-d.min():4.2f} std={d.std():.3f} min={hp.min():+2d} h[0]={hp[half]} h[top]={hp[idx_top]}", flush=True)
    return c_dict


def main():
    t0 = time.time()
    target, tol = ps.load_ref()
    x = np.arange(1, ps.MAX_X + 1, dtype=np.int64)
    off = ps.offset(x)
    k, n, q, d, delta = ps.norm_root_m7(x)
    code_k = np.array([0, 1, 2], dtype=np.int64)[np.maximum(0, k - 7)]
    D5, _ = pd.div1_lin_tuned(q, delta, 18, 5, "dm1", "1ms")

    c7 = make_tail_curves(7)
    c6 = make_tail_curves(6)

    winners = []
    for mu2, fcost in [(17, 487.0), (18, 489.0)]:
        P_raw, _ = pd.div2_lin_tuned(q, D5, 19, 18, 1, "mux", "1ms", mu2)
        P = P_raw ^ code_k
        print(f"\n=== 3.13M R33 SCREEN: F5_dm1 + D2_m{mu2} ({fcost:.1f} T) ===", flush=True)
        for L, cd in [(7, c7), (6, c6)]:
            half = 1 << (19 - L - 1); T = P >> L
            for nm, hp in cd.items():
                H = P + hp[T + half]
                if int(H.max()) > 262143 or int(H.min()) < -262144 or int(np.sum((H ^ P) < 0)) > 0:
                    print(f"  OVF  L={L} {nm:12s} Hmax={H.max()} sign={int(np.sum((H^P)<0))}", flush=True)
                    continue
                U = (H << 1) | (T & 1)
                y0, _ = ps.skip_main(q, U); w0 = pairroute.observable(y0, k)
                y1, _ = ps.skip_main(q, U ^ 1); w1 = pairroute.observable(y1, k)
                e0 = ((w0.astype(np.uint64) << 28) + (off.astype(np.uint64) << 61) - target).view(np.int64)
                e1 = ((w1.astype(np.uint64) << 28) + (off.astype(np.uint64) << 61) - target).view(np.int64)
                med = int(np.median(e0))
                wb = np.where(np.abs(e1 - med) < np.abs(e0 - med), w1, w0)
                mr, ch, _ = ps.solve_lp_exact(wb, off, target, tol, 33)
                print(f"  {'WIN!' if mr>45e6 else ('PASS' if mr>0 else 'fail')} L={L} {nm:12s} | R33={mr/1e6:+6.1f}M ({ch:5.1f}T) | F+Ph={fcost+ch:6.1f}T", flush=True)
                if mr > 45e6:
                    winners.append((L, nm, mu2, fcost, P, hp, mr))

    # Run REAL physical r160 tap optimization on TOP 3 winners!
    print("\n=== REAL PHYSICAL r160 0-T CNOT TAP OPTIMIZATION ON TOP WINNERS ===", flush=True)
    # Sort by fcost + approx phase, pick best L=7 and best L=6!
    seen_l = set()
    for L, nm, mu2, fcost, P, hp, mr in sorted(winners, key=lambda r: (r[0], -r[6])):
        key = (L, nm, mu2)
        if (L, mu2) in seen_l:
            continue
        seen_l.add((L, mu2))
        half = 1 << (19 - L - 1); T = P >> L
        hv = hp[T + half]
        u_even = 2 * (P + hv)
        C_val = ((P & ((1 << L) - 1)) + hv) >> L
        init_par = (T ^ C_val) & 1
        print(f"\n--- PHYSICAL r160: L={L} {nm} [F5_dm1+D2_m{mu2} {fcost:.1f}T] (relaxed={mr/1e6:+.1f}M) ---", flush=True)
        res = taps_lin.optimize_r160_taps(k, q, u_even, init_par, target, tol, fmask=3, drop_bit0=False, rounds=4, seed=2026, cap_r=170)
        if res:
            print(f"  >>> PHYSICAL WINNER L={L} {nm} D2_m{mu2}: PHYS_M={res['margin']:,} ({res['charge']:.3f} T) | F+Ph={fcost+res['charge']:.3f} T <<<", flush=True)

    print(f"\nDone in {time.time()-t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
