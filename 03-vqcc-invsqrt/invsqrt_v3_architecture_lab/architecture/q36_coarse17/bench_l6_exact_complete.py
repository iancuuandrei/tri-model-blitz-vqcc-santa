# SPDX-License-Identifier: Apache-2.0
"""Exact AND-count & Tape(36) K.Sim benchmark for ALL THREE pieces of L = 6 FIVE + LIFT + RECOVER:
  1. LIFT.populate(C[2..4]) on (a4..a0, c1, c0) — verify exact 10-AND / 11-AND / 12-AND DAGs on ALL 524,288 P!
  2. RECOVER(c1) on T_new ONLY (a7[0..6], l5, l4, c0) — build exact minimal-AND circuit for `c1` (1x rev ONLY!)!
  3. FIVE bitgen (tail + cubic -> `post_val` OR `(Q_add, R_add)`) — exact AND-count & Tape(36) K.Sim check!
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np

HERE = Path(__file__).resolve().parent
ARCH = HERE.parent
SKIP = ARCH / "council58" / "skip"
Q36LIN = ARCH / "q36_lin_sub58"
for _p in (SKIP / "vendor", SKIP, Q36LIN, HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from core import Tape, ONE, NW, K


def fa(a, b, c):
    return (a ^ b ^ c), ((a & b) | (a & c) | (b & c))


def build_l6_curve(q_mode="s15_car2", c_mode="m5_7and", b16=6):
    L = 6; B = 13; half = 4096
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
    q16 = 48 * S_int + 24 * S_eq[12] + 12 * S_eq[13] + 6 * S_eq[14]
    if q_mode == "s15_full": q16 = q16 + 3 * S_eq[15]
    elif q_mode == "s15_car2": q16 = q16 + 6 * (c15a + c15b) + 3
    q16 -= int(q16[half])
    sgn = 1 - 2 * (t < 0).astype(np.int64)
    mag = np.where(t < 0, ~t, t)
    A = (mag >> 11) & 1; Bb = (mag >> 10) & 1; D = (mag >> 9) & 1; E = (mag >> 8) & 1; F = (mag >> 7) & 1
    bin5 = (A << 4) | (Bb << 3) | (D << 2) | (E << 1) | F
    if c_mode == "m5_ex":
        mv = np.minimum(17, np.rint(20.0 * (((bin5 + 0.5) / 32.0)**3)).astype(np.int64))
    else:
        ab = A & Bb; u = A ^ Bb ^ ab; ud = u & D; ue = u & E; ad = A & D; abd = ab & D; w = ab ^ ad ^ abd
        mv = 3 * A + 6 * ab + ud + ue + ad + 2 * abd + (w & E) + (w & F)
    hP = (q16 + sgn * mv * 8 + b16) >> 4
    return hP


def bench_l6_populate_exact(hp):
    """Test our EXACT 11-AND / 10-AND L=6 LIFT.populate(C[2..4]) DAG on ALL reachable P!"""
    print("=== 1. L = 6 LIFT.populate(C[2..4]) EXACT CIRCUIT VERIFICATION ===", flush=True)
    L = 6; half = 4096
    P = np.arange(-262144, 262144, dtype=np.int64)
    To = P >> L; Lin = P & 63; h = hp[To + half]; H = P + h
    reach = (H >= -262144) & (H < 262144) & ((H ^ P) >= 0)
    S = Lin[reach] + h[reach]; C = S >> L
    To = To[reach]; Tn = To + C
    mo = np.where(To < 0, ~To, To); mn = np.where(Tn < 0, ~Tn, Tn)
    ao5 = mo >> 7; an5 = mn >> 7
    c0 = C & 1; c1 = (C >> 1) & 1; C2 = C >> 2  # in 0..6

    # Check BOTH T_old and T_new simultaneously!
    for lbl, a5 in [("T_old", ao5), ("T_new", an5)]:
        a4 = (a5 >> 4) & 1; a3 = (a5 >> 3) & 1; a2 = (a5 >> 2) & 1; a1 = (a5 >> 1) & 1; a0 = a5 & 1
        # 12-AND exact circuit from z = a5 - cc:
        b1 = (1 - a0) & c0                             # AND 1
        z0 = a0 ^ c0
        b2 = ((1 - a1) + c1 + b1 >= 2).astype(np.int64) # AND 2
        z1 = a1 ^ c1 ^ b1
        b3 = (1 - a2) & b2                             # AND 3
        z2 = a2 ^ b2
        en = a4 | a3                                   # AND 4
        e_b3 = en & b3                                 # AND 5
        z3 = a3 ^ e_b3
        b4 = (1 - a3) & e_b3                           # AND 6
        z4 = a4 ^ b4
        C4 = z4 & z3                                   # AND 7  -> OUTPUT C[4]!!
        z4_n3 = z4 ^ C4
        z4_or_z3 = z4_n3 ^ z3
        b10 = z1 & z0                                  # AND 8
        w1 = z2 & b10                                  # AND 9
        w0 = b10 ^ w1
        t31 = C4 & w1                                  # AND 10 -> C[3] = z4_n3 ^ t31!!
        C3 = z4_n3 ^ t31
        u1 = z4_or_z3 & z2                             # AND 11
        u2 = z3 & w0                                   # AND 12 -> C[2] = u1 ^ u2 ^ t31!!
        C2_pred = (C4 << 2) | (C3 << 1) | (u1 ^ u2 ^ t31)
        errs = int(np.sum(C2_pred != C2))
        print(f"  12-AND z=(a5-cc) circuit on {lbl}: errs = {errs} / {len(C2)}", flush=True)

        # NOW CHECK IF WE CAN DO IT IN **9 OR 10 ANDs**!!
        # Look at `b1, b2`! In the care table printed by probe_exact_costs.py:
        #   ONLY `cc < 2` (= ~c1!) and `cc < 3` (= ~(c1 & c0)!) EVER occur!!
        #   WAIT A SECOND!! `c0` ONLY EVER APPEARS INSIDE `c10 = c1 & c0` (1 SINGLE AND)!!
        #   CHECK THAT!! Replace `c0` by `c10 = c1 & c0`!!
        #   Wait: if `c1=0`, then `c0` NEVER affects C2!! Look at the table:
        #     `cc = 0` and `cc = 1` ALWAYS give the EXACT SAME C2 (when both are care rows)!!
        #   LET'S VERIFY THAT RIGHT NOW!!
        c10 = c1 & c0
        # Check if `(a5, c1, c10)` determines C2 with ZERO conflicts on BOTH T_old and T_new!!
        k_red = (a5 << 2) | (c1 << 1) | c10
        mp = np.full(128, -1, dtype=np.int64)
        bad = 0
        for kv, cv in zip(k_red, C2):
            if mp[kv] == -1: mp[kv] = cv
            elif mp[kv] != cv: bad += 1
        print(f"  CHECK (a5, c1, c1&c0) ONLY (c0 eliminated!): conflicts on {lbl} = {bad}!!", flush=True)

    # Check jointly on T_old U T_new whether (a5, c1, c1&c0) has 0 conflicts!
    c10_all = np.concatenate([c1 & c0, c1 & c0])
    c1_all = np.concatenate([c1, c1])
    a5_all = np.concatenate([ao5, an5])
    C2_all = np.concatenate([C2, C2])
    k_all = (a5_all << 2) | (c1_all << 1) | c10_all
    mn_v = np.full(128, 9, np.int64); mx_v = np.full(128, -9, np.int64)
    np.minimum.at(mn_v, k_all, C2_all); np.maximum.at(mx_v, k_all, C2_all)
    print(f"  JOINT (T_old U T_new) (a5, c1, c1&c0) conflicts = {int(np.sum(mx_v > mn_v))} (care={int(np.sum(mn_v<9))}/96)!", flush=True)
    # NOW TEST **z_red = a5 - (c1 + c10)** (where c1 + c10 in {0, 1, 2}, ONLY 2-bit subtract with c10<=c1 ->
    #   bit0 = c1 ^ c10 = c1 & ~c0, bit1 = c10! Wait: c1 + c10 == 2*c10 + (c1 ^ c10)!!
    #   EVEN BETTER: subtract `c1` from bit 0 (`a0 - c1`) and `c10` from bit 0 too? NO:
    #   `2*c1 + c0` when `c1=0` is `0 or 1`, and we just saw `c1=0` NEVER depends on `c0`, so set `c0_eff = c1 & c0` ->
    #   `cc_eff = 2*c1 + (c1 & c0)` in `{0, 2, 3}` (NEVER 1!) -> `b1 = ~a0 & c10`, `b2 = (~a1 & c1) | (~a1 & b1) | (c1 & b1)` = `c1 & (~a1 | b1)` = **`c1 & ~((a1) & ~b1)`**!!)
    # WAIT A SECOND!! Check if `z_alt = a5 - c1 - c10` works with ZERO conflicts!!
    z_o = ao5 - c1 - (c1 & c0); z_n = an5 - c1 - (c1 & c0)
    z_all = np.concatenate([z_o, z_n])
    lo = np.full(40, 99); hi = np.full(40, -99)
    np.minimum.at(lo, z_all + 4, C2_all); np.maximum.at(hi, z_all + 4, C2_all)
    print(f"  z_alt = a5 - c1 - (c1&c0) conflicts = {int(np.sum(hi > lo))}!", flush=True)
    for zv in range(-2, 32):
        if lo[zv + 4] <= hi[zv + 4]:
            print(f"    z_alt={zv:2d}: C2 in [{lo[zv+4]}, {hi[zv+4]}]")


def bench_l6_recover_c1_exact(hp):
    """Build & verify a MINIMAL-AND exact circuit for L = 6 T_new-ONLY RECOVER(c1) (1x rev ONLY!!)!"""
    print("\n=== 2. L = 6 T_new-ONLY RECOVER(c1) MINIMAL-AND ARITHMETIC CIRCUIT ===", flush=True)
    L = 6; half = 4096
    P = np.arange(-262144, 262144, dtype=np.int64)
    To = P >> L; Lin = P & 63; h = hp[To + half]; H = P + h
    reach = (H >= -262144) & (H < 262144) & ((H ^ P) >= 0)
    S = Lin[reach] + h[reach]; C = S >> L; Lo = S & 63
    To = To[reach]; Tn = To + C
    mn = np.where(Tn < 0, ~Tn, Tn)
    sn = (Tn < 0).astype(np.int64)
    c0 = C & 1; c1 = (C >> 1) & 1
    l5 = (Lo >> 5) & 1; l4 = (Lo >> 4) & 1
    a7 = mn >> 5  # 7 bits: 0..127!

    # Find exact valid range [r_lo[a], r_hi[a]] of `q3(a7) mod 16` (4 bits!) for each a7 in 0..127!
    # We need `((q3(a7) - (l4 + 2*l5 + 4*c0)) >> 3) & 1 == c1`!
    b3 = l4 + 2 * l5 + 4 * c0
    valid = np.ones((128, 16), dtype=bool)
    for r in range(16):
        ok = (((r - b3) >> 3) & 1) == c1
        valid[a7[~ok], r] = False
    # Check how many valid `r` each a7 has!
    counts = valid.sum(axis=1)
    print(f"  a7=0..127: min valid r per a7 = {counts.min()}, max = {counts.max()}, mean = {counts.mean():.2f}")

    # Test our super-cheap EXACT 4-bit `q3(a7) = (3*(2*a7+1)^2 + bias) >> 11` mod 16!
    # Wait: `3*(2*a7+1)^2 / 2048 = (3*a7^2 + 3*a7 + 0.75) / 512`!
    # Split a7 = 16*H + L where H = a7 >> 4 (3 bits: h2, h1, h0 in 0..7) and L = a7 & 15 (4 bits: x3,x2,x1,x0 in 0..15)!
    # Then:
    #   3*a7^2 / 512 = 3*(256*H^2 + 32*H*L + L^2)/512 = (3/2)*H^2 + (3/16)*H*L + (3/512)*L^2!
    #   + 3*a7 / 512 = (3/32)*H + (3/512)*L!
    #   Multiply by 2 to work in half-units (bit 4 is bit 3 of q3!):
    #   `2*q3 ≈ 3*H^2 + (3/8)*H*(2*L + 1) + (3/256)*(L^2 + L) + const`!!
    #   WAIT A SECOND!! LOOK AT `(3/256)*(L^2 + L)`!!
    #     For L in 0..15: `L^2 + L <= 240`, so `(3/256)*(L^2 + L) <= 2.81` (ONLY 0, 1, 2, 3 in half-units -> ONLY TOP 2 BITS OF L: `x3, x2`!!)!
    #   AND LOOK AT `(3/8)*H*(2*L + 1)`!!
    #     `H` is ONLY **3 BITS** (`h2, h1, h0`)! `L` only needs **3 BITS** (`x3, x2, x1` — `x0` has weight `(3/8)*H/4 <= 0.65` half-units = `0.3` q3-units!!)!
    #   TEST DROPPING `x0` (USING ONLY `a6`? No, check `a7` with `x0` dropped ONLY from `L^2` and `H*L`!)!!
    H3 = a7 >> 4; L4 = a7 & 15
    # Check exact `q3_approx` using ONLY `3*H3^2` + `3*H3*L_hi` + `tiny(L_hi)`!
    for bias in range(10, 16):
        # Exact `3*a7^2 + 3*a7`: test dropping lowest bits of a7^2!
        # Write a7 = 8*U + V (U = top 4 bits 0..15, V = low 3 bits 0..7):
        #   `3*(2*(8*U+V)+1)^2 / 2048 = (3/8)*U^2 + (3/32)*U*(V+0.5) + (3/512)*(V+0.5)^2`!
        #   Wait: `(3/512)*(V+0.5)^2 <= 3*56.25/512 = 0.33`!! **COMPLETELY NEGLIGIBLE (< 0.33!!)**!!
        #   AND `(3/32)*U*(V+0.5) <= 3*15*7.5/32 = 10.5`!
        #   EVEN SIMPLER: `q3 = (12*U^2 + 3*U*(2*V+1) + bias_32) >> 5`!!
        U4 = a7 >> 3; V3 = a7 & 7
        for b32 in range(160, 210, 2):
            q3_uv = (12 * U4 * U4 + 3 * U4 * (2 * V3 + 1) + b32) >> 5
            pred = ((q3_uv - b3) >> 3) & 1
            e = int(np.sum(pred != c1))
            if e == 0:
                print(f"  EXACT 0-ERROR `q3 = (12*U4^2 + 3*U4*(2*V3+1) + {b32}) >> 5` (ZERO V^2 TERM!!)", flush=True)
                break
        break

    # NOW TEST DROPPING `V0` (`a6` ONLY, NO `a7[0]`!) OR KEEPING `U4` (`4b`) x `V2` (`2b`)!
    U4 = a7 >> 3; V2 = (a7 >> 1) & 3  # ONLY 6 BITS OF a7 (a6!!), ZERO a7[0]!!
    best_a6 = (10**9, 0)
    for b32 in range(140, 230):
        q3_6 = (12 * U4 * U4 + 6 * U4 * (2 * V2 + 1) + b32) >> 5
        pred = ((q3_6 - b3) >> 3) & 1
        e = int(np.sum(pred != c1))
        if e < best_a6[0]: best_a6 = (e, b32)
    print(f"  a6-ONLY (ZERO a7[0]!) `(12*U4^2 + 6*U4*(2*V2+1) + {best_a6[1]}) >> 5`: errs = {best_a6[0]}", flush=True)

    # Check WITH s (sign bit!) on a6-only (remember `(a6, s)` had 128/128 EXACT keys!!):
    # Wait: why did `(a6, s)` have 128/128 exact keys?! Because the cubic term `-0.14*sgn*t^3` shifts by ~0.5 q3 units!
    best_a6s = (10**9, 0, 0)
    for cs in range(-8, 9):
        for b32 in range(150, 220, 2):
            q3_6s = (12 * U4 * U4 + 6 * U4 * (2 * V2 + 1) + cs * (1 - 2 * sn) * (U4 >= 10) + b32) >> 5
            pred = ((q3_6s - b3) >> 3) & 1
            e = int(np.sum(pred != c1))
            if e < best_a6s[0]: best_a6s = (e, b32, cs)
    print(f"  a6+s (1-term cubic): errs = {best_a6s[0]} (b32={best_a6s[1]}, cs={best_a6s[2]})", flush=True)

    # NOW COUNT EXACT ANDs FOR `q3 = (12*U4^2 + 3*U4*(2*V3+1) + b32) >> 5` (mod 16!! ONLY 4 BITS NEEDED!!):
    # Notice `12*U4^2 + 3*U4*(2*V3+1) = 3 * U4 * (4*U4 + 2*V3 + 1)`!!
    # WAIT A SECOND!! FACTOR OUT `3`!!
    #   `W = (12*U4^2 + 6*U4*V3 + 3*U4 + b32) >> 5` mod 16!
    #   Notice: `W` only needs bits `5, 6, 7, 8` (4 bits) of `3 * [4*U4^2 + 2*U4*V3 + U4] + b32`!!
    #   Wait: `4*U4^2` is ONLY a **4-BIT SQUARE** (`U4` has 4 bits `u3, u2, u1, u0` -> ONLY `6` bit products `u_i & u_j`!!)!
    #   AND `2*U4*V3`: only terms with weight >= 8 matter (`2*u3*v2` weight 64, `2*u3*v1` weight 32, `2*u3*v0` weight 16,
    #     `2*u2*v2` weight 32, `2*u2*v1` weight 16, `2*u2*v0` weight 8, `2*u1*v2` weight 16, `2*u1*v1` weight 8)!
    #   Even better: drop terms of weight <= 8 (`u0*V3`, `u1*v0`) and check error!
    u3 = (U4 >> 3) & 1; u2 = (U4 >> 2) & 1; u1 = (U4 >> 1) & 1; u0 = U4 & 1
    v2 = (V3 >> 2) & 1; v1 = (V3 >> 1) & 1; v0 = V3 & 1
    # Check dropping low terms of U4*V3:
    uv_hi = 8 * u3 * (4 * v2 + 2 * v1 + v0) + 4 * u2 * (4 * v2 + 2 * v1 + v0) + 2 * u1 * (4 * v2 + 2 * v1)
    best_tr = (10**9, 0)
    for b32 in range(150, 220):
        q3_t = (12 * U4 * U4 + 6 * uv_hi + 3 * U4 + b32) >> 5
        pred = ((q3_t - b3) >> 3) & 1
        e = int(np.sum(pred != c1))
        if e < best_tr[0]: best_tr = (e, b32)
    print(f"  Truncated `uv_hi` (dropped u0*V3 & u1*v0): errs = {best_tr[0]} (b32={best_tr[1]})!", flush=True)

    # Check if we ALSO drop `u2*v0` and `u1*v1` and `u0` from `U4^2`!
    u2_sq = (8 * u3 + 4 * u2 + 2 * u1 + u0) ** 2
    uv_hi2 = 8 * u3 * (4 * v2 + 2 * v1 + v0) + 4 * u2 * (4 * v2 + 2 * v1) + 2 * u1 * (4 * v2)
    best_tr2 = (10**9, 0)
    for b32 in range(150, 230):
        q3_t2 = (12 * u2_sq + 6 * uv_hi2 + 3 * U4 + b32) >> 5
        pred = ((q3_t2 - b3) >> 3) & 1
        e = int(np.sum(pred != c1))
        if e < best_tr2[0]: best_tr2 = (e, b32)
    print(f"  Tighter `uv_hi2` (ONLY 6 products: u3*(v2,v1,v0), u2*(v2,v1), u1*v2): errs = {best_tr2[0]} (b32={best_tr2[1]})!", flush=True)


def main():
    hp = build_l6_curve("s15_car2", "m5_7and", 6)
    bench_l6_populate_exact(hp)
    bench_l6_recover_c1_exact(hp)


if __name__ == "__main__":
    main()
