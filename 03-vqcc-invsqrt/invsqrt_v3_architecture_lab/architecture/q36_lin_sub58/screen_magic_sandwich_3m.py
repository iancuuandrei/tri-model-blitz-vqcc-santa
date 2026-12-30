# SPDX-License-Identifier: Apache-2.0
"""Test the ultra-clean 4-AND exact cubic identity:
    sgn * C_mag(A, B, D, E) + 8 = 8*(~z1) + 4*((A&B)^z1) + 2*((A&D)^z1) + ((A&E)^z1) + ((A|(B&D))^z1)
combined with our exact Mod-3x Sandwich hardware formulas (`S13_fast`, `S14_fast`, `S14_exact`, `S15_fast`)
on ALL 3,133,452 inputs across our cheapest verified frontends (`472.0 - 489.5 T`)!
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
    main_m, MAX_X, offset, check_skip_dropin_invariants,
)
from screen_sandwich_3m import div1_f5_dm1
from screen_l6_l7_3m import eval_both_parity


def fa(a, b, c):
    return (a ^ b ^ c), ((a & b) | (a & c) | (b & c))


def build_magic_sandwich(L, s_mode, const_shift=0, cubic_v="4and"):
    """Exact hardware integer Mod-3x Sandwich:
        h_P(T) = 3 * S_base(T) + rem(T) + C_cubic(T) + const_shift
    ZERO floating-point fitting — pure exact Boolean gates!
    """
    B = 19 - L
    half = 1 << (B - 1)
    t = np.arange(-half, half, dtype=np.int64)
    def z(i): return (t < 0).astype(np.int64) if i == 1 else (~t >> (B - i)) & 1

    # 1. Exact 4-row S_int (25 pairs with s <= 11; at t=0, S_int = 166; at t=2047, S_int = 677!)
    S_int = np.zeros_like(t)
    for i in range(1, B + 1):
        for j in range(i + 1, B + 1):
            s = i + j
            if s <= 11:
                S_int += (1 - (z(i) ^ z(j))) << (11 - s)
    # Subtract S_int(t=0) = 166 inside S_int (in hardware, this is just adding a constant mod 2^w into A!)
    # Wait: S_int(t=0) = 166, so 3*S_int(t=0) = 498! Let's subtract constant base so hP(0) ~ 0!

    p12 = [1 - (z(i) ^ z(12 - i)) for i in range(1, 6)]                  # 5 pairs (weight 1/2 in S)
    p13 = [1 - (z(i) ^ z(13 - i)) for i in range(1, 7)]                  # 6 pairs (weight 1/4 in S)
    p14 = [1 - (z(i) ^ z(14 - i)) for i in range(1, 7) if 14 - i <= B]   # 5 (B=12) or 6 (B=13) pairs (weight 1/8 in S)
    p15 = [1 - (z(i) ^ z(15 - i)) for i in range(1, 8) if 15 - i <= B]   # 5 (B=12) or 6 (B=13) pairs (weight 1/16 in S)

    s1, c1 = fa(p12[0], p12[1], p12[2])
    r12, c2 = fa(s1, p12[3], p12[4])
    s3, c3 = fa(p13[0], p13[1], p13[2])
    s4, c4 = fa(p13[3], p13[4], p13[5])
    r_half, c_int = fa(r12, c3, c4)
    S_base = S_int + c1 + c2 + c_int

    if s_mode == "S13_fast":
        # 5 MAJs total! rem = r_half + s3 + s4 (3 single bits!)
        quad_raw = 3 * S_base + r_half + s3 + s4
        base_0 = int(quad_raw[half])
    elif s_mode == "S13_2r":
        # 5 MAJs + 1 AND? r_half has weight 1.5, s3+s4 weight 0.75 each -> 2*r_half + (s3|s4) or round!
        # Wait: exact round(1.5*r_half + 0.75*(s3+s4)) = r_half + s3 + s4 + (r_half & ~(s3|s4)) ... wait:
        # r=0: (0,0)->0, (0,1)->1, (0,2)->2; r=1: (1,0)->2, (1,1)->2, (1,2)->3 => r_half + s3 + s4 + (r_half & ~s3 & ~s4)!
        # Actually compare with S13_fast: only differs at (1,0) by +1 (2 vs 1, both 0.5 P from 1.5!).
        quad_raw = 3 * S_base + ((6 * r_half + 3 * (s3 + s4) + 2) >> 2)
        base_0 = int(quad_raw[half])
    elif s_mode == "S14_fast":
        # +2 MAJs on p14 -> c5, c6 (weight 3/4 P each), +1 MAJ(s3, s4, c5) -> (u0, u1), +1 AND(r_half, u1) -> c_ex!
        # Wait: 3*c_ex + r2 + u0 + c6!
        # Even simpler: DON'T even compute c_ex as 3*c_ex — notice we only need (3/2)*(r_half + u1) + (3/4)*(u0 + c6)!
        # Wait: `r_half + u1` in {0,1,2} -> `3*(r_half & u1) + (r_half ^ u1)` adds `c_ex = r_half & u1` (weight 3 -> inside S or as +3)!
        if len(p14) == 5:
            s5, c5 = fa(p14[0], p14[1], p14[2])
            _, c6 = fa(s5, p14[3], p14[4])
        else:
            _, c5 = fa(p14[0], p14[1], p14[2])
            _, c6 = fa(p14[3], p14[4], p14[5])
        u0, u1 = fa(s3, s4, c5)
        r2 = r_half ^ u1
        c_ex = r_half & u1
        quad_raw = 3 * (S_base + c_ex) + r2 + u0 + c6
        base_0 = int(quad_raw[half])
    elif s_mode == "S14_exact":
        s_all = np.zeros_like(t)
        for i in range(1, B + 1):
            for j in range(i + 1, B + 1):
                if i + j <= 14:
                    s_all += (1 - (z(i) ^ z(j))) << (14 - i - j)
        quad_raw = (3 * s_all + 4) >> 3
        base_0 = int(quad_raw[half])
    elif s_mode == "S15_exact":
        s_all = np.zeros_like(t)
        for i in range(1, B + 1):
            for j in range(i + 1, B + 1):
                if i + j <= 15:
                    s_all += (1 - (z(i) ^ z(j))) << (15 - i - j)
        quad_raw = (3 * s_all + 8) >> 4
        base_0 = int(quad_raw[half])
    else:
        raise ValueError(s_mode)

    # 2. Exact 4-AND Cubic: C_mag = 4*(A&B) + 2*(A&D) + (A&E) + (A | (B&D))!
    z1 = (t < 0).astype(np.int64)
    mag = np.where(t < 0, ~t, t)
    A = (mag >> (B - 2)) & 1
    Bb = (mag >> (B - 3)) & 1
    D = (mag >> (B - 4)) & 1
    E = (mag >> (B - 5)) & 1
    if cubic_v == "4and":
        # Signed C_mag in [-8, +8]: sgn * C_mag = 8*(1-z1) + 4*((A&B)^z1) + 2*((A&D)^z1) + ((A&E)^z1) + ((A|(B&D))^z1) - 8!
        c_signed = (
            8 * (1 - z1)
            + 4 * ((A & Bb) ^ z1)
            + 2 * ((A & D) ^ z1)
            + ((A & E) ^ z1)
            + ((A | (Bb & D)) ^ z1)
            - 8
        )
    elif cubic_v == "4and_neg9":
        # Same + subtract 1 at negative top bin (z1 & A & B & D & E) -> [-9, +8]!
        c_signed = (
            8 * (1 - z1)
            + 4 * ((A & Bb) ^ z1)
            + 2 * ((A & D) ^ z1)
            + ((A & E) ^ z1)
            + ((A | (Bb & D)) ^ z1)
            - 8
            - (z1 & A & Bb & D & E)
        )
    elif cubic_v == "3and":
        # Even cheaper 3-AND cubic (no E!): 4*(A&B) + 2*(A&D) + (A|(B&D)) -> [0, 7]
        c_signed = (
            7 * (1 - z1)  # wait: sum of 4+2+1 = 7 -> 8*(1-z1) - (1-z1)
            + 4 * ((A & Bb) ^ z1)
            + 2 * ((A & D) ^ z1)
            + ((A | (Bb & D)) ^ z1)
            - 7
        )
    else:
        raise ValueError(cubic_v)

    hP = (quad_raw - base_0) + c_signed + const_shift

    # Compute exact error on reachable range [-half, 260615 >> L]
    t_max = 260615 >> L
    sl = slice(0, t_max + half + 1)
    a_r = ((t[sl] + 0.5) * (1 << L)) / (2.0 ** 25)
    ex_u = 1.0 + 1.5 * (a_r ** 2) * (2.0 ** 25) + 1.25 * (a_r ** 3) * (2.0 ** 25)
    e = np.minimum(np.abs(2.0 * hP[sl] - ex_u), np.abs(2.0 * hP[sl] + 1.0 - ex_u))
    return hP, float(e.max()), float(np.sqrt(np.mean(e ** 2)))


def main():
    t0 = time.time()
    print("=== EXACT 4-AND MAGIC SANDWICH CURVE DIAGNOSTICS (0 LP FITTING!) ===", flush=True)
    for L in (7, 6):
        B = 19 - L; half = 1 << (B - 1); idx_top = (260615 >> L) + half
        for sm in ("S13_fast", "S14_fast", "S14_exact", "S15_exact"):
            for cv in ("4and", "3and"):
                for cs in (-2, -1, 0):
                    hP, mx, rms = build_magic_sandwich(L, sm, const_shift=cs, cubic_v=cv)
                    if int(hP[idx_top]) <= 1528:
                        print(f"  L={L} {sm:9s}+{cv:4s} sh={cs:+2d}: hP=[{hP.min():+3d},{hP.max():4d}] hP[top]={hP[idx_top]:4d} | max={mx:.2f}U rms={rms:.2f}U", flush=True)

    target, tol = load_reference()
    x = np.arange(1, MAX_X + 1, dtype=np.int64)
    off_arr = offset(x).astype(np.uint64) << 61
    k, q, dl = norm_root_m7_full(x)
    code = np.array([0, 1, 2], dtype=np.int64)[np.maximum(0, k - 7)]
    rand_idx = np.random.default_rng(12345).integers(256, MAX_X, 2500)

    D_1 = div1_f5_dm1(q, dl, "1ms")
    D_s = div1_f5_dm1(q, dl, "s")
    frontends = [
        ("F5_1ms + D2_dm1@C6",   D_1,  0, 472.0),
        ("F5_s   + D2_dm1@C6",   D_s,  0, 472.0),
        ("F5_1ms + D2_mux16@C6", D_1, 16, 485.5),
        ("F5_1ms + D2_mux17@C6", D_1, 17, 487.5),
        ("F5_1ms + D2_mux18@C6", D_1, 18, 489.5),
    ]

    results = []
    for fnm, D, d2m, fc in frontends:
        _, P0, w2 = div2_m7_from_D19(q, D, F2=1, mux_upto=d2m)
        assert not w2
        P = P0 ^ code
        print(f"\n=== {fnm} (DIV1+DIV2 = {fc:.1f} T) ===", flush=True)
        for L in (7, 6):
            B = 19 - L; half = 1 << (B - 1)
            for sm in ("S13_fast", "S14_fast", "S14_exact", "S15_exact"):
                for cv in ("4and",):
                    # Test best non-overflowing const_shift (usually -1 or 0!)
                    for cs in (-2, -1, 0, +1):
                        hP, mx, rms = build_magic_sandwich(L, sm, const_shift=cs, cubic_v=cv)
                        hv = hP[(P >> L) + half]
                        u0 = 2 * (P + hv)
                        if int((u0 ^ 1).max()) >= 524288 or int(u0.min()) < -524288:
                            continue
                        C_val = ((P & ((1 << L) - 1)) + hv) >> L
                        y0, _, wb0 = main_m(q, u0, 7, 3)
                        y1, _, wb1 = main_m(q, u0 ^ 1, 7, 3)
                        if wb0 or wb1:
                            continue
                        m33, c33, wx33 = eval_both_parity(y0, y1, k, off_arr, target, tol, rand_idx, 33)
                        m32, c32, wx32 = eval_both_parity(y0, y1, k, off_arr, target, tol, rand_idx, 32) if m33 > 110_000_000 else (-1, 999.0, -1)
                        bph = min(c33, c32); rt = "32r" if c32 < c33 else "33r"
                        bud58k = 1611.1111 - (740.25 + fc + bph)
                        tag = "WIN!" if m33 > 0 else "FAIL"
                        if m33 > -5_000_000 or cs == -1:
                            print(
                                f"  {tag} L={L} {sm:9s}+{cv} sh={cs:+2d} C=[{int(C_val.min()):2d},{int(C_val.max()):2d}] "
                                f"max={mx:.2f}U | R33={m33/1e6:+6.1f}M({c33:6.2f}T,wx={wx33:7d}) | "
                                f"D12+Ph={fc+bph:6.2f}T | BUD58k={bud58k:+6.2f}T [{rt}]",
                                flush=True,
                            )
                        results.append(dict(
                            front=fnm, f_cost=fc, L=L, s_mode=sm, cubic_v=cv, cs=cs,
                            C=[int(C_val.min()), int(C_val.max())], max_u=round(mx, 3),
                            m33=int(m33), ch33=round(c33, 4), wx33=int(wx33),
                            m32=int(m32), ch32=round(c32, 4), wx32=int(wx32),
                            d12_plus_ph=round(fc + bph, 4), bud58k=round(bud58k, 2),
                        ))

    (HERE / "screen_magic_sandwich_results.json").write_text(json.dumps(results, indent=2) + "\n")
    print(f"\nDone in {time.time()-t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
