# SPDX-License-Identifier: Apache-2.0
"""Exact 3,133,452-input screening of compact P-unit h_P(T) curves for Q36 m=7 DIV1_lin + DIV2.

Key design:
  - Output U_0 = 2 * (P + h_P(T)) [EVEN], U_1 = U_0 ^ 1 [ODD].
  - With h_P(2036) <= 1528, BOTH U_0 and U_1 stay strictly inside [-524288, 524287] (0 overflows!).
  - Average of {U_0, U_1} is 2*(P + h_P) + 0.5, matching ideal 2*(P + 0.5) + 1.5*p^2 + 1.25*p^3
    when h_P ≈ 0.25 + (3/4)*p^2*2^25 + (5/8)*p^3*2^25 (in P-units)!
  - Tests ALL 6 frontends (t5/t6 x D2_dm1/mux17/mux18) x compact 4S-S + (0-AND Walsh / 2-AND / 3-AND cubic)
    with BOTH 33 rotations and TRUE 32 rotations (w & ~1) via eval_relaxed (both parities U_0, U_1)!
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


def build_hP(q_mode, c_mode, bias_q=0, L=7):
    """Build exact P-unit correction h_P(T) (length 2^B) so U_0 = 2*(P + h_P), U_1 = U_0 ^ 1.
    Evaluated in QUARTER-P units (*4) so 1/4 P = 1 unit, then >> 2!
    Target in quarter-P units:
      4 * h_P_exact = 1 + 3*(p_mid/2^-8)^2 * 2048? Wait:
      In U-units: 1 + 1.5*a^2*2^25 + 1.25*a^3*2^25 (where a = P_mid / 2^25, |a| <= 2^-7).
      In P-units (= U/2): 0.5 + 0.75*a^2*2^25 + 0.625*a^3*2^25.
      Since E[U_0, U_1] = 2*(P + h_P) + 0.5, ideal h_P = 0.25 + 0.75*a^2*2^25 + 0.625*a^3*2^25!
      In QUARTER-P units (4 * h_P): 1 + 3*a^2*2^25 + 2.5*a^3*2^25!
      At |a| = 2^-7: quad = 3 * 2^-14 * 2^25 = 3 * 2^11 = 6144 quarter-P (= 1536 P = 3072 U)!
                     cubic = 2.5 * 2^-21 * 2^25 = 2.5 * 16 = 40 quarter-P (= 10 P = 20 U)!
    """
    B = 19 - L
    half = 1 << (B - 1)
    t = np.arange(-half, half, dtype=np.int64)

    def z(i):
        return (t < 0).astype(np.int64) if i == 1 else (~t >> (B - i)) & 1

    a_mid = (t + 0.5) * (1 << L) / (2.0**25)
    # Exact quadratic in quarter-P units: 6144 - sum_{i<j} (z_i^z_j) * 3 * 2^(12 - s) [wait: check!]
    # Check: at s=3 (i=1,j=2): 3 * 2^9 = 1536 quarter-P = 384 P = 768 U!
    # Check sum_{j=2..12} 3 * 2^(11-j) = 3 * (512 + ... + 0.5) = 3 * 1023.5 -> Wait!
    # Let's verify: (sum_{i=1}^B s_i 2^{-i})^2 = (1 - 2^-B)^2 / 3 ... wait:
    # (sum_{i=1}^B s_i 2^(B-i))^2 = sum 4^(B-i) + 2 sum_{i<j} s_i s_j 2^(2B - i - j)
    # Since s_i s_j = 1 - 2*(z_i ^ z_j):
    # (2*t + 1)^2 = (4^B - 1)/3 + 2 sum_{i<j} (1 - 2*(z_i^z_j)) 2^(2B - i - j)
    # Maximum (all z_i^z_j = 0): (2^B - 1)^2 -> 2 sum_{i<j} 2^(2B-i-j) = (2^B-1)^2 - (4^B-1)/3 = (2/3)(4^B) - 2*2^B + 4/3
    # Normalized by 4^B / 6144 (= 2^(2B) / (3 * 2^11)):
    # 6144 * ((2*t+1) / 2^B)^2 = 6144 - 3 * sum_{i<j} (z_i^z_j) * 2^(13 - i - j)  [EXACT!]
    # Wait: check s=3: 3 * 2^10 = 3072 quarter-P = 768 P = 1536 U!
    # CHECK! At t=0: z1=0, z2..12=1 -> x_{1,j}=1 -> sum_{j=2..12} 3*2^(12-j) = 3*(1024+512+...+1) = 3*2047 = 6141 -> 6144-6141=3!
    # YES! 4*S = 2^(15-s) quarter-P (= 2^(13-s) P-units!), -S = 2^(13-s) quarter-P (= 2^(11-s) P-units!)!
    # Wait: check s=3 in P-units: 2^10 - 2^8 = 1024 - 256 = 768 P-units!
    # At t=0: sum_{j=2..12} (2^(12-j) - 2^(10-j)) = (1024+512+...+1) - (256+128+...+0.25) = 2047 - 511.75 = 1535.25 -> 1536 - 1535.25 = 0.75 P!
    # YES!! So in quarter-P units:
    #   4*S term at s = i+j has weight 2^(15 - s)  (integer P-unit for s <= 13, half-P for s = 14, quarter-P for s = 15!)
    #   -S  term at s = i+j has weight 2^(13 - s)  (integer P-unit for s <= 11, half-P for s = 12, quarter-P for s = 13!)
    if q_mode == "exact_q":
        qp = np.rint(3.0 * (a_mid**2) * (2.0**25)).astype(np.int64)
    else:
        s4, s1 = {
            "4s13_s11": (13, 11),  # ZERO half-P, ZERO quarter-P!! Pure integer P-units!!
            "4s14_s11": (14, 11),  # Only s=14 (5 half-P bits)!
            "4s14_s12": (14, 12),  # s=14 (5 half-P) + s=12 (5 half-P) = 10 half-P bits, 0 quarter-P!
            "4s14_s13": (14, 13),  # 10 half-P + 5 quarter-P!
            "4s15_s13": (15, 13),  # 10 half-P + 10 quarter-P!
        }[q_mode]
        qp = np.full_like(t, 6144)
        for i in range(1, B + 1):
            for j in range(i + 1, B + 1):
                s = i + j
                xij = z(i) ^ z(j)
                if s <= s4:
                    qp -= xij << (15 - s)
                if s <= s1:
                    qp += xij << (13 - s)

    # Cubic in quarter-P units (max = 40 quarter-P = 10 P = 20 U)!
    sgn = 1 - 2 * (t < 0).astype(np.int64)
    mag = np.where(t < 0, ~t, t)
    A = (mag >> (B - 2)) & 1; Bb = (mag >> (B - 3)) & 1; D = (mag >> (B - 4)) & 1; E = (mag >> (B - 5)) & 1
    sv = [None] + [1 - 2 * z(i) for i in range(1, 7)]

    if c_mode == "exact_c":
        cp = np.rint(2.5 * (a_mid**3) * (2.0**25)).astype(np.int64)
    elif c_mode == "w0_10t":
        # 0-AND Walsh in quarter-P units (max 36 = 9 P, LP_inf = 0.49 P = 0.98 U!):
        cp = (10 * sv[1] + 9 * sv[2] + 5 * sv[3] + 2 * sv[4] + 1 * sv[5]
              + 4 * (sv[1]*sv[2]*sv[3]) + 2 * (sv[1]*sv[2]*sv[4])
              + 1 * (sv[1]*sv[3]*sv[4]) + 1 * (sv[2]*sv[3]*sv[4]) + 1 * (sv[1]*sv[2]*sv[5]))
    elif c_mode == "w0_6t":
        # 0-AND Walsh in HALF-P units (ONLY even quarter-P! 0 quarter-P bits! max 32 = 8 P!):
        cp = (10 * sv[1] + 8 * sv[2] + 4 * sv[3] + 2 * sv[4]
              + 4 * (sv[1]*sv[2]*sv[3]) + 2 * (sv[1]*sv[2]*sv[4]))
    elif c_mode == "w0_4t_int":
        # 0-AND Walsh in PURE INTEGER P-units (multiples of 4 quarter-P! 0 half-P bits!!):
        # 3*s1 + 2*s2 + 1*s3 + 1*s123 in P-units -> *4 in quarter-P: 12, 8, 4, 4 (max 28 = 7 P)
        # Better: 12*s1 + 8*s2 + 4*s3 + 4*s123 + 4*s124 (max 32 = 8 P)
        cp = 12 * sv[1] + 8 * sv[2] + 4 * sv[3] + 4 * (sv[1]*sv[2]*sv[3])
    elif c_mode == "2and_int":
        # ONLY 2 ANDs (A&B, A&D) in PURE INTEGER P-units!!
        # Values on (A,B,D)=0..7: [0,0,0,1, 2,3,5,8] -> 2*A + 1*D + 2*(A&B) + 2*(A&B&D)?
        # Pure 2-AND: 2*A + B + D + 2*(A&B) + 2*(A&D) -> [0,1,1,2, 2,5,5,8] (wait: check 0..7!)
        # With 2 ANDs ab=A&B, ad=A&D: 2*A + 1*Bb + 0*D + 3*ab + 2*ad -> [0,0,1,1, 2,4,6,8] (max err = 1.0 P)
        ab = A & Bb; ad = A & D
        cp = 4 * sgn * (2 * A + Bb + 3 * ab + 2 * ad)
    elif c_mode == "3and_int":
        # ONLY 3 ANDs (ab, ad, abd) in PURE INTEGER P-units (and +E):
        # On 4-bit (A,B,D,E)=0..15, exact 10*((k+0.5)/16)^3 = [0,0,0,0, 0.2,0.4,0.7,1.0, 1.5,2.1,2.9,3.8, 4.9,6.1,7.6,9.2]
        # 2*A + 1*D + 1*E + 3*ab + 1*ad + 1*abd -> on 0..15: [0,1,1,2, 0,1,1,2, 2,3,4,5, 5,6,8,9] (err at 4..7 is B=1 -> add Bb!)
        # Better: 2*A + 1*Bb + 1*E + 3*ab + 1*ad + 2*abd -> [0,1,0,1, 1,2,1,2, 2,3,3,4, 6,7,9,10] (wait: max err <= 0.8 P!)
        ab = A & Bb; ad = A & D; abd = ab & D
        cp = 4 * sgn * (2 * A + Bb + E + 3 * ab + ad + 2 * abd)
    elif c_mode == "2and_half":
        # 2 ANDs (ab, ad) in HALF-P units (weights in 0.5 P):
        # 4*A + 1*Bb + 1*D + 1*E + 5*ab + 4*ad -> in P: [0,.5,.5,1, .5,1,1,1.5, 2,2.5,4.5,5, 5,5.5,7.5,8]
        ab = A & Bb; ad = A & D
        cp = 2 * sgn * (4 * A + Bb + D + E + 5 * ab + 4 * ad)
    elif c_mode == "3and_half":
        # 3 ANDs (ab, ad, abd) in HALF-P units (max err <= 0.45 P = 0.90 U!!):
        # exact*2 on 0..15: [0,0,0,0, 0.4,0.8,1.4,2.1, 3.0,4.2,5.7,7.6, 9.7,12.2,15.1,18.4]
        # 3*A + 1*Bb + 1*D + 2*E + 6*ab + 3*ad + 2*abd -> [0,2,1,3, 1,3,2,4, 3,5,7,9, 10,12,16,18] (wait: 0..3 too high by 2*E)
        # Better: 4*A + 1*Bb + 1*D + 6*ab + 3*ad + 3*abd + 1*E? Wait:
        # 4*A + 1*Bb + 1*D + 6*ab + 2*ad + 3*abd -> [0,0,1,1, 1,1,2,2, 4,4,7,7, 11,11,17,17] (max err 1.4 half-P = 0.7 P)
        # With ab, ad, abd, abe (4 ANDs): 4*A + 1*Bb + 2*D + 4*ab + 1*ad + 3*abd + 3*abe (exact 4and_abde!)
        ab = A & Bb; ad = A & D; abd = ab & D; abe = ab & E
        cp = 2 * sgn * (4 * A + Bb + 2 * D + 4 * ab + ad + 3 * abd + 3 * abe)
    else:
        raise ValueError(c_mode)

    # Ideal quarter-P total = 1 + qp + cp + bias_q -> floor((total) / 4) = total >> 2!
    # Check max at t=2036 (P=260615): want hP <= 1528 so U_0 <= 524286, U_1 <= 524287!
    hP = (qp + cp + 2 + bias_q) >> 2
    # Check errors against exact: E[U_0, U_1] = 2*P + 2*hP + 0.5 vs ideal 2*P + 1 + 1.5*a^2*2^25 + 1.25*a^3*2^25
    ex_u = 1.0 + 1.5 * (a_mid**2) * (2.0**25) + 1.25 * (a_mid**3) * (2.0**25)
    err_u = (2.0 * hP + 0.5) - ex_u  # in U-units (exact midpoint error)!
    return hP, float(np.max(np.abs(err_u))), float(np.std(err_u))


def main():
    t0 = time.time()
    target, tol = load_reference()
    x = np.arange(1, MAX_X + 1, dtype=np.int64)
    off_arr = offset(x)
    k, q, dl = norm_root_m7_full(x)
    code = np.array([0, 1, 2], dtype=np.int64)[np.maximum(0, k - 7)]

    # First print approximation error summary for each curve!
    print("=== CURVE APPROXIMATION ERRORS (in U-units, tol(d=257) = +-4 U) ===", flush=True)
    curves = [
        ("exact_q",  "exact_c",    0),
        ("4s14_s12", "w0_10t",    +4),
        ("4s14_s12", "w0_6t",     +4),
        ("4s14_s12", "3and_int",  +4),
        ("4s14_s12", "2and_int",  +4),
        ("4s14_s12", "3and_half", +4),
        ("4s14_s11", "w0_10t",    +2),
        ("4s14_s11", "w0_6t",     +2),
        ("4s14_s11", "3and_int",  +2),
        ("4s14_s11", "3and_half", +2),
        ("4s13_s11", "w0_10t",    -2),
        ("4s13_s11", "w0_6t",     -2),
        ("4s13_s11", "w0_4t_int", -2),
        ("4s13_s11", "3and_int",  -2),
        ("4s13_s11", "2and_int",  -2),
        ("4s14_s13", "w0_10t",    +5),
        ("4s14_s13", "3and_half", +5),
    ]
    curve_data = []
    for qm, cm, bq in curves:
        # Auto-center bias_q to minimize max|err_u| while keeping hP[2036+2048] <= 1528!
        best = None
        for b_try in range(-16, 21):
            hP, mx, sd = build_hP(qm, cm, bias_q=b_try, L=7)
            if int(hP[2036 + 2048]) <= 1528:
                if best is None or mx < best[0]:
                    best = (mx, sd, b_try, hP)
        mx, sd, b_opt, hP = best
        print(f"  {qm:8s} + {cm:9s} bq={b_opt:+3d}: hP=[{hP.min():4d},{hP.max():4d}] hP(2036)={hP[2036+2048]:4d} | max|e|={mx:4.2f}U std={sd:4.2f}U", flush=True)
        curve_data.append((qm, cm, b_opt, hP, mx, sd))

    # Precompute frontends!
    D5, w5 = div1_tapered_m7(q, dl, f=5); assert w5 == 0
    D6, w6 = div1_tapered_m7(q, dl, f=6); assert w6 == 0
    frontends = [
        ("t5+D2_dm1@C6",   D5,  0, 475.5),
        ("t5+D2_mux17@C6", D5, 17, 488.5),
        ("t5+D2_mux18@C6", D5, 18, 490.5),
        ("t6+D2_dm1@C6",   D6,  0, 489.0),
        ("t6+D2_mux17@C6", D6, 17, 502.0),
        ("t6+D2_mux18@C6", D6, 18, 504.0),
    ]

    results = []
    inv_done = False
    for fnm, D, d2m, f_cost in frontends:
        _, P0, w2 = div2_m7_from_D19(q, D, F2=1, mux_upto=d2m)
        assert not w2
        P = P0 ^ code
        T = P >> 7
        print(f"\n=== {fnm} (DIV1+DIV2 = {f_cost:.1f} T) ===", flush=True)
        for qm, cm, b_opt, hP, mx_u, sd_u in curve_data:
            hv = hP[T + 2048]
            u0 = 2 * (P + hv)
            u1 = u0 ^ 1
            if int(u1.max()) >= 524288 or int(u0.min()) < -524288:
                print(f"  OVF {qm:8s}+{cm:9s}: u=[{u0.min()},{u1.max()}]", flush=True)
                continue
            C_val = ((P & 127) + hv) >> 7
            y0, _, wb0 = main_m(q, u0, 7, 3)
            y1, _, wb1 = main_m(q, u1, 7, 3)
            if wb0 or wb1 or int(y0.max()) >= (1<<26) or int(y1.max()) >= (1<<26):
                print(f"  BAD {qm:8s}+{cm:9s}: wb={wb0}/{wb1}", flush=True)
                continue
            m33r, c33r, m33, c33, wx33 = eval_relaxed(y0, y1, k, off_arr, target, tol, n_rot=33)
            if m33 > 80_000_000:
                m32r, c32r, m32, c32, wx32 = eval_relaxed(y0, y1, k, off_arr, target, tol, n_rot=32)
            else:
                m32, c32, wx32 = -1, 999.0, -1
            best_ph = min(c33, c32)
            best_rt = "32r" if c32 < c33 else "33r"
            tag = "WIN!" if m33 > 0 else "FAIL"
            print(
                f"  {tag} {qm:8s}+{cm:9s} bq={b_opt:+3d} C=[{int(C_val.min()):2d},{int(C_val.max()):2d}] | "
                f"R33={m33/1e6:+6.1f}M({c33:6.2f}T,raw={m33r/1e6:+6.1f}M,wx={wx33:7d}) | "
                f"T32={m32/1e6:+5.1f}M({c32:6.2f}T) | D12+Ph={f_cost+best_ph:6.2f}T [{best_rt}]",
                flush=True,
            )
            results.append(dict(
                front=fnm, f_cost=f_cost, qm=qm, cm=cm, bq=b_opt,
                max_u=round(mx_u, 3), std_u=round(sd_u, 3),
                C=[int(C_val.min()), int(C_val.max())],
                hP=[int(hv.min()), int(hv.max())],
                m33_raw=int(m33r), m33_rel=int(m33), ch33=round(c33, 4), wx33=int(wx33),
                m32_rel=int(m32), ch32=round(c32, 4), wx32=int(wx32),
                d12_plus_ph=round(f_cost + best_ph, 4),
            ))
            if not inv_done and m33 > 80_000_000:
                bad = check_skip_dropin_invariants(q, u0)
                print(f"    >>> DROP-IN BM_HEAD & END.recode INVARIANT CHECK (ALL 3.13M x 2): bad={bad} <<<", flush=True)
                inv_done = True

    (HERE / "screen_punits_results.json").write_text(json.dumps(results, indent=2) + "\n")
    print(f"\nDone in {time.time()-t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
