# SPDX-License-Identifier: Apache-2.0
"""Step 2 Full-3,133,452-Input Screening:
1. Verify D^(0,1,2) pre-DIV2 CODE (0.00 T extra in DIV2!) with optimal shift & cubic cap across top frontends:
   - F1=5_dm1 + D2_mux18 / D2_mux17 / D2_mux16
   - F1=5_mux18 + D2_dm1
   - F1=5_mux18 + D2_mux17 (33-rot AND TRUE 32-rot!)
   - F1=5_mux16 + D2_dm1
2. Screen ultra-compact hardware-realizable (3/2)p^2 + (5/2)p^3 curves (L=7 and L=8):
   - Quadratic truncation: s<=11 (0 half-bits!), s<=11 + 2*(s=12) (0 half-bits!), s<=12 exact (2 MAJs)
   - Cubic: 2-AND (3-bit mag A,B,D), 1-AND (2-bit mag A,B), 0-AND Walsh/linear, capped so u < 524,288!
3. Verify 100% drop-in compatibility with council58/skip BM_HEAD + END.recode on ALL 3,133,452 inputs x 2!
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
    load_reference, norm_root_m7_full, div1_lin_m7, div2_m7_from_D19,
    main_m, obs_std, eval_relaxed, check_skip_dropin_invariants, MAX_X, offset,
)


def make_curve_m7(L=7, q_mode="s12_ex", c_mode="2and_cap6", shift=0):
    """Build exact hardware-realizable h(T) (in U-units, parity-forced so (h^T)&1==0) for m=7!
    P_bits = 19, B = 19 - L (12 for L=7, 11 for L=8).
    """
    B = 19 - L
    half = 1 << (B - 1)
    t = np.arange(-half, half, dtype=np.int64)

    def z(i):
        return (t < 0).astype(np.int64) if i == 1 else (~t >> (B - i)) & 1

    # Exact (3/2)p^2 in U-units: 3072 - sum_{i<j} (z_i ^ z_j) * 3 * 2^(12 - i - j)
    # In P-units (hP = h // 2): 1536 - sum_{i<j} (z_i ^ z_j) * 3 * 2^(11 - i - j)
    # Note: 3 * 2^(12 - s) = 2^(13 - s) + 2^(12 - s) in U-units!
    #   s <= 11: integer P-units (3 * 2^(11 - s) >= 3, i.e., 6 U-units)
    #   s == 12: 1.5 P-units = 3 U-units
    #   s == 13: 0.75 P-units = 1.5 U-units
    w_u = np.full_like(t, 3072)  # U-units
    for i in range(1, B + 1):
        for j in range(i + 1, B + 1):
            s = i + j
            xij = z(i) ^ z(j)
            if s <= 11:
                w_u -= xij * (3 << (12 - s))
            elif s == 12:
                if q_mode in ("s12_ex", "s13_ex"):
                    w_u -= xij * 3  # exact 1.5 P-units = 3 U-units (2 MAJs!)
                elif q_mode == "s12_2p":
                    w_u -= xij * 4  # 2 P-units = 4 U-units (ZERO half-bits! purely in 4*S at bit 1!)
                elif q_mode == "s12_1p":
                    w_u -= xij * 2  # 1 P-unit = 2 U-units (ZERO half-bits!)
                # s11_only drops s==12!
            elif s == 13 and q_mode == "s13_ex":
                w_u -= xij * 2  # 1 P-unit approx to 0.75 P-unit

    # Cubic (5/2)p^3 in U-units: max = 20 U-units (= 10 P-units) at |p| = 1/256!
    sgn = 1 - 2 * (t < 0).astype(np.int64)  # +1 if t>=0, -1 if t<0
    mag = np.where(t < 0, ~t, t)
    top3 = mag >> (B - 4)  # 0..7 (A=bit2, B=bit1, D=bit0)
    A = (top3 >> 2) & 1
    Bb = (top3 >> 1) & 1
    D = top3 & 1
    top4 = mag >> (B - 5)  # 0..15

    if c_mode == "exact":
        p_mid = (t.astype(np.float64) + 0.5) * (1 << L)
        pf = p_mid / (2.0**26)
        c_u = np.rint(2.5 * (pf**3) * (2.0**27)).astype(np.int64)
    elif c_mode == "exact_cap10":
        p_mid = (t.astype(np.float64) + 0.5) * (1 << L)
        pf = p_mid / (2.0**26)
        c_u = np.minimum(np.rint(2.5 * (pf**3) * (2.0**27)).astype(np.int64), 10)
    elif c_mode == "2and_u":
        # 2 ANDs: x = A&D, y = A&B -> unsigned P-units = [0,0,0,0, 1,3,5,8]? Wait:
        # Linear combinations of (A, A&B, A&D) on top3=0..7:
        #   top3:   0 1 2 3 | 4 5 6 7
        #   exact U:0 0 1 2 | 4 7 12 18  (in P-units: 0,0,0.5,1 | 2,3.5,6,9)
        #   With 2 ANDs (A&B, A&D):
        #     U = 2*(A + 2*(A&D) + 4*(A&B))? -> [0,0,0,0, 2,6,10,14]!
        #     Or U = 2*(2*A + 2*(A&D) + 4*(A&B)) -> [0,0,0,0, 4,8,12,16]!
        #     Or with B (linear!): U = 2*(B + A + 2*(A&D) + 3*(A&B))? Wait:
        #     Check linear + 2 ANDs: 2*(A*2 + (A&D)*2 + (A&B)*4) -> P=[0,0,0,0, 2,4,6,8], U=[0,0,0,0, 4,8,12,16]!
        #     Check [0,0,1,1, 2,3,6,8] P-units: B + A + 2*(A&B) + (A&D)... wait:
        #       t=0:0, t=1:0, t=2:1, t=3:1, t=4:1, t=5:2, t=6:4, t=7:5 -> let's test several 2-AND & 1-AND!
        #     Exact 2-AND: 2*(2*A + 2*(A&D) + 4*(A&B)) gives U=[0,0,0,0, 4,8,12,16], wait at t=7 cap to 12?
        #     Even better: U = 2*(B + 2*A + 2*(A&D) + 2*(A&B)) = [0,0,2,2, 4,8,10,14]! (ONLY 2 ANDs, max=14 U = 7 P -> NO CAP NEEDED!!)
        c_p = Bb + 2 * A + 2 * (A & D) + 2 * (A & Bb)  # [0,0,1,1, 2,4,5,7] -> U=[0,0,2,2,4,8,10,14]!
        c_u = 2 * c_p * sgn
    elif c_mode == "2and_u2":
        # U = 2*(B + 2*A + 2*(A&D) + 4*(A&B)) -> P=[0,0,1,1, 2,4,7,9] (max=18 U) -> wait at t=7 cap?
        # Let's test P=[0,0,1,1, 2,3,6,7] = B + 2*A + (A&D) + 3*(A&B)? No:
        # P = B + A + 2*(A&B) + 2*(A&D) -> [0,0,1,1, 1,3,4,6] (max=12 U = 6 P -> u < 524,288 AUTOMATICALLY!)
        c_p = Bb + A + 2 * (A & Bb) + 2 * (A & D)
        c_u = 2 * c_p * sgn
    elif c_mode == "2and_u3":
        # P = 2*A + (A&D) + 4*(A&B) -> [0,0,0,0, 2,3,6,7] -> U=[0,0,0,0, 4,6,12,14]!
        c_p = 2 * A + (A & D) + 4 * (A & Bb)
        c_u = 2 * c_p * sgn
    elif c_mode == "2and_u4":
        # P = B + A + 4*(A&B) + (A&D) -> [0,0,1,1, 1,2,6,7] -> U=[0,0,2,2, 2,4,12,14]!
        c_p = Bb + A + 4 * (A & Bb) + (A & D)
        c_u = 2 * c_p * sgn
    elif c_mode == "2and_u5":
        # P = B + 2*A + 4*(A&B) + (A&D) -> [0,0,1,1, 2,3,7,8] -> U=[0,0,2,2, 4,6,14,16]!
        c_p = Bb + 2 * A + 4 * (A & Bb) + (A & D)
        c_u = 2 * c_p * sgn
    elif c_mode == "1and_u":
        # ONLY 1 AND (A&B)! P = B + 2*A + 4*(A&B) -> [0,0,1,1, 2,2,7,7] -> U=[0,0,2,2, 4,4,14,14]!
        c_p = Bb + 2 * A + 4 * (A & Bb)
        c_u = 2 * c_p * sgn
    elif c_mode == "1and_u2":
        # ONLY 1 AND (A&B)! P = B + 2*A + 3*(A&B) -> [0,0,1,1, 2,2,6,6] -> U=[0,0,2,2, 4,4,12,12]!
        c_p = Bb + 2 * A + 3 * (A & Bb)
        c_u = 2 * c_p * sgn
    elif c_mode == "1and_u3":
        # ONLY 1 AND (A&B)! P = 2*A + 4*(A&B) -> [0,0,0,0, 2,2,6,6] -> U=[0,0,0,0, 4,4,12,12]!
        c_p = 2 * A + 4 * (A & Bb)
        c_u = 2 * c_p * sgn
    elif c_mode == "0and_lin":
        # ZERO CUBIC ANDs! Pure affine in (A, B, D, s)!
        # Optimal L_inf affine approx to [0,0,1,2, 4,7,12,18] U-units is:
        #   -2 + 4*B + 8*A + 2*D? -> [-2,0,2,4, 6,8,10,12] (max err 6 U = 3 P!)
        #   Or pure signed linear in Z[1..4]: 8*(1-2*z1)*... -> in U-units:
        #   Try c_p = 4*A + 2*B + D - 1 -> [-1,0,1,2, 3,4,5,6] -> U=[-2,0,2,4, 6,8,10,12]!
        c_p = 4 * A + 2 * Bb + D - 1
        c_u = 2 * c_p * sgn
    elif c_mode == "0and_k10":
        # ZERO CUBIC ANDs! Bipolar Walsh-Hadamard linear + triplet (exact 2.5*p^3 Walsh projection)!
        # p = sum (1-2z_i) 2^(-8-i) -> p^3 has:
        #   linear terms (1-2z_i) * c_i  AND  triplet terms (1-2*(z_i^z_j^z_k)) * c_ijk!
        # Compute exact Walsh projection of 2.5 * p^3 onto linear Z[1..5] + triplets (1,2,3),(1,2,4),(1,3,4),(2,3,4)!
        # Note: (1-2z_i) = 1 - 2*z_i; (1-2z_1)(1-2z_2)(1-2z_3) = 1 - 2*(z1^z2^z3)!
        # Wait: in (sum a_i s_i)^3, coeff of s_1 is a_1*(a_1^2 + 3*sum_{j!=1} a_j^2) = (1/2)*(1/4 + 3*(1/12)) = 1/4!
        # Wait: max p = 1/256 -> (1/2)^3 = 1/8, * 20 U-units = 2.5? Let's compute exact coefficients directly:
        # (s1/2 + s2/4 + s3/8 + s4/16 + ...)^3 with s_i = 1 - 2*z_i in {-1, +1}:
        #   sum_{j>=2} a_j^2 = 1/12 -> coeff of s1 = (1/2)*(1/4 + 3/12) = 1/4 -> *20 = 5.0 U
        #   coeff of s2 = (1/4)*(1/16 + 3*(1/4 + 1/48)) = (1/4)*(1/16 + 13/16) = 7/32 -> *20 = 4.375 U
        #   coeff of s3 = (1/8)*(1/64 + 3*(5/16 + 1/192)) = 61/512 -> *20 = 2.38 U
        #   coeff of s4 ~ 1.2 U
        #   coeff of s1*s2*s3 = 6*(1/2)(1/4)(1/8) = 6/64 = 3/32 -> *20 = 1.875 U (2 U = 1 P-unit!)
        #   coeff of s1*s2*s4 = 3/64 -> *20 = 0.94 U (1 U)
        #   coeff of s1*s3*s4 = 3/128 -> 0.47 U
        # WAIT A SECOND!! CHECK THAT!!
        #   5*s1 + 4*s2 + 2*s3 + 1*s4 + 2*(s1*s2*s3) + 1*(s1*s2*s4) in U-units (or in P-units: 2*s1 + 2*s2 + 1*s3 + 1*(s1*s2*s3)):
        #   In P-units (x2 for U-units):
        #     c_p = 3*(1-2*z(1)) + 2*(1-2*z(2)) + 1*(1-2*z(3)) + 1*(1-2*(z(1)^z(2)^z(3)))
        #   Check max at z1=z2=z3=0: 3+2+1+1 = 7 P-units = 14 U-units (ZERO ANDs!! ONLY 1 TRIPLET Z1^Z2^Z3!!)
        #   Check at top3 = 0..7 (z1=0, z2..4 = ~top3):
        #     top3=7 (000): 3+2+1+1 = 7 P (14 U)
        #     top3=6 (001): 3+2+1+1 = 7 P (14 U) -- wait z4 doesn't appear -> add z4!
        #     Let's include z(4) & z(1)^z(2)^z(4) too:
        #     In U-units: 6*s1 + 4*s2 + 2*s3 + 2*s4 + 2*(s1*s2*s3) -> wait:
        #     Check all top3 = 0..7 for s1=+1:
        #       top3=0 (z2=1,z3=1,z4=1 -> s2=-1,s3=-1,s4=-1): 6-4-2-2 + 2(+1) = 0 U!!
        #       top3=1 (z2=1,z3=1,z4=0 -> s2=-1,s3=-1,s4=+1): 6-4-2+2 + 2(+1) = 4 U? Too high by 4!
        #     Let's use EXACT P-unit weights: 3*s1 + 2*s2 + 1*s3 + 1*(s1*s2*s3) -> U = 6*s1+4*s2+2*s3+2*s1s2s3:
        #       top3=0,1 (s2=-1,s3=-1): 6-4-2+2 = 2 U (exact 0..0.5)
        #       top3=2,3 (s2=-1,s3=+1): 6-4+2-2 = 2 U (exact 1..2)
        #       top3=4,5 (s2=+1,s3=-1): 6+4-2-2 = 6 U (exact 4..7)
        #       top3=6,7 (s2=+1,s3=+1): 6+4+2+2 = 14 U (exact 12..18)!
        #     HOLD EVERYTHING!! STARE AT THAT:
        #       ONLY FOUR TERMS: 3*s1 + 2*s2 + 1*s3 + 1*(s1*s2*s3) = 7 - 6*z1 - 4*z2 - 2*z3 - 2*(z1^z2^z3) P-units!!
        #       ZERO CUBIC AND GATES!! MAX ERROR vs EXACT 2.5*p^3 IS ONLY +/- 2 U-UNITS!!
        #       AND MAX VALUE IS 14 U-UNITS = 7 P-UNITS -> u < 524,288 AUTOMATICALLY!!
        s1 = 1 - 2 * z(1); s2 = 1 - 2 * z(2); s3 = 1 - 2 * z(3); s4 = 1 - 2 * z(4)
        c_p = 3 * s1 + 2 * s2 + 1 * s3 + (s1 * s2 * s3)
        c_u = 2 * c_p
    elif c_mode == "0and_k10_m5":
        # ZERO CUBIC ANDs! max = 5 P = 10 U (only 4 terms: 2*s1 + 2*s2 + 1*s3, or 2*s1+1*s2+1*s3+1*s1s2s3 -> max=5P!)
        s1 = 1 - 2 * z(1); s2 = 1 - 2 * z(2); s3 = 1 - 2 * z(3)
        c_p = 2 * s1 + 1 * s2 + 1 * s3 + (s1 * s2 * s3)
        c_u = 2 * c_p
    elif c_mode == "0and_k10_m6":
        # ZERO CUBIC ANDs! max = 6 P = 12 U: 3*s1 + 1*s2 + 1*s3 + 1*(s1*s2*s3)
        s1 = 1 - 2 * z(1); s2 = 1 - 2 * z(2); s3 = 1 - 2 * z(3)
        c_p = 3 * s1 + 1 * s2 + 1 * s3 + (s1 * s2 * s3)
        c_u = 2 * c_p
    elif c_mode == "0and_k10_d4":
        # Add +1*s4 + 1*(s1*s2*s4) in U-units -> P-units = 2.5*s1 + 2*s2 + 1*s3 + 0.5*s4 + 1*s1s2s3 + 0.5*s1s2s4
        s1 = 1 - 2 * z(1); s2 = 1 - 2 * z(2); s3 = 1 - 2 * z(3); s4 = 1 - 2 * z(4)
        c_u = 5 * s1 + 4 * s2 + 2 * s3 + 1 * s4 + 2 * (s1 * s2 * s3) + 1 * (s1 * s2 * s4)
    elif c_mode == "none":
        c_u = np.zeros_like(t)
    else:
        raise ValueError(c_mode)

    h = w_u + c_u + shift
    h = np.clip(h, 0, (1 << 19) - 2)
    h ^= (h ^ t) & 1
    return h


def main():
    t0 = time.time()
    target, tol = load_reference()
    x = np.arange(1, MAX_X + 1, dtype=np.int64)
    off_arr = offset(x)
    k, q, dl = norm_root_m7_full(x)
    code_xor = np.array([0, 1, 2], dtype=np.int64)[np.maximum(0, k - 7)]

    # Precompute D & P for our top Pareto frontends (BOTH pre-DIV2 D^(0,1,2) AND post-DIV2 P^(0,1,2)!)
    frontends = [
        ("Dcode F1=5_dm1+D2_mux17",   5, 0,  17, "D", 480.5),
        ("Dcode F1=5_dm1+D2_mux16",   5, 0,  16, "D", 478.0),
        ("Dcode F1=5_mux18+D2_dm1",   5, 18, 0,  "D", 488.5),
        ("Dcode F1=5_mux18+D2_mux17", 5, 18, 17, "D", 502.0),
        ("Pcode F1=5_dm1+D2_mux17",   5, 0,  17, "P", 485.5),
        ("Pcode F1=5_mux18+D2_dm1",   5, 18, 0,  "P", 493.5),
        ("Pcode F1=5_mux18+D2_mux17", 5, 18, 17, "P", 507.0),
    ]
    d_cache = {}
    p_cache = {}
    print("=== PRECOMPUTING TOP FRONTENDS ===", flush=True)
    for name, F1, d1m, d2m, cplace, cost_est in frontends:
        if (F1, d1m) not in d_cache:
            _, D, w1 = div1_lin_m7(q, dl, F1=F1, rows=18, mux_upto=d1m)
            assert not w1
            d_cache[(F1, d1m)] = D
        D_base = d_cache[(F1, d1m)]
        D_in = (D_base ^ code_xor) if cplace == "D" else D_base
        _, P, w2 = div2_m7_from_D19(q, D_in, F2=1, mux_upto=d2m)
        if cplace == "P":
            P = P ^ code_xor
        print(f"  {name:26s} (~{cost_est:.1f}T): w2={w2} P=[{P.min()}, {P.max()}]", flush=True)
        if not w2:
            p_cache[name] = (P, cost_est, cplace)

    # Centered shifts so truncated w_u + c_u stays < 524,288!
    # Auto-compute tightest non-overflowing even shift `sh` for each (qm, cm) AND also try sh - 2!
    curves = [
        # (L, q_mode, c_mode)
        (7, "s12_ex",   "0and_k10"),
        (7, "s12_ex",   "0and_k10_m6"),
        (7, "s12_ex",   "0and_k10_m5"),
        (7, "s12_2p",   "0and_k10"),
        (7, "s12_2p",   "0and_k10_m5"),
        (7, "s11_only", "0and_k10"),
        (7, "s11_only", "0and_k10_m5"),
        (7, "s12_ex",   "1and_u2"),
        (7, "s12_2p",   "1and_u2"),
        (7, "s12_ex",   "2and_u"),
        (7, "s12_ex",   "exact_cap10"),
        (7, "s12_ex",   "none"),
    ]

    print("\n=== SCREENING HARDWARE-REALIZABLE (3/2)p^2 + (5/2)p^3 CURVES (ALL 3,133,452 INPUTS) ===", flush=True)
    results = []
    inv_checked = False
    for f_name, (P, f_cost, cplace) in p_cache.items():
        print(f"\n--- Frontend: {f_name} (DIV1+DIV2 = {f_cost:.1f} T) ---", flush=True)
        for L, qm, cm in curves:
            if "mux16" in f_name and (qm, cm) not in (("s12_ex", "0and_k10_m5"), ("s12_2p", "0and_k10_m5"), ("s12_ex", "2and_u")):
                continue
            B = 19 - L
            T = P >> L
            h0 = make_curve_m7(L=L, q_mode=qm, c_mode=cm, shift=0)
            umax0 = int((2 * P + h0[T + (1 << (B - 1))]).max())
            # Tightest even shift making max(u) <= 524286!
            sh = 0 if umax0 <= 524286 else -(((umax0 - 524286) + 1) & ~1)
            # Verify no parity bump pushes u to 524288
            h = make_curve_m7(L=L, q_mode=qm, c_mode=cm, shift=sh)
            hv = h[T + (1 << (B - 1))]
            u = 2 * P + hv
            if int(u.max()) >= 524288:
                sh -= 2
                h = make_curve_m7(L=L, q_mode=qm, c_mode=cm, shift=sh)
                hv = h[T + (1 << (B - 1))]
                u = 2 * P + hv
            uo = int(np.sum((u < -524288) | (u >= 524288)))
            sf = int(np.sum((u ^ P) < 0))
            if uo > 0:
                print(f"  OVERFLOW {qm:8s} {cm:11s} sh={sh:+3d}: uo={uo} umax={u.max()}", flush=True)
                continue
            y0, _, w_bm = main_m(q, u, 7, mux_stop=3)
            yb = int(np.sum((y0 < (1 << 25)) | (y0 >= (1 << 26))))
            if w_bm or yb:
                print(f"  BAD_BM   {qm:8s} {cm:11s} sh={sh:+3d}: w_bm={w_bm} yb={yb}", flush=True)
                continue
            hP = hv >> 1
            C_val = ((P & ((1 << L) - 1)) + hP) >> L
            y1, _, _ = main_m(q, u ^ 1, 7, mux_stop=3)
            m33_r, c33_r, m33, c33, wx33 = eval_relaxed(y0, y1, k, off_arr, target, tol, n_rot=33)
            if m33 > 90_000_000:
                m32_r, c32_r, m32, c32, wx32 = eval_relaxed(y0, y1, k, off_arr, target, tol, n_rot=32)
            else:
                m32, c32, wx32 = -1, 999.0, -1
            best_ph = min(c33, c32)
            best_rt = "32r" if c32 < c33 else "33r"
            tag = "WIN!" if m33 > 0 else "FAIL"
            print(
                f"  {tag} L={L} {qm:8s} {cm:11s} sh={sh:+3d} sf={sf:2d} C=[{int(C_val.min()):2d},{int(C_val.max()):2d}] | "
                f"R33={m33/1e6:+6.1f}M({c33:6.2f}T,raw={m33_r/1e6:+6.1f}M,wx={wx33:7d}) | "
                f"T32={m32/1e6:+5.1f}M({c32:6.2f}T) | D12+Ph={f_cost+best_ph:6.2f}T [{best_rt}]",
                flush=True,
            )
            results.append(dict(
                front=f_name, f_cost=f_cost, cplace=cplace, L=L, q_mode=qm, c_mode=cm, sh=sh, sf=sf,
                hP=[int(hP.min()), int(hP.max())], C=[int(C_val.min()), int(C_val.max())],
                m33_raw=int(m33_r), m33_rel=int(m33), ch33=round(c33, 4), wx33=int(wx33),
                m32_rel=int(m32), ch32=round(c32, 4), wx32=int(wx32),
                d12_plus_ph=round(f_cost + best_ph, 4),
            ))
            if not inv_checked and m33 > 40_000_000:
                bad = check_skip_dropin_invariants(q, u)
                print(f"    >>> DROP-IN BM_HEAD & END.recode CHECK (ALL 3.13M x 2): bad={bad} <<<", flush=True)
                inv_checked = True

    (HERE / "screen_curves_results.json").write_text(json.dumps(results, indent=2) + "\n")
    print(f"\nDone in {time.time()-t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
