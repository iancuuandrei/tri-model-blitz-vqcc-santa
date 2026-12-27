"""design_h1_theorem41.py — 2-second exact verification of Theorem 41 (3-Level Disjoint A x B H1):
  X = M >> 5 = 512*A + 8*B_hi + B_lo  (A = M[17..14] on N[15..18], B_hi = M[13..8] on N[9..14], B_lo = M[7..5] on N[6..8])
  C6(A) = 3 * A  (6 bits: c5..c0, eliminates the factor of 3 completely!!)

  3 * X^2 / 65536 = 12*A^2 + (C6 * B_hi) / 8 + (C6 * B_lo) / 64 + 3*(B_hi + 0.5)^2 / 1024  (+ (-1)^s * cube(A))

  Level 0 (writes ONLY (c_6, N[0..5]), reads A=N[15..18], B_lo=N[6..8]):
    adds D_0(A, B_lo) = (C6 * B_lo) / 64  (0..5, 3 bits!)
  Level 1 (writes ONLY (c_9, N[0..8]), reads A=N[15..18], B_hi=N[9..14], absorbs c_6 at bit 6):
    adds D_1(A, B_hi) = (C6 * B_hi) / 8 + (3 * B_hi^2) / 1024  (0..366, 9 bits!)
  Level 2 (writes ONLY (c_12, N[0..11]), reads s, A=N[15..19], absorbs c_9 at bit 9):
    adds D_2(s, A) = 12*A^2 + (-1)^s * cube(A) + center_bias(A) - clamp(s, A)  (12 bits!)
  Level 3 (writes N[12..19], reads c_12):
    increments N[12..19] by c_12 (7 Tof!), HMR(c_12)!
"""
from __future__ import annotations

import time
import numpy as np
from synth_bool import _synth_shannon_esop


def eval_t41(P19: np.ndarray, mode: str = "exact", off: int = 0):
    s = (P19 < 0).astype(np.int64)
    M = np.where(s == 1, -P19 - 1, P19)
    A = (M >> 14) & 15       # 4 bits: N[15..18]
    B_hi = (M >> 8) & 63     # 6 bits: N[9..14]
    B_lo = (M >> 5) & 7      # 3 bits: N[6..8]
    C6 = 3 * A               # 6 bits: 0..45
    c = [(C6 >> i) & 1 for i in range(6)]
    b_lo = [(B_lo >> i) & 1 for i in range(3)]

    # Level 0: D_0(A, B_lo) in 0..5 (3 bits, strictly on N[0..5]!)
    if mode == "exact":
        D0 = (C6 * B_lo + 32) >> 6
        D1 = (C6 * B_hi + 4) >> 3
        B2 = (3 * ((2 * B_hi + 1) ** 2) + 2048) >> 12
        cube = np.rint(5.0 * ((8.0 * A + 4.0) ** 3) / float(1 << 19)).astype(np.int64)
        D2 = 12 * A * A + np.where(s == 0, cube, -cube) + off
    elif mode == "sf_c6":
        # Hardware-native signed-framed C6 bits (zero multiplier CCXs!!):
        # C6 = 31.5 + 16*(2c5-1) + 8*(2c4-1) + 4*(2c3-1) + 2*(2c2-1) + 1*(2c1-1) + 0.5*(2c0-1)
        # Wait: (C6 * B_hi) / 8:
        #   center = (31.5/8)*B_hi ≈ 4*B_hi - (B_hi>>4)  [ONLY 1 shift: +(B_hi << 2)!]
        #   c5: +- (B_hi << 1)     (8 Tof on N[1..8])
        #   c4: +- (B_hi << 0)     (9 Tof on N[0..8])
        #   c3: +- (B_hi >> 1)     (9 Tof on N[0..8])
        #   c2: +- (B_hi >> 2)     (9 Tof on N[0..8] — or 6 Tof on N[0..5]!)
        #   c1: +- (B_hi >> 3)     (6 Tof on N[0..5]!)
        #   c0: +- (B_hi >> 4)     (6 Tof on N[0..5]!)
        # CHECK EXACT TRUNCATION:
        # Wait: if we do UNSIGNED C6 bits c5..c0 vs SIGNED-FRAMED c5..c0:
        # In SIGNED-FRAMED, c5..c0 ONLY flips when A changes, and for fixed A,
        # each (2*c_k - 1)*(B_hi >> (4-k)) is MONOTONE in B_hi — wait: if c_k=0 (negative!) it DECREASES with B_hi!
        # Let's check BOTH unsigned and signed-framed!
        D0 = (C6 * B_lo + 32) >> 6
        D1 = (
            (B_hi << 2)
            + (2 * c[5] - 1) * (B_hi << 1)
            + (2 * c[4] - 1) * (B_hi)
            + (2 * c[3] - 1) * (B_hi >> 1)
            + (2 * c[2] - 1) * (B_hi >> 2)
            + (2 * c[1] - 1) * (B_hi >> 3)
            + (2 * c[0] - 1) * (B_hi >> 4)
        )
        # Compensate bias of floor(B_hi >> k) on average:
        B2 = (3 * ((2 * B_hi + 1) ** 2) + 2048) >> 12
        cube = np.rint(5.0 * ((8.0 * A + 4.0) ** 3) / float(1 << 19)).astype(np.int64)
        D2 = 12 * A * A + np.where(s == 0, cube, -cube) + off
    elif mode == "sf_c6_no_c0":
        D0 = (C6 * B_lo + 32) >> 6
        D1 = (
            (B_hi << 2)
            + (2 * c[5] - 1) * (B_hi << 1)
            + (2 * c[4] - 1) * (B_hi)
            + (2 * c[3] - 1) * (B_hi >> 1)
            + (2 * c[2] - 1) * (B_hi >> 2)
            + (2 * c[1] - 1) * (B_hi >> 3)
        )
        B2 = (3 * ((2 * B_hi + 1) ** 2) + 2048) >> 12
        cube = np.rint(5.0 * ((8.0 * A + 4.0) ** 3) / float(1 << 19)).astype(np.int64)
        D2 = 12 * A * A + np.where(s == 0, cube, -cube) + off
    elif mode == "sf_c6_exact_bias":
        # Remember: for ANY integer B_hi and bit c_k in {0, 1}:
        #   (B_hi >> s) has mean error -0.5*(1 - 2^-s).
        #   Even better: UNSIGNED sum_{k=0..5} c_k * (B_hi << k) >> 3 is ALWAYS NON-NEGATIVE AND MONOTONE!
        #   Check UNSIGNED (with 1-bit rounding +4 -> >>3, vs separate floor of each bit):
        #   Wait: in UNSIGNED: c5*(4*B_hi) + c4*(2*B_hi) + c3*(B_hi) + c2*(B_hi>>1) + c1*(B_hi>>2) + c0*(B_hi>>3)!
        #   Check: c5*(4*B_hi) + c4*(2*B_hi) + c3*(B_hi) are 100% EXACT (NO FLOORING AT ALL!!)!
        #   ONLY c2, c1, c0 have right shifts (>>1, >>2, >>3)!
        #   And (c2*(B_hi>>1) + c1*(B_hi>>2) + c0*(B_hi>>3)) <= 31 + 15 + 7 = 53 < 64!!
        #   AND IT ONLY CHANGES BY 0..+3 WHEN B_hi->B_hi+1 (Wait: at s==1, P increases -> B_hi DECREASES -> D1 drops by at most 3 if c2=c1=c0=1!)
        #   HOLD ON: For A in 0..15, C6 = 3*A: WHICH A HAVE c2=c1=c0=1 (3*A mod 8 == 7)?!
        #     A = 5 (3*5=15=001111) and A = 13 (3*13=39=100111)!!
        #   AND EVEN IF WE COMPUTE (r3 * B_hi + 4) >> 3 EXACTLY FOR r3 = C6 & 7 (ONLY 3 BITS!!):
        #     Then D1 = (C6>>3)*B_hi + ((C6&7)*B_hi + 4)>>3 IS 100% BIT-EXACT (C6*B_hi+4)>>3!!
        D0 = (C6 * B_lo + 32) >> 6
        D1 = (
            c[5] * (B_hi << 2)
            + c[4] * (B_hi << 1)
            + c[3] * B_hi
            + c[2] * (B_hi >> 1)
            + c[1] * (B_hi >> 2)
            + c[0] * (B_hi >> 3)
        )
        B2 = (3 * ((2 * B_hi + 1) ** 2) + 2048) >> 12
        cube = np.rint(5.0 * ((8.0 * A + 4.0) ** 3) / float(1 << 19)).astype(np.int64)
        D2 = 12 * A * A + np.where(s == 0, cube, -cube) + off
    elif mode == "sf_a4_exact":
        # EVEN BETTER!! Expand C6*B_hi/8 using SIGNED-FRAMED A (ONLY 4 BITS a3, a2, a1, a0!!):
        # Wait: A has ONLY 4 BITS, so C6 = 3*A ->
        #   c5, c4, c3 are 3 bits (Q3 = C6 >> 3 in 0..5!)
        #   (Q3 * B_hi) is EXACT (NO SHIFT!), with Q3 in {0,1,2,3,4,5} -> ONLY 3 BITS q2, q1, q0!!
        #   Signed-frame q2, q1, q0:
        #     Q3 = 3.5 + 2*(2*q2-1) + 1*(2*q1-1) + 0.5*(2*q0-1)
        #     Wait: 0.5*(2*q0-1)*B_hi has a 1/2! Keep q0 unsigned OR absorb 0.5*B_hi!
        #     Check: Q3 * B_hi = (3*B_hi + (B_hi>>1)) + (2*q2-1)*(2*B_hi) + (2*q1-1)*B_hi + (2*q0-1)*(B_hi>>1)?
        #     NO: EVEN SIMPLER! Q3 = 3 + 2*(2*q2-1) + (2*q1-1) + q0 (WAIT: check q2=1,q1=1,q0=1 -> 3+2+1+1=7; q2=0,q1=0,q0=0 -> 3-2-1+0=0! EXACT!)
        #     Wait: 3*B_hi + (2*q2-1)*2*B_hi + (2*q1-1)*B_hi + q0*B_hi:
        #     3*B_hi = (B_hi << 1) + B_hi!
        #   AND for R3 = C6 & 7 (3 bits: c2, c1, c0):
        #     (R3 * B_hi + 4) >> 3 is ONLY 0..55 (6 bits, fits in (c_6, N[0..5])!!)
        #   Let's also check B2 using ONLY top 4 bits of B_hi (B4 = B_hi >> 2, 0..15)!
        D0 = (C6 * B_lo + 32) >> 6
        D1 = (C6 * B_hi + 4) >> 3
        B4 = B_hi >> 2
        B2 = (3 * ((8 * B4 + 4) ** 2) + 2048) >> 12
        cube = np.rint(5.0 * ((8.0 * A + 4.0) ** 3) / float(1 << 19)).astype(np.int64)
        D2 = 12 * A * A + np.where(s == 0, cube, -cube) + off
    else:
        raise ValueError(mode)

    # Smooth clamp at s==0, A==15, B_hi==63 (or just s==0, A==15 & B_hi >= 62) to avoid N >= 2^19 wrap!
    D_tot = D0 + D1 + B2 + D2
    # Check raw max before clamp
    raw_N = 2 * P19 + D_tot
    return raw_N, D_tot, D0, D1 + B2, D2


def main():
    t0 = time.perf_counter()
    P_all = np.arange(-(1 << 18), 1 << 18, dtype=np.int64)
    reach = (P_all >= -261_650) & (P_all <= 260_650)
    Pf = (2 * P_all + 1).astype(np.float64)
    eps = -Pf / float(1 << 26)
    D_ex = float(1 << 27) * (0.375 * eps**2 - 0.3125 * eps**3 + (35.0 / 128.0) * eps**4)

    for mode in ("exact", "sf_c6", "sf_c6_no_c0", "sf_c6_exact_bias", "sf_a4_exact"):
        raw_N, D_tot, D0, D1, D2 = eval_t41(P_all, mode=mode)
        md_p = int(np.diff(raw_N[P_all >= 0]).min())
        md_m = int(np.diff(raw_N[P_all < 0]).min())
        coll = int(np.sum(reach)) - len(np.unique(raw_N[reach]))
        wr = int(np.count_nonzero((raw_N[reach] < -(1 << 19)) | (raw_N[reach] >= (1 << 19))))
        err = D_tot[reach].astype(np.float64) - D_ex[reach]
        print(
            f"T41 [{mode:16s}]: md(+/-)={md_p:+d}/{md_m:+d} coll={coll:4d} wr={wr:2d} | "
            f"D-D_ex=[{err.min():+5.2f},{err.max():+5.2f}] rms={np.sqrt(np.mean(err**2)):.3f} maxN={raw_N[reach].max()}"
        )

    # Check exact synth_bool AND counts for Level 0 (D0), B2(B4), D2(s, A)!
    print("\n--- Exact synth_bool AND counts for Theorem 41 tables ---")
    # 1. D2(s, A) = 12*A^2 + (-1)^s * cube(A)  (5 inputs -> 12 bits)
    idx5 = np.arange(32, dtype=np.int64)
    s5 = idx5 & 1; A5 = idx5 >> 1
    cube5 = np.rint(5.0 * ((8.0 * A5 + 4.0) ** 3) / float(1 << 19)).astype(np.int64)
    D2_u = 12 * A5 * A5 + np.where(s5 == 0, cube5, -cube5)
    X5 = np.stack([(idx5 >> i) & 1 for i in range(5)], axis=1)
    # Also separate 12*A^2 (4 inputs -> 10 bits, bit 0,1 == 0!) and cube(A) (4 inputs -> 5 bits, signed-framed by s!)
    A4 = np.arange(16, dtype=np.int64)
    X4 = np.stack([(A4 >> i) & 1 for i in range(4)], axis=1)
    F12_u = 12 * A4 * A4  # bits 2..11 (10 bits!)
    f12_ands = [len(_synth_shannon_esop(X4, (F12_u >> b) & 1).nodes) for b in range(2, 12)]
    c4_u = np.rint(5.0 * ((8.0 * A4 + 4.0) ** 3) / float(1 << 19)).astype(np.int64)
    c4_ands = [len(_synth_shannon_esop(X4, (c4_u >> b) & 1).nodes) for b in range(5)]
    B4_u = np.arange(16, dtype=np.int64)
    b2_u = (3 * ((8 * B4_u + 4) ** 2) + 2048) >> 12
    b2_ands = [len(_synth_shannon_esop(X4, (b2_u >> b) & 1).nodes) for b in range(4)]
    # Check D0(A_hi3, B_lo) = (3*(2*A3+1)*B_lo + 32) >> 6 (6 inputs -> 3 bits)
    idx6 = np.arange(64, dtype=np.int64)
    A3 = idx6 >> 3; Blo = idx6 & 7
    D0_u = (3 * (2 * A3 + 1) * Blo + 32) >> 6
    X6 = np.stack([(idx6 >> i) & 1 for i in range(6)], axis=1)
    d0_ands = [len(_synth_shannon_esop(X6, (D0_u >> b) & 1).nodes) for b in range(3)]
    print(f"  12*A^2 (4in, bits 2..11) ANDs: {f12_ands} (sum={sum(f12_ands)})")
    print(f"  cube(A) (4in, bits 0..4) ANDs: {c4_ands} (sum={sum(c4_ands)})")
    print(f"  B2(B4)  (4in, bits 0..3) ANDs: {b2_ands} (sum={sum(b2_ands)})")
    print(f"  D0(A3,Blo) (6in, 3 bits) ANDs: {d0_ands} (sum={sum(d0_ands)})")
    print(f"Done in {time.perf_counter()-t0:.2f}s!")


if __name__ == "__main__":
    main()
