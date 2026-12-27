"""design_h1_theorem44_guard.py — 2-second exact verification of Theorem 44 (HMR Fractional Guard-Bit H1):
Uses 2 clean ancillas (g_0, g_1 = q30, q31) as fractional guard bits below N[0] (weights 2^-2, 2^-1),
which are HMR-erased at the end of Phase 1/2 (0 Tof!) and repaid in H1_UNDO once (H8, L6) are restored!

Tests exact hardware-native signed-framed (0 multiplier AND!) implementations of:
  1. d_sl_t44(H5, L6) into (c_6, N[0..5], g_1, g_0)   [strictly disjoint from L6=N[6..11] and H7=N[12..18]!]
  2. y0_t44(s, H7)    into (c_12, N[0..11], g_1, g_0) [strictly disjoint from H8=N[12..19]!]
  3. Exact c_12 recovery via 1 subtraction of y0_t44(H8'), exact L2 recovery via 1 subtraction of d_sl_t44!
"""
from __future__ import annotations

import time
import numpy as np


def sf1c(bit: np.ndarray, val: np.ndarray) -> np.ndarray:
    """Exact hardware framed add with cin=0: ~(~N + val) = N - val when bit==0, N + val when bit==1!
    ZERO -1 bias, ZERO multiplier CCXs!
    """
    return np.where(bit == 1, val, -val)


def eval_t44_hw(P19: np.ndarray, guard_bits: int = 2, off: int = -1, use_r2_in_dsl: bool = True):
    """Exact hardware-native Theorem 44 H1:
      s  = (P19 < 0)
      M  = P19 ^ (-s)
      H7 = (M >> 11) & 127    (A = H7 >> 3 in 0..15; R3 = H7 & 7 -> r2, r1, r0; H5 = (A<<1)|r2)
      L6 = (M >> 5) & 63      (6 bits on N[6..11])
      C6 = 3 * A              (6 bits c5..c0 in 0..45)

    --- PHASE 1: d_sl_t44(H5, L6) in units of 2^-g (g = guard_bits, e.g., g=2 -> quarter-LSBs!) ---
    Exact target: 2^g * (3 * (2*H5 + 1) * L6) / 256
                = 2^g * ((4*C6 + 6*r2 + 3) * L6) / 256
    At g = 2 (quarter-LSBs!):
      4 * d_sl = (4*C6 + 6*r2 + 3) * L6 / 64
               = (C6 * L6) / 16 + (3*r2 + 1.5) * L6 / 32!
      Write C6 = 31.5 + 16*(2c5-1) + 8*(2c4-1) + 4*(2c3-1) + 2*(2c2-1) + 1*(2c1-1) + 0.5*(2c0-1):
        (C6 * L6) / 16 = (31.5/16)*L6
          + (2*c5 - 1) * L6
          + (2*c4 - 1) * (L6 >> 1)
          + (2*c3 - 1) * (L6 >> 2)
          + (2*c2 - 1) * (L6 >> 3)
          + (2*c1 - 1) * (L6 >> 4)
          + (2*c0 - 1) * (L6 >> 5)
      AND (3*r2 + 1.5)*L6/32 = (3/32)*L6 + (2*r2-1)*(3*L6/64) ≈ (L6>>3) + (2*r2-1)*(L6>>4) [1 add!]
      Combined center: (31.5/16 + 3/32)*L6 = (66/32)*L6 ≈ (L6 << 1) + (L6 >> 4)!
      Check in 1's-complement hardware (`sf1c` has bias -0.5/bit -> add +3 or +4):
        d_sl_q = (L6 << 1) + sf1c(c5, L6) + sf1c(c4, L6>>1) + sf1c(c3, L6>>2) + sf1c(c2, L6>>3) + sf1c(c1, L6>>4) + sf1c(c0, L6>>5) + sf1c(r2, L6>>4) + bias!
      WAIT: check how many adds that is into (c_6, N[0..5], g_1, g_0) (width 9):
        - +(L6 << 1) into [g_1..c_6]: 7 Tof
        - sf1c(c5, L6): 8 Tof
        - sf1c(c4, L6>>1): 8 Tof
        - sf1c(c3, L6>>2): 8 Tof
        - sf1c(c2, L6>>3): 8 Tof
        - sf1c(c1, L6>>4): 8 Tof
        Wait: c0*(L6>>5) is ONLY 1 bit (l5), and r2*(L6>>4) is 2 bits!
        Even better: combine `+(L6 << 1)` and `sf1c(c5, L6)`? Look: `(L6 << 1) + sf1c(c5, L6)`:
          If c5=1: `3*L6`; if c5=0: `L6 - 1`!
      Wait: how many Toffolis if we INSTEAD expand by `L6`? No, L6 has 6 bits too!
      Let's test BOTH `g = 2` (exact integer shifts of L6) AND `g = 1` (half-LSB, 1 guard bit `g_0`!)!
    """
    s = (P19 < 0).astype(np.int64)
    M = np.where(s == 1, -P19 - 1, P19)
    H7 = (M >> 11) & 127
    L6 = (M >> 5) & 63
    A = H7 >> 3
    R3 = H7 & 7
    r2 = (R3 >> 2) & 1
    r1 = (R3 >> 1) & 1
    r0 = R3 & 1
    H5 = H7 >> 2
    C6 = 3 * A
    c = [(C6 >> i) & 1 for i in range(6)]

    def rsh(v: np.ndarray, k: int) -> np.ndarray:
        """Exact 0-Toffoli rounded right-shift via cin = v[k-1]: (v >> k) + ((v >> (k-1)) & 1)!"""
        return (v >> k) + ((v >> (k - 1)) & 1) if k >= 1 else v

    g = guard_bits
    if g == 2:
        dsl_q = (
            (L6 << 1)
            + rsh(L6, 4)
            + sf1c(c[5], L6)
            + sf1c(c[4], rsh(L6, 1))
            + sf1c(c[3], rsh(L6, 2))
            + sf1c(c[2], rsh(L6, 3))
            + sf1c(c[1], rsh(L6, 4))
            + sf1c(c[0], rsh(L6, 5))
            + (sf1c(r2, rsh(L6, 4)) + sf1c(r1, rsh(L6, 5)) if use_r2_in_dsl else 0)
            + 2
        )
        dsl_hw = dsl_q >> 2
    elif g == 1:
        dsl_q = (
            L6
            + rsh(L6, 5)
            + sf1c(c[5], rsh(L6, 1))
            + sf1c(c[4], rsh(L6, 2))
            + sf1c(c[3], rsh(L6, 3))
            + sf1c(c[2], rsh(L6, 4))
            + sf1c(c[1], rsh(L6, 5))
            + (sf1c(r2, rsh(L6, 5)) if use_r2_in_dsl else 0)
            + 1
        )
        dsl_hw = dsl_q >> 1
    else:
        raise ValueError(g)

    F0_A = np.rint(12.0 * A * A + 10.5 * A - 0.5 * c[0]).astype(np.int64) + off
    R3_sq = (3 * R3 * R3 + 8) >> 4
    y0_r = sf1c(r2, C6 << 1) + sf1c(r1, C6) + sf1c(r0, C6 >> 1) + (r0 & c[0])
    cube5 = np.rint(5.0 * ((4.0 * H5 + 2.0) ** 3) / float(1 << 19)).astype(np.int64)
    # Clamp ONLY top bin (s==0, H7==127) by 3 to guarantee wr=0!
    y0_hw = F0_A + y0_r + R3_sq + np.where(s == 0, cube5, -cube5) - np.where((s == 0) & (H7 == 127), 3, 0)

    D_hw = y0_hw + dsl_hw
    return 2 * P19 + D_hw, D_hw, y0_hw, dsl_hw, dsl_q


def main():
    t0 = time.perf_counter()
    P_all = np.arange(-(1 << 18), 1 << 18, dtype=np.int64)
    reach = (P_all >= -261_650) & (P_all <= 260_618)
    Pf = (2 * P_all + 1).astype(np.float64)
    eps = -Pf / float(1 << 26)
    D_ex = float(1 << 27) * (0.375 * eps**2 - 0.3125 * eps**3 + (35.0 / 128.0) * eps**4)

    for g in (2, 1):
        for use_r2 in (True, False):
            raw_N, D_hw, y0_hw, dsl_hw, dsl_q = eval_t44_hw(P_all, guard_bits=g, off=-1, use_r2_in_dsl=use_r2)
            md_p = int(np.diff(raw_N[P_all >= 0]).min())
            md_m = int(np.diff(raw_N[P_all < 0]).min())
            md_r = int(np.diff(raw_N[reach]).min())
            coll = int(np.sum(reach)) - len(np.unique(raw_N[reach]))
            wr = int(np.count_nonzero((raw_N[reach] < -(1 << 19)) | (raw_N[reach] >= (1 << 19))))
            err = D_hw[reach].astype(np.float64) - D_ex[reach]

            # Check exact c_12 recovery via 1 subtraction of y0_hw(H8')!
            c12_t = (((2 * (P_all & 2047)) + D_hw) >> 12) & 1
            H8_p = raw_N >> 12; L_out = raw_N & 4095
            _, D_e0, y0_e0, _, _ = eval_t44_hw(np.arange(-128, 128, dtype=np.int64) << 11, guard_bits=g, off=-1, use_r2_in_dsl=use_r2)
            c12_r = (L_out < D_e0[np.clip(H8_p + 128, 0, 255)]).astype(np.int64)
            c12_err = int(np.count_nonzero(c12_r[reach] != c12_t[reach]))

            # Check exact L2 recovery!
            H8_r = H8_p - c12_r
            _, _, y0_r, _, _ = eval_t44_hw(H8_r << 11, guard_bits=g, off=-1, use_r2_in_dsl=use_r2)
            L_rem = (L_out + 4096 * c12_r) - y0_r  # = 2*ell + dsl_hw!
            raw_eh6 = np.clip(L_rem >> 6, 0, 63)
            _, _, _, dsl_g, _ = eval_t44_hw((H8_r << 11) | (raw_eh6 << 5), guard_bits=g, off=-1, use_r2_in_dsl=use_r2)
            c6_r = np.where((L_rem >> 6) >= 64, 1, ((L_rem & 63) < dsl_g).astype(np.int64))
            eh6_r = (L_rem >> 6) - c6_r
            _, _, _, dsl_rec, _ = eval_t44_hw((H8_r << 11) | (eh6_r << 5), guard_bits=g, off=-1, use_r2_in_dsl=use_r2)
            L2_err = int(np.count_nonzero((L_rem - dsl_rec)[reach] != (2 * (P_all[reach] & 2047))))

            print(
                f"T44 (g={g}, r2={int(use_r2)}): md(+/-/r)={md_p:+d}/{md_m:+d}/{md_r:+d} coll={coll:3d} wr={wr} "
                f"c12e={c12_err} L2e={L2_err} | err=[{err.min():+5.2f},{err.max():+5.2f}] rms={np.sqrt(np.mean(err**2)):.3f} "
                f"maxN={raw_N[reach].max()} dsl_q_min={dsl_q.min()}"
            )
    print(f"Done in {time.perf_counter()-t0:.2f}s!")


if __name__ == "__main__":
    main()
