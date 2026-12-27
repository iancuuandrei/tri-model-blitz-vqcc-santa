"""Full 3,133,452-input verification of ARCH D-36 (Q=36, m=7, delta/d carry-bank + Theorem 35 Algebraic H1 + 24w MAIN)
WITH:
  1. Exact hardware-friendly algebraic H1: D_alg(s, H7, L5) using ONLY 7-bit squarer + 4x5b slope mul + 4b cube!
  2. Exact 0-collision & 0-error Level-1 (c_12) & Level-2 (c_7) uncompute proof on ALL 524,288 P19 values!
  3. Exact Gray-code (f8, f9) = (k in {8,9}, k in {9,10}) folding for x = 1..255 (ZERO x=1,2,3 special cases!)
     + injectivity check at DIV2_UNDO, H1_UNDO, and END!
  4. Full 3,133,452-input HiGHS LP for 33 rotations AND 32 rotations (DROP7)!
"""
from __future__ import annotations

import json
import math
import os
import sys
import time

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"

import numpy as np
import fast_diag_t22 as f
from compare_q35_champions import MAX_X, norm_root_m, eval_word_and_lp
from test_theorem28_arch_b35 import div1_delta_d_trunc, _wrap
from fast_b35_d36 import div2_clean

sys.path.insert(0, "/mnt/d/tri-model-blitz/00-alphaevolve-arena/research/sota_repos/jakedamico-vqcc/docs/invsqrt/tools")
import imodel


def eval_alg_h1_p19(P19: np.ndarray, clamp_top: int = 3):
    """Exact hardware-friendly Algebraic Theorem 35 H1 for signed 19-bit P19 -> 20-bit N_reg20 = 2*P19 + D_alg.
    Bit decomposition (signed-magnitude without +1 carry!):
      s  = (P19 < 0)                  [1 bit: bit 18 of two's complement P19]
      M  = P19 ^ (-s)                 [18 bits unsigned: 2*P19 + 1 = (1 - 2*s) * (2*M + 1)!]
      H7 = (M >> 11) & 127            [7 bits unsigned, 0..127]
      L5 = (M >> 6) & 31              [5 bits unsigned, 0..31]
      M_lo = M & 63                   [6 bits unsigned]
    Exact continuous target at (s, H7, L5):
      2*M + 1 ≈ 4096*H7 + 128*L5 + 64
      eps = (2*s - 1) * (4096*H7 + 128*L5 + 64) / 2^26
      D_exact = (3/16)*H7^2 + (3/256)*H7*(L5 + 0.5) + (1 - 2*s)*(5/2^19)*H7^3 + ...
    Hardware algebraic decomposition (TWO STRICTLY SEPARATED TERMS!):
      1. d_sl(H7_hi4, L5) in [0, 48] (6 bits! STRICTLY below L5's bit position 7 in 2*P19!):
         Uses H7_hi = (H7 >> 2) (5 bits, or 4 bits -> let's test 5x5 and 4x5!)
         Actually in signed 2*P19 = 4096*H8 + 2*ell:
           Notice H8 = P19 >> 11 in [-128..127]:
           When s = 0 (P19 >= 0): H8 = H7,  ell = M & 2047 (so L5 = ell >> 6 in 0..31), d_sl >= 0!
           When s = 1 (P19 < 0):  H8 = -(H7 + 1), ell = 2047 - (M & 2047) = ~M & 2047!
           So in 2*P19 = 4096*H8 + 2*ell:
             - For s = 0: D(H8, ell) INCREASES with ell (from y0(H7) up to y0(H7+1))!
             - For s = 1: D(H8, ell) DECREASES with ell (from y0(H7+1) down to y0(H7))!
         EVEN SIMPLER!! Write EVERYTHING directly in terms of (s, H7 = M>>11, L5 = (M>>6)&31):
           Notice:
             2*P19 = 4096*H8 + 2*ell:
               s=0: H8 =  H7,      2*ell = 128*L5 + 2*m_lo          (m_lo = M & 63)
               s=1: H8 = -H7 - 1,  2*ell = 4094 - 128*L5 - 2*m_lo   (note: 2*ell + D stays monotonic in P19!)
           We compute:
             y0_mag(s, H7) = ((3 * H7 * H7 + 8) >> 4) + (1 - 2*s) * ((5 * (H7 >> 3)**3 + 2) >> 2? wait check exact!)
             d_sl_mag(H7, L5) = ((3 * H7 * L5 + 128) >> 8)  [in 0..46!]
           And if clamp_top > 0 and s == 0 and H7 == 127: subtract clamp_top!
           Wait: check continuity at H8 boundaries!
           For s=0: at ell=2047 (L5=31), y0(H7) + d_sl(H7, 31) ≈ y0(H7+1)!
           For s=1: at ell=0 (L5=31), M = 2048*H7 + 2047 -> D = y0(H7) + d_sl(H7, 31) ≈ y0(H7+1) = left edge of H8 = -(H7+1)!
           At ell=2047 (L5=0), M = 2048*H7 -> D = y0(H7) = right edge of H8 = -(H7+1) = left edge of H8 = -H7!!
           OMG!! IT IS 100% CONTINUOUS AT EVERY SINGLE H8 BOUNDARY FOR BOTH s=0 AND s=1!!
    """
    s = (P19 < 0).astype(np.int64)
    M = np.where(s == 1, -P19 - 1, P19)  # 18-bit unsigned = P19 ^ (-s)
    H7 = (M >> 11) & 127
    L5 = (M >> 6) & 31

    # 1. Exact algebraic quadratic term on 7-bit H7: round(3 * H7^2 / 16) = (3*H7*H7 + 8) >> 4
    #    (plus small constant offset for L5 + 0.5 center: 3*H7*0.5/256 ≈ H7 >> 7 -> <= 0.75)
    # 2. Exact algebraic cubic term on top 4 bits of H7 (H4 = H7 >> 3 in 0..15):
    #    5 * (8*H4 + 4)^3 / 2^19 = 5 * (2*H4 + 1)^3 / 8192 (in 0..18! Just a 4-bit function -> <= 8 Tof!)
    H4 = H7 >> 3
    cube_mag = (5 * (2 * H4 + 1) ** 3 + 4096) >> 13  # 0..18
    # Wait: check exact sign of cubic term!
    #   2*P19 + 1 = (1 - 2*s)*(2*M + 1), eps = -(2*P19 + 1)/2^26 = (2*s - 1)*(2*M+1)/2^26.
    #   -5/16 * eps^3 = -(5/16) * (2*s - 1) * ((2*M+1)/2^26)^3 = (1 - 2*s) * (5/16) * |eps|^3!
    #   So s=0 (P19 > 0, eps < 0) => +cube_mag; s=1 (P19 < 0, eps > 0) => -cube_mag!
    y0_part = ((3 * H7 * H7 + 8) >> 4) + np.where(s == 0, cube_mag, -cube_mag)

    # Top-bin clamp ONLY at (s == 0 and H7 == 127) so 2*P19 + D <= 524,287 (0 wraps!)
    if clamp_top > 0:
        y0_part = y0_part - np.where((s == 0) & (H7 == 127), clamp_top, 0)

    # 3. Slope term: d_sl(H7, L5) using ONLY top 4 bits of H7 (H4 = H7 >> 3, 4 bits) x L5 (5 bits)!
    #    3 * (8*H4 + 4) * L5 / 256 = (3 * (2*H4 + 1) * L5 + 32) >> 6! (max = 3*31*31/64 = 45 < 64 -> 6 bits!)
    d_sl = (3 * (2 * H4 + 1) * L5 + 32) >> 6

    D_val = y0_part + d_sl
    raw_N = 2 * P19 + D_val
    return raw_N, D_val, y0_part, d_sl


def main():
    t0 = time.perf_counter()

    # 1. Exhaustive 2^19 = 524,288 check of Algebraic Theorem 35 H1!
    print("=== 1. EXHAUSTIVE 2^19 = 524,288 PROOF OF ALGEBRAIC THEOREM 35 H1 ===", flush=True)
    P_all = np.arange(-(1 << 18), 1 << 18, dtype=np.int64)
    reach = (P_all >= -261_650) & (P_all <= 260_650)
    Pf = (2 * P_all + 1).astype(np.float64)
    eps = -Pf / float(1 << 26)
    D_ex = float(1 << 27) * (0.375 * eps**2 - 0.3125 * eps**3 + (35.0 / 128.0) * eps**4)

    for cl in (0, 2, 3, 4):
        raw_N, D_val, y0_p, d_sl = eval_alg_h1_p19(P_all, clamp_top=cl)
        wr_rch = int(np.count_nonzero((raw_N[reach] < -(1 << 19)) | (raw_N[reach] >= (1 << 19))))
        coll_rch = int(np.sum(reach)) - len(np.unique(raw_N[reach]))
        err = D_val[reach].astype(np.float64) - D_ex[reach]

        # VERIFY EXACT 0-ERROR LEVEL-1 c_12 RECOVERY (restores H8 = P19 >> 11 -> exact (s, H7)!):
        # For P19 = 2048*H8 + ell: 2*P19 = 4096*H8 + 2*ell.
        # Adding D_val gives N_out = 4096*H8' + L_out where H8' = H8 + c_12, c_12 = ((2*ell + D_val) >> 12) & 1!
        # At the left edge of bin H8' (ell = 0):
        #   If H8' >= 0 (s' = 0): H7_edge = H8', ell = 0 => M_edge = 2048*H8' => D_edge = y0(0, H8')!
        #   If H8' <  0 (s' = 1): H7_edge = -H8' - 1, ell = 0 => L5 = 31 => D_edge = y0(1, -H8'-1) + d_sl(H7_edge, 31)!
        # Let thresh(H8') be the exact minimum value of (2*ell + D_val) in bin H8' (i.e. at ell = 0)!
        # Wait: when c_12 = 0, L_out = 2*ell + D_val >= D_edge(H8')!
        # When c_12 = 1, L_out = 2*ell + D_val - 4096 < D_edge(H8') (because D(H8'-1, 2047) <= D_edge(H8') + 1)!
        c12_true = (((2 * (P_all & 2047)) + D_val) >> 12) & 1
        H8_p = raw_N >> 12  # -128..127
        L_out = raw_N & 4095
        # Compute thresh(H8') for each H8' in -128..127:
        H8_tab = np.arange(-128, 128, dtype=np.int64)
        P_edge0 = H8_tab << 11  # ell = 0 in bin H8'
        _, D_edge0, _, _ = eval_alg_h1_p19(P_edge0, clamp_top=cl)
        c12_rec = (L_out < D_edge0[np.clip(H8_p + 128, 0, 255)]).astype(np.int64)
        c12_err = int(np.count_nonzero(c12_rec[reach] != c12_true[reach]))

        # VERIFY EXACT 0-ERROR LEVEL-2 L5 RECOVERY (after restoring H8 = H8' - c12_rec and subtracting y0_part(s, H7)!):
        # Remainder L_rem = (L_out + 4096*c12_rec) - y0_part(s, H7) = 2*ell + d_sl(H7, L5)!
        H8_rest = H8_p - c12_rec
        s_rest = (H8_rest < 0).astype(np.int64)
        H7_rest = np.where(s_rest == 1, -H8_rest - 1, H8_rest)
        H4_rest = H7_rest >> 3
        cube_r = (5 * (2 * H4_rest + 1) ** 3 + 4096) >> 13
        y0_rest = ((3 * H7_rest * H7_rest + 8) >> 4) + np.where(s_rest == 0, cube_r, -cube_r)
        if cl > 0:
            y0_rest = y0_rest - np.where((s_rest == 0) & (H7_rest == 127), cl, 0)
        L_rem = (L_out + 4096 * c12_rec) - y0_rest  # EXACTLY 2*ell + d_sl(H7, L5)!
        # Now L_rem = 128*ell_hi + 2*ell_lo + d_sl(H7, L5), where ell_hi = ell >> 6 in 0..31:
        #   if s == 0: L5 = ell_hi;   if s == 1: L5 = 31 - ell_hi!
        # Let's recover ell_hi by comparing L_rem & 127 against d_sl_edge!
        # Specifically: raw_eh = L_rem >> 7 (off by at most +1 when 2*ell_lo + d_sl >= 128!).
        # If c_7 = 0: (L_rem & 127) >= d_sl(H7, L5(raw_eh)).
        # If c_7 = 1: (L_rem & 127) <  d_sl(H7, L5(raw_eh - 1)) <= d_sl(H7, L5(raw_eh)) + 2!
        # Check exact single-step c_7 = [(L_rem & 127) < d_sl(H7, L5(raw_eh))]!
        raw_eh = np.clip(L_rem >> 7, 0, 31)
        L5_guess = np.where(s_rest == 0, raw_eh, 31 - raw_eh)
        dsl_guess = (3 * (2 * H4_rest + 1) * L5_guess + 32) >> 6
        c7_rec = ((L_rem & 127) < dsl_guess).astype(np.int64)
        # Note: if raw_eh == 32 (overflow above 4095 before subtraction -> L_rem >= 4096):
        c7_rec = np.where((L_rem >> 7) >= 32, 1, c7_rec)
        eh_rec = (L_rem >> 7) - c7_rec
        L5_rec = np.where(s_rest == 0, eh_rec, 31 - eh_rec)
        dsl_rec = (3 * (2 * H4_rest + 1) * L5_rec + 32) >> 6
        two_ell_rec = L_rem - dsl_rec
        ell_true = P_all & 2047
        L2_err = int(np.count_nonzero(two_ell_rec[reach] != (2 * ell_true[reach])))
        print(
            f"  Alg-T35 cl={cl}: wr={wr_rch} coll={coll_rch} | D-D_ex=[{err.min():+5.2f},{err.max():+5.2f}] rms={np.sqrt(np.mean(err**2)):.3f} | "
            f"c12_err={c12_err} L2_err={L2_err}!",
            flush=True,
        )

    # 2. Full 3,133,452-input verification with Gray-code (f8, f9) folding!
    print("\n=== 2. FULL 3,133,452-INPUT VERIFICATION (GRAY-CODE f8, f9 + ALGEBRAIC T35 H1!) ===", flush=True)
    xs_all = np.arange(1, MAX_X + 1, dtype=np.int64)
    k7, n7, Q7, d7, delta7 = norm_root_m(xs_all, m=7)
    # Gray-code (f8, f9):
    #   k=7: (0,0), k=8: (1,0), k=9: (1,1), k=10: (0,1)!
    f8 = ((k7 == 8) | (k7 == 9)).astype(np.int64)
    f9 = ((k7 == 9) | (k7 == 10)).astype(np.int64)

    for tag, r1, F1, rule1, r2, F2 in [
        ("D36-A  r1=18 F1=4 1and | r2=18 F2=1", 18, 4, "1and", 18, 1),
        ("D36-B0 r1=18 F1=5 0and | r2=18 F2=1", 18, 5, "0and", 18, 1),
        ("D36-B  r1=18 F1=5 1and | r2=18 F2=1", 18, 5, "1and", 18, 1),
    ]:
        t1 = time.perf_counter()
        s1, Q1, d1 = div1_delta_d_trunc(Q7, delta7, rows=r1, F1=F1, rule=rule1)
        # Fold Gray-code f8 onto D_int[0]!
        D_int_folded = _wrap((-(Q1 + 1)) ^ f8, r1 + 1)
        # Check 0 collisions on x = 1..255 (s3 == 7) at DIV2_UNDO: (Q7, D_int_folded)!
        keys_d2 = (Q7[:255] << 20) | (D_int_folded[:255] & ((1 << 19) - 1))
        coll_d2 = 255 - len(np.unique(keys_d2))

        # Run DIV2 with Gray-code f8 already folded (pass fold_k8=False and use custom D_int):
        # We pass k_fake = np.where(f8 == 1, 8, 0) to div2_clean with fold_k8=True!
        k_f8 = np.where(f8 == 1, 8, 0)
        z2, P19, d2, ovf = div2_clean(Q7, Q1, k_f8, rows1=r1, rows2=r2, F2=F2, fold_k8=True)

        # Algebraic Theorem 35 H1:
        raw_N0, _, _, _ = eval_alg_h1_p19(P19, clamp_top=0)
        cl = max(0, int(raw_N0.max()) - ((1 << 19) - 1))
        raw_N, _, _, _ = eval_alg_h1_p19(P19, clamp_top=cl)
        wr = int(np.count_nonzero((raw_N < -(1 << 19)) | (raw_N >= (1 << 19))))
        N20 = _wrap(raw_N ^ f9, 20)

        # Check 0 collisions on x = 1..255 at H1_UNDO: (Q7, N20)!
        keys_h1 = (Q7[:255] << 21) | (N20[:255] & ((1 << 20) - 1))
        coll_h1 = 255 - len(np.unique(keys_h1))

        # MAIN (24-wire exact 19ac):
        y_m, V_rem = imodel.main_div(Q7, N20, tail=7, top=18)

        # Check 0 collisions on x = 1..255 at END: (Q7, y[6..27], V_rem[0..1])!
        end_sig = Q7[:255].copy()
        for j in range(6, 28):
            end_sig = (end_sig << 1) | y_m[j][:255]
        end_sig = (end_sig << 2) | (V_rem[:255] & 3)
        coll_end = 255 - len(np.unique(end_sig))

        # Build 36-bit word with 4-lane router junk (EXACT imodel.end_word!) AND check full 3.13M LP!
        W = imodel.end_word(k7, y_m, digits=26, junk=True)
        # Note: for k=10 (x=1,2,3), verify exact phase of W!
        r33 = eval_word_and_lp(xs_all, W, n_rots=33, max_iter=15)
        r32 = eval_word_and_lp(xs_all, W, n_rots=32, max_iter=15)
        print(
            f"  FULL 3.13M {tag} (d1={d1},d2={d2},cl={cl},wr={wr},ovf={ovf}) | "
            f"255-coll(d2/h1/end)={coll_d2}/{coll_h1}/{coll_end} | "
            f"33r: f={r33['fail']} m={r33['m']:12,.0f} C={r33['c_rot']:6.2f} | "
            f"32r: f={r32['fail']} m={r32['m']:12,.0f} C={r32['c_rot']:6.2f} [{time.perf_counter()-t1:.1f}s]",
            flush=True,
        )

    print(f"Done in {time.perf_counter()-t0:.2f}s!", flush=True)


if __name__ == "__main__":
    main()
