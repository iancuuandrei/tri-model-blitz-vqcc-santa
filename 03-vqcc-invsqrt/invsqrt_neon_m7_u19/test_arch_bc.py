"""Fast (<15s) precision & injectivity test of:
  - ARCH B: m=7, Q=35, delta/d DIV1 (shift_top=5, carry-bank!) + 17-row DIV2 -> bijective N_reg19 = 2*P18 + d_eps(P18)
  - ARCH C: m=6, Q=35, delta/d DIV1 (shift_top=7, carry-bank!) + 19-row DIV2 -> bijective N_reg21 = 2*P20 + d_eps(P20)
  - ARCH D: m=7, Q=36, delta/d DIV1 (shift_top=5, carry-bank!) + 18-row DIV2 -> bijective N_reg20 = 2*P19 + d_eps(P19) (2^27 scale!)
"""
from __future__ import annotations

import os
import time

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"

import numpy as np
import fast_diag_t22 as f
from compare_q35_champions import MAX_X, norm_root_m, nr_div_exact, eval_word_and_lp


def main():
    t0 = time.perf_counter()
    xs_samp = np.unique(np.concatenate([
        np.arange(1, 4097, dtype=np.int64),
        np.arange(1_040_400, 1_048_576, dtype=np.int64),
        np.arange(1, MAX_X + 1, 21, dtype=np.int64),
    ]))
    mask64 = xs_samp >= 64

    print("=== ARCH B (m=7, Q=35, delta/d shift_top=5, N=2^26+N_reg19) & ARCH D (m=7, Q=36, N=2^27+N_reg20) ===", flush=True)
    k7, n7, Q7, d7, delta7 = norm_root_m(xs_samp, m=7)
    for rows1, rows2, scale27 in [(18, 17, False), (19, 17, False), (18, 18, True), (19, 18, True)]:
        z1, Q1, _ = nr_div_exact(delta7, d7, shift_top=5, rows=rows1)
        # Q1_val = (2*Q1 + 1) * 2^{5 - rows1} ≈ delta/d in (-64, +64).
        # -2^26*(eps/2) = -(2*Q1+1) * 2^{26 - rows1} / d.
        # Divide -(2*Q1+1) by d with shift_top = rows1 - 9, rows = rows2:
        #   (2*P + 1) * 2^{rows1 - 9 - rows2} ≈ -(2*Q1+1)/d
        #   => (2*P + 1) * 2^{17 - rows2} ≈ -2^26 * (eps/2)!
        # So for rows2=17: 2*P18 + 1 ≈ -2^26*(eps/2) (2^26 scale, N_reg19!).
        # For rows2=18: 2*P19 + 1 ≈ -2^27*(eps/2) (2^27 scale, N_reg20!).
        num2 = -(2 * Q1 + 1)
        z2, P2, _ = nr_div_exact(num2, d7, shift_top=rows1 - 9, rows=rows2)
        if not scale27:
            P_eff = 2 * P2 + 1  # in 2^26 units
            Pf = P_eff.astype(np.float64)
            eps_h = -2.0 * Pf / float(1 << 26)
            d_eps = np.floor((1 << 26) * (0.375 * eps_h**2 - 0.3125 * eps_h**3 + (35/128) * eps_h**4) + 0.5).astype(np.int64)
            N_raw = 2 * P2 + d_eps + 1
            n_wr = int(np.count_nonzero((N_raw[mask64] < -(1 << 18)) | (N_raw[mask64] >= (1 << 18))))
            Nreg = np.clip(N_raw, -(1 << 18), (1 << 18) - 1)
            y_bm, _ = f.bm_u19_fast(Q7, Nreg, tail=8, mode="1wire_frac")
            W = f.build_word_36(k7, y_bm, digits=26)
            tag = f"ARCH B (Q35 U19 r1={rows1} r2={rows2})"
        else:
            P_eff = 2 * P2 + 1  # in 2^27 units
            Pf = P_eff.astype(np.float64)
            eps_h = -Pf / float(1 << 26)
            d_eps = np.floor((1 << 27) * (0.375 * eps_h**2 - 0.3125 * eps_h**3 + (35/128) * eps_h**4) + 0.5).astype(np.int64)
            N_raw = 2 * P2 + d_eps + 1
            n_wr = int(np.count_nonzero((N_raw[mask64] < -(1 << 19)) | (N_raw[mask64] >= (1 << 19))))
            # Exact BM for 2^27 scale: shift_top = 18 down to -7 (26 digits)
            V = ((np.int64(1) << 27) + N_raw) << 7
            y = {1: np.zeros(len(V), dtype=np.int64)}
            j = 1
            for t in range(18, -8, -1):
                V = V - (1 - 2 * y[j]) * (d7 << (t + 7))
                j += 1
                y[j] = (V < 0).astype(np.int64)
            W = f.build_word_36(k7, y, digits=26)
            tag = f"ARCH D (Q36 N20 r1={rows1} r2={rows2})"
        uP, fi = np.unique(P2, return_index=True)
        coll = len(uP) - len(np.unique(N_raw[fi]))
        r33 = eval_word_and_lp(xs_samp[mask64], W[mask64], n_rots=33, max_iter=8)
        r32 = eval_word_and_lp(xs_samp[mask64], W[mask64], n_rots=32, max_iter=8)
        print(f"  {tag:32s}: coll={coll:2d} wr={n_wr} dmax={d_eps.max():4d} | raw_r={r33['raw_r']:.4f} | "
              f"LP33: fail={r33['fail']} m={r33['m']:12,.0f} C={r33['c_rot']:6.2f} | "
              f"LP32: fail={r32['fail']} m={r32['m']:12,.0f} C={r32['c_rot']:6.2f}", flush=True)

    print("\n=== ARCH C: m=6, Q=35, delta/d shift_top=7 (CARRY-BANK!) + N=2^27+N_reg21 ===", flush=True)
    k6, n6, Q6, d6, delta6 = norm_root_m(xs_samp, m=6)
    for rows1, rows2 in [(19, 19), (20, 19)]:
        z1, Q1, _ = nr_div_exact(delta6, d6, shift_top=7, rows=rows1)
        num2 = -(2 * Q1 + 1)
        z2, P2, _ = nr_div_exact(num2, d6, shift_top=rows1 - 8, rows=rows2)
        P_eff = 2 * P2 + 1  # in 2^27 units!
        Pf = P_eff.astype(np.float64)
        eps_h = -Pf / float(1 << 26)
        d_eps = np.floor((1 << 27) * (0.375 * eps_h**2 - 0.3125 * eps_h**3 + (35/128) * eps_h**4 - (63/256) * eps_h**5) + 0.5).astype(np.int64)
        N_raw = 2 * P2 + d_eps + 1
        n_wr = int(np.count_nonzero((N_raw[mask64] < -(1 << 20)) | (N_raw[mask64] >= (1 << 20))))
        uP, fi = np.unique(P2, return_index=True)
        coll = len(uP) - len(np.unique(N_raw[fi]))
        V = ((np.int64(1) << 27) + N_raw) << 6
        y = {1: np.zeros(len(V), dtype=np.int64)}
        j = 1
        for t in range(19, -7, -1):
            V = V - (1 - 2 * y[j]) * (d6 << (t + 6))
            j += 1
            y[j] = (V < 0).astype(np.int64)
        W = f.build_word_36(k6, y, digits=26)
        r33 = eval_word_and_lp(xs_samp[mask64], W[mask64], n_rots=33, max_iter=8)
        r32 = eval_word_and_lp(xs_samp[mask64], W[mask64], n_rots=32, max_iter=8)
        print(f"  ARCH C (m=6 Q35 N21 r1={rows1} r2={rows2}): coll={coll:2d} wr={n_wr} dmax={d_eps.max():5d} | raw_r={r33['raw_r']:.4f} | "
              f"LP33: fail={r33['fail']} m={r33['m']:12,.0f} C={r33['c_rot']:6.2f} | "
              f"LP32: fail={r32['fail']} m={r32['m']:12,.0f} C={r32['c_rot']:6.2f}", flush=True)

    print(f"\nCompleted in {time.perf_counter()-t0:.2f}s!", flush=True)


if __name__ == "__main__":
    main()
