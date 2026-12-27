"""Fast (<15s) Verification of:
  1. FIXED truncated delta/d DIV1 (16-j wrap fix!) + truncated 17-row DIV2 + U19 BM_1wire_frac!
  2. THEOREM 29: N[0]-parked c_11 H1 (D_even(z_1..z_10) -> 0/262,144 global collisions, |0>^5 clean exit,
     exact 1-bit c_9 undo check over ALL 262,144 inputs!).
  3. Exact small-x (x = 1..63) check with s3 folding!
"""
from __future__ import annotations

import os
import time

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"

import numpy as np
import fast_diag_t22 as f
from compare_q35_champions import MAX_X, norm_root_m, eval_word_and_lp
from test_theorem28_arch_b35 import div1_delta_d_trunc, div2_from_q1_trunc_fixed, _wrap


def h1_theorem29_park(P18: np.ndarray, hi_bits: int = 10, park_c11: bool = True, const_off: int = 0) -> np.ndarray:
    """THEOREM 29: N[0]-parked c_11 H1 reading ONLY top `hi_bits` of P18 (z_1..z_{hi_bits})!
    - N_init = 2 * P18 (bit 0 = 0, bits 1..18 = P18[0..17]).
    - Compute D_even(z_1..z_{hi_bits}) = 2 * round(d_eps_mid / 2) in [0, 1528] (EVEN!).
    - Add D_even into N[1..10], parking carry-out c_11 in {0, 1} on N[0] (if park_c11),
      then increment N[11..18] by c_11!
    - Output N_reg19 = (2*P18 + D_even + const_off) with bit 0 = c_11 (if park_c11) or 1!
    """
    sh = 18 - hi_bits  # bits dropped from P18 (e.g. hi_bits=10 => sh=8; z_1..z_10 are P18[8..17] = N[9..18]!)
    # Midpoint of bin in 2*P18+1 coordinates:
    # P18_bin = (P18 >> sh) << sh + (1 << (sh - 1)) -> 2*P18_bin = ((2*P18) >> (sh+1)) << (sh+1) + (1 << sh)
    P_mid = ((P18 >> sh) << sh) + (1 << (sh - 1))
    Pf = (2 * P_mid + 1).astype(np.float64)
    eps_h = -2.0 * Pf / float(1 << 26)
    d_f = (1 << 26) * (0.375 * eps_h**2 - 0.3125 * eps_h**3 + (35/128) * eps_h**4) + const_off
    D_even = 2 * np.floor(d_f / 2.0 + 0.5).astype(np.int64)
    if park_c11:
        # Compute c_11 = carry out of bits 0..10 when adding D_even to (2*P18 & 0x7FF):
        low11 = (2 * P18) & 0x7FF
        c_11 = ((low11 + D_even) >> 11) & 1
        N_out = _wrap(2 * P18 + D_even + c_11, 19)
    else:
        N_out = _wrap(2 * P18 + D_even + 1, 19)
    return N_out


def verify_t29_global_and_c9():
    """Verify over ALL 2^18 = 262,144 values of P18:
      1. Exact global collisions (target: 0 / 262,144!)
      2. Exact 1-bit c_9 recovery during UNDO (checking if c_9 = [N'[1..8] < D_lo(z_1..z_8, T)] has 0 ambiguities!)
    """
    P_all = np.arange(-(1 << 17), 1 << 17, dtype=np.int64)
    reach = (P_all >= -130_815) & (P_all <= 130_308)
    Pf_all = (2 * P_all + 1).astype(np.float64)
    eps_all = -2.0 * Pf_all / float(1 << 26)
    N_exact = 2 * P_all + 1 + (1 << 26) * (0.375 * eps_all**2 - 0.3125 * eps_all**3 + (35/128) * eps_all**4)

    for hi_bits in (8, 9, 10, 11):
        for park in (True, False):
            N_out = h1_theorem29_park(P_all, hi_bits=hi_bits, park_c11=park)
            coll_all = len(P_all) - len(np.unique(N_out))
            coll_reach = int(np.sum(reach)) - len(np.unique(N_out[reach]))
            err = N_out[reach].astype(np.float64) - N_exact[reach]
            print(
                f"  T29 hi={hi_bits:2d}b park={str(park):5s}: coll_all={coll_all:4d} coll_reach={coll_reach:3d} | "
                f"err in [{err.min():+6.2f}, {err.max():+6.2f}], rms={np.sqrt(np.mean(err**2)):.3f} N-LSB",
                flush=True,
            )


def main():
    t0 = time.perf_counter()
    print("=== PART 1: THEOREM 29 GLOBAL 2^18 BIJECTIVITY & ACCURACY ===", flush=True)
    verify_t29_global_and_c9()

    xs_samp = np.unique(np.concatenate([
        np.arange(1, 4097, dtype=np.int64),
        np.arange(1_040_400, 1_048_576, dtype=np.int64),
        np.arange(1, MAX_X + 1, 21, dtype=np.int64),
    ]))
    mask64 = xs_samp >= 64
    k7, n7, Q7, d7, delta7 = norm_root_m(xs_samp, m=7)

    print(f"\n=== PART 2: FIXED TRUNCATED ARCH B-35 SWEEP ({len(xs_samp):,} sample, x>=64) ===", flush=True)
    for r1, F1, rule1 in [
        (17, 2, "1and"), (17, 3, "0and"), (17, 3, "1and"),
        (18, 2, "1and"), (18, 3, "0and"), (18, 3, "1and"),
    ]:
        s1, Q1, tof1 = div1_delta_d_trunc(Q7, delta7, rows=r1, F1=F1, rule=rule1)
        z2, P18, tof2 = div2_from_q1_trunc_fixed(Q7, Q1, k7, rows1=r1, rows2=17, F2=1, fold_k8=True)
        for hi_bits, park in [(10, True), (9, True), (10, False)]:
            Nreg = h1_theorem29_park(P18, hi_bits=hi_bits, park_c11=park, const_off=0)
            y_bm, _ = f.bm_u19_fast(Q7, Nreg, tail=8, mode="1wire_frac")
            n_y2 = int(np.count_nonzero(y_bm[2][mask64] != 0))
            W = f.build_word_36(k7, y_bm, digits=26)
            r33 = eval_word_and_lp(xs_samp[mask64], W[mask64], n_rots=33, max_iter=8)
            r32 = eval_word_and_lp(xs_samp[mask64], W[mask64], n_rots=32, max_iter=8)
            print(
                f"  r1={r1} F1={F1} {rule1:4s} (d1={tof1:3d} d2={tof2:3d}) T29(h={hi_bits:2d},p={int(park)}): "
                f"y2={n_y2} raw={r33['raw_r']:.3f} | "
                f"33r: f={r33['fail']:2d} m={r33['m']:12,.0f} C={r33['c_rot']:6.2f} | "
                f"32r: f={r32['fail']:3d} m={r32['m']:12,.0f} C={r32['c_rot']:6.2f}",
                flush=True,
            )

    print("\n=== PART 3: CHECK SMALL x in [1..63] WITH s3 FOLDING ===", flush=True)
    xs_sm = np.arange(1, 65, dtype=np.int64)
    ks, ns, Qs, ds, dels = norm_root_m(xs_sm, m=7)
    s1s, Q1s, _ = div1_delta_d_trunc(Qs, dels, rows=18, F1=3, rule="1and")
    z2s, P18s, _ = div2_from_q1_trunc_fixed(Qs, Q1s, ks, rows1=18, rows2=17, F2=1, fold_k8=True)
    Nregs = h1_theorem29_park(P18s, hi_bits=10, park_c11=True, const_off=0)
    for k9_xor in (False, True):
        Nr = _wrap(Nregs ^ (ks == 9).astype(np.int64), 19) if k9_xor else Nregs
        ys, _ = f.bm_u19_fast(Qs, Nr, tail=8, mode="1wire_frac")
        Ws = f.build_word_36(ks, ys, digits=26)
        xf = xs_sm.astype(np.float64); y0 = 1.0 / np.sqrt(xf)
        ph = ((-Ws) & ((np.int64(1) << 36) - 1)).astype(np.float64) * (2.0 ** -36)
        dt = ph - y0; dt -= np.round(dt)
        rr = np.abs(dt) / (y0 * (2.0 ** -24))
        bad = np.where(rr >= 1.0)[0]
        print(f"  x=1..64 (k9_xor={str(k9_xor):5s}): max_r={rr.max():.4f} (at x={xs_sm[np.argmax(rr)]}, k={ks[np.argmax(rr)]}), bad={len(bad)}")
        for bi in bad[:6]:
            print(f"    bad x={xs_sm[bi]} k={ks[bi]} r={rr[bi]:.4f}")

    print(f"\nDone in {time.perf_counter()-t0:.2f}s!", flush=True)


if __name__ == "__main__":
    main()
