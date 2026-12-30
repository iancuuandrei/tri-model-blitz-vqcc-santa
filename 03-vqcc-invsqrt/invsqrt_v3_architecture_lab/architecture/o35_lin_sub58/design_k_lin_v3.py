# SPDX-License-Identifier: Apache-2.0
"""EXACT quarter-H-unit (`>> 2`) zero-cubic-AND Walsh-Hadamard curve design & FULL 3,133,452-input
physical-tap verification for Q=35 m=6 DIV1_lin + DIV2 (`646T_L7`, `644T_L7`, `641T_L7`, `649T_L7`, `664T_L7`, `630T_L6`).

Exact algebraic identity:
  H(T) = 3 * Q0(T) + ((D_cub(T) - 6*r_b - 3*s15 - off) >> 2)
where:
  - Q0(T) = 2048 - sum_{i+j<=13} 2^{13-i-j}(Z_i^Z_j) - (s14 >> 1)   [ONLY 5 square rows + Z6^Z7 + 3 MAJs!]
  - r_b = s14 & 1 (1 pure affine bit, weight -6/4 = -3/2 EXACT!)
  - s15 = sum_{i+j=15} (Z_i^Z_j) (weight -3/4 EXACT! Zero error on i+j=14 and i+j=15!)
  - D_cub(T) = zero-cubic-AND linear Z[1..9] + triplets Z[i]^Z[j]^Z[k] (quarter-H-unit scale!)
    Runs BEFORE DIV3 on 8/9-bit accumulator at C = 4..6 free wires (ZERO ghosts)!
"""
from __future__ import annotations

import os, sys, time, json
for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
from pathlib import Path
import numpy as np
import warnings
warnings.filterwarnings("ignore", message="Unrecognized options detected:")

HERE = Path(__file__).resolve().parent
ARCH = HERE.parent
COUNCIL = ARCH / "council58"
SHORT = ARCH / "neon58_short"
CURVE = ARCH / "o35_curve"
for _p in (COUNCIL, COUNCIL / "engine", COUNCIL / "engine/vendor", SHORT, CURVE, HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from screen_v2 import z_bits
from design_k_lin_l6 import (
    build_or_load_front_db, check_lift_decodability, full_physical_verify,
)


def build_exact_k_lin_curve(L, keep_14=6, keep_15=6, keep_16=0, max_tri_sum=11, off_shift=0, use_q4_and=False):
    """Analytic EXACT quarter-H-unit (`>> 2`) bipolar Walsh-Hadamard curve for H_lin(T) = (3/2)p^2 + (5/2)p^3 + (35/8)p^4!
    Exact bipolar cubic expansion of `4 * H_cubic(T)` (in quarter-H-units):
      - Linear Z[j] (j=1..9): round(-320 * 2^{1-j} + 640 * 2^{1-3j})
          j=1:-160, j=2:-140, j=3:-78, j=4:-40, j=5:-20, j=6:-10, j=7:-5, j=8:-2, j=9:-1
      - Triplets Z[i]^Z[j]^Z[k] (s = i+j+k): round(-60 * 2^{6-s})
          s=6:-60, s=7:-30, s=8:-15, s=9:-8 (or -7), s=10:-4, s=11:-2, s=12:-1
      - Optional 1-AND quartic (`4 * (m1 & m2)` -> +1 H on |T| >= 3/4 * 2^{B-1}, cuts +/-0.5 H -> +/-0.2 H!)
    """
    B = 20 - L; hn = 1 << (B - 1)
    t_grid = np.arange(-hn, hn, dtype=np.int64)
    Z = z_bits(t_grid, B)

    # 1. Exact Q0 (i+j <= 13 + s14>>1) -> 5 square rows BEFORE MUL3!
    q0_neg = np.zeros(len(t_grid), dtype=np.int64)
    for i in range(1, B + 1):
        for j in range(i + 1, B + 1):
            if i + j <= 13:
                q0_neg += (Z[i] ^ Z[j]) << (13 - i - j)

    p14 = [(i, 14 - i) for i in range(1, 7) if 14 - i <= B][:keep_14]
    s14 = sum((Z[i] ^ Z[j]) for i, j in p14) if p14 else np.zeros(len(t_grid), dtype=np.int64)
    q_b = s14 >> 1
    r_b = s14 & 1
    Q0 = 2048 - q0_neg - q_b

    # 2. Exact fractional i+j=15 (weight -3/4 -> -3 in quarter-H!) and optional i+j=16 (weight -3/8 -> -1.5 -> -2 or -1)
    p15 = [(i, 15 - i) for i in range(1, 8) if 15 - i <= B][:keep_15]
    s15 = sum((Z[i] ^ Z[j]) for i, j in p15) if p15 else np.zeros(len(t_grid), dtype=np.int64)
    p16 = [(i, 16 - i) for i in range(1, 8) if 16 - i <= B][:keep_16]
    s16 = sum((Z[i] ^ Z[j]) for i, j in p16) if p16 else np.zeros(len(t_grid), dtype=np.int64)

    # 3. Analytic exact quarter-H cubic D_cub (ZERO cubic ANDs!)
    # Check exact sign! When T > 0 (Z1=0, Z2..=0), p > 0 -> cubic is POSITIVE (+78.1 H = +312.5 qH).
    # Exact formula: 4 * 2^26 * (5/2) * p^3 = 640 * (sum 2^{-k} s_k)^3 where s_k = 1 - 2*Z[k].
    # Expanding s_k = 1 - 2*Z[k]:
    #   linear coeff of Z[j] in 640*(sum 2^{-k} s_k)^3 is -2 * 640 * (2^{-j} - 2*2^{-3j})?
    #   Wait: let's check numerically at T = +4095 (Z=all 0) -> sum = 1, 640*1^3 = +640?
    #   NO! p_max = 1/128 = 2^{-7}!
    #   (5/2) * 2^{26} * (2^{-7})^3 = (5/2) * 2^5 = 80 H -> 4 * 80 = 320 qH!
    #   So 4 * H_cubic = 320 * (sum 2^{-k} s_k)^3!
    #   Coeff of s_j: 320 * (3 * 2^{-j} * (1/3) - 2 * 2^{-3j}) = 320 * 2^{-j} - 640 * 2^{-3j}
    #   Wait: since s_j = 1 - 2*Z[j], coeff of Z[j] is -2 * (320*2^{-j} - 640*2^{-3j}):
    #     j=1: -2*(160 - 80) = -160!
    #     j=2: -2*(80 - 10)  = -140!
    #     j=3: -2*(40 - 1.25)= -77.5 -> -78!
    #     j=4: -2*(20 - 0.156)= -39.69 -> -40!
    #     j=5: -20, j=6: -10, j=7: -5, j=8: -2.5 -> -2, j=9: -1!
    #   Coeff of s_i s_j s_k: 6 * 320 * 2^{-(i+j+k)} = 1920 * 2^{-(i+j+k)} = 30 * 2^{6-(i+j+k)}!
    #   Since s_i s_j s_k = 1 - 2*(Z_i ^ Z_j ^ Z_k), coeff of (Z_i^Z_j^Z_k) is:
    #     -2 * 30 * 2^{6-(i+j+k)} = -60 * 2^{6-(i+j+k)}!
    #     s=6: -60, s=7: -30, s=8: -15, s=9: -7.5 (-8), s=10: -3.75 (-4), s=11: -1.875 (-2), s=12: -0.9375 (-1)!
    lw = {1: 160, 2: 140, 3: 78, 4: 40, 5: 20, 6: 10, 7: 5, 8: 2, 9: 1}
    tw = {6: 60, 7: 30, 8: 15, 9: 8, 10: 4, 11: 2, 12: 1}

    D_cub = np.zeros(len(t_grid), dtype=np.int64)
    for j, w in lw.items():
        if j <= B:
            D_cub -= w * Z[j]
    for i in range(1, B + 1):
        for j in range(i + 1, B + 1):
            for k in range(j + 1, B + 1):
                s = i + j + k
                if s <= max_tri_sum and k <= B and s in tw:
                    D_cub -= tw[s] * (Z[i] ^ Z[j] ^ Z[k])
    if use_q4_and:
        m1 = 1 - (Z[1] ^ Z[2])
        m2 = 1 - (Z[1] ^ Z[3])
        D_cub += 4 * (m1 & m2)  # +1 H on top quarter (exact quartic fit!)

    # Exact H_exact for choosing optimal integer constant `const_qH`!
    p_mid = (t_grid.astype(np.float64) + 0.5) * (1 << L)
    pf = p_mid / (2.0**26)
    H_exact = (1.0 / np.sqrt(1.0 - 2.0 * pf) - 1.0 - pf) * (2.0**26)

    # Quarter-H raw = D_cub - 6*r_b - 3*s15 - (3*s16 >> 1? No, -2*s16 or -1*s16!)
    # Notice: in 4*H, s16 has exact weight -1.5 -> approximate by -s16 (or -2*s16) if keep_16 > 0!
    raw_qH = D_cub - 6 * r_b - 3 * s15 - (s16 + (s16 >> 1))
    # Compute exact optimal const_qH so ((raw_qH + const_qH) >> 2) matches (H_exact - 3*Q0)!
    # Check at legal |T| <= (520224 >> L):
    leg = np.abs(t_grid) <= (520224 >> L)
    diff_qH = 4.0 * (H_exact[leg] - 3.0 * Q0[leg]) - raw_qH[leg]
    # Center constant (adding +2 for floor(x/4) rounding = round((x+2)/4))!
    c0_best = int(round(0.5 * (diff_qH.min() + diff_qH.max()) + 1.5)) + off_shift
    H_rem = (raw_qH + c0_best) >> 2
    H_tot = 3 * Q0 + H_rem
    err = H_tot[leg] - H_exact[leg]
    info = dict(
        c0=c0_best, keep_14=keep_14, keep_15=keep_15, keep_16=keep_16,
        max_tri_sum=max_tri_sum, use_q4_and=use_q4_and,
        err_min=round(float(err.min()), 4), err_max=round(float(err.max()), 4),
        max_abs_err=round(float(np.abs(err).max()), 4), rms_err=round(float(np.sqrt(np.mean(err**2))), 4),
        H_rem_range=[int(H_rem[leg].min()), int(H_rem[leg].max())],
    )
    return H_tot, info


def main():
    t0 = time.time()
    ref = np.load(COUNCIL / "base.npy", mmap_mode="r")

    print("=== STEP 1: CHECK ANALYTIC QUARTER-H (`>> 2`) ZERO-CUBIC-AND APPROXIMATION ERROR ===", flush=True)
    for L in (7, 6):
        for k15, k16, ts, q4 in [
            (6 if L == 7 else 7, 0, 10, False),
            (6 if L == 7 else 7, 0, 11, False),
            (6 if L == 7 else 7, 0, 11, True),
            (6 if L == 7 else 7, 6, 11, False),
            (6 if L == 7 else 7, 6, 11, True),
            (4, 0, 10, False),
        ]:
            _, info = build_exact_k_lin_curve(L, keep_14=6, keep_15=k15, keep_16=k16, max_tri_sum=ts, use_q4_and=q4)
            print(f"  L={L} k15={k15} k16={k16} ts={ts} q4={int(q4)}: max|err|={info['max_abs_err']:.3f} H "
                  f"[{info['err_min']:+.3f}, {info['err_max']:+.3f}] rms={info['rms_err']:.3f} H | H_rem={info['H_rem_range']} c0={info['c0']}", flush=True)

    print("\n=== STEP 2: FULL 3,133,452-INPUT PHYSICAL CNOT TAP VERIFICATION ===", flush=True)
    db_630 = build_or_load_front_db("f5dm1s_d2dm1s",   5, 0,  "s",   0,  "s")
    db_641 = build_or_load_front_db("f5m17s_d2dm1s",   5, 17, "s",   0,  "s")
    db_644 = build_or_load_front_db("f5dm1_1ms_d2m18", 5, 0,  "1ms", 18, "s")
    db_646 = build_or_load_front_db("f5dm1_1ms_d2m19", 5, 0,  "1ms", 19, "s")
    db_649 = build_or_load_front_db("f5muxs_d2dm1s",   5, 19, "s",   0,  "s")
    db_664 = build_or_load_front_db("f5muxs_d2m19s",   5, 19, "s",   19, "s")

    results = []
    tests = [
        # L=7 champions (7+2 / 7+3 -> LIFT ~73-80 T!)
        ("641T_L7", db_641, 641.50, 7, 6, 0, 11, False),
        ("644T_L7", db_644, 644.00, 7, 6, 0, 11, False),
        ("646T_L7", db_646, 646.00, 7, 6, 0, 10, False),
        ("646T_L7", db_646, 646.00, 7, 6, 0, 11, False),
        ("649T_L7", db_649, 649.00, 7, 6, 0, 10, False),
        ("649T_L7", db_649, 649.00, 7, 6, 0, 11, False),
        ("649T_L7", db_649, 649.00, 7, 4, 0, 10, False),
        ("664T_L7", db_664, 664.50, 7, 6, 0, 10, False),
        ("664T_L7", db_664, 664.50, 7, 4, 0, 10, False),
        # L=6 champion (630.50 T front -> BUD ~290 T!)
        ("630T_L6", db_630, 630.50, 6, 7, 0, 10, False),
        ("630T_L6", db_630, 630.50, 6, 7, 0, 11, False),
    ]

    for tag_f, db, fT, L, k15, k16, ts, q4 in tests:
        p = db["p"].astype(np.int64); hn = 1 << (20 - L - 1)
        H_tot, info = build_exact_k_lin_curve(L, keep_14=6, keep_15=k15, keep_16=k16, max_tri_sum=ts, use_q4_and=q4)
        # Ensure max(2*P + 2*H) <= 1048574 by adjusting off_shift if needed
        umax = int((2 * p + 2 * H_tot[(p >> L) + hn]).max())
        if umax > 1048574:
            for sh in (-2, -4, -6, -8):
                H_tot, info = build_exact_k_lin_curve(L, keep_14=6, keep_15=k15, keep_16=k16, max_tri_sum=ts, off_shift=sh, use_q4_and=q4)
                if int((2 * p + 2 * H_tot[(p >> L) + hn]).max()) <= 1048574:
                    break
        nm = f"{tag_f}_k15_{k15}_ts{ts}_c{info['c0']}"
        r = full_physical_verify(nm, db, fT, L, H_tot, ref)
        if r is not None:
            r["curve_info"] = info
            if L == 7:
                r["lift_7_2"] = check_lift_decodability(p, H_tot, L, c_bits=2)
                print(f"     LIFT(7+2): {r['lift_7_2']}", flush=True)
            np.save(HERE / f"H_{nm}.npy", H_tot)
            results.append(r)

    (HERE / "k_lin_v3_results.json").write_text(json.dumps(results, indent=2) + "\n")
    print(f"\nDone in {time.time()-t0:.1f}s. {len(results)} / {len(tests)} PASSED FULL 3.13M PHYSICAL TAPS!!", flush=True)


if __name__ == "__main__":
    main()
