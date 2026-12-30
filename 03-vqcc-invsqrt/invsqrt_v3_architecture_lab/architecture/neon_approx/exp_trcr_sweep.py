# SPDX-License-Identifier: Apache-2.0
"""Executable bounded experiment: Triple-Residual Continued Root (TRCR-3/4, alpha=3)
across m in {5, 6, 7} tested against the exact official 64-bit invsqrt contract
on all 3,133,452 legal inputs x in [1, 3133452].
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
import numpy as np
from scipy.optimize import linprog

MAX_X = 3133452
MASK64 = (1 << 64) - 1
CHUNK = 131072


def reference_chunk(xs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact official reference_values from verify_submission_invsqrt.py."""
    num = 1 << 130
    rs = [math.isqrt(num // int(x)) for x in xs.tolist()]
    target = np.array([((r + 1) >> 1) & MASK64 for r in rs], dtype=np.uint64)
    tol = np.array([r >> 25 for r in rs], dtype=np.int64)
    return target, tol


def norm_root_m(x: np.ndarray, m: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Normalize x -> N = 4^k x in [2^20, 2^22), compute m-bit root prefix q in [2^m, 2^(m+1)-1],
    odd divisor d = 2q+1, center c = 2^(9-m)*d, and exact Delta = N - c^2."""
    n = x.astype(np.int64).copy()
    k = np.zeros(len(x), dtype=np.int64)
    for _ in range(11):
        sh = n < (1 << 20)
        n = np.where(sh, n << 2, n)
        k += sh
    # Exact m-bit root prefix: floor(sqrt(N) / 2^(10-m))
    # Since sqrt(N) in [2^10, 2^11), q = floor(sqrt(N) / 2^(10-m)) in [2^m, 2^(m+1)-1].
    # Use integer square root on n >> (2*(10-m))
    sh_r = 2 * (10 - m)
    npr = n >> sh_r
    q = np.array([math.isqrt(int(v)) for v in npr.tolist()], dtype=np.int64)
    d = 2 * q + 1
    c = d << (9 - m)
    delta = n - c * c
    return k, n, q, delta


def build_reference_all() -> tuple[np.ndarray, np.ndarray]:
    """Tabulate official target and tol for x in [1, MAX_X] (~50 MiB total)."""
    target = np.empty(MAX_X, dtype=np.uint64)
    tol = np.empty(MAX_X, dtype=np.int64)
    for start in range(1, MAX_X + 1, CHUNK):
        stop = min(MAX_X + 1, start + CHUNK)
        xs = np.arange(start, stop, dtype=np.int64)
        t_c, tol_c = reference_chunk(xs)
        target[start - 1 : stop - 1] = t_c
        tol[start - 1 : stop - 1] = tol_c
    return target, tol


def trcr_ideal_eval(target_all: np.ndarray, tol_all: np.ndarray,
                    m: int, y_bits: int = 25, ho_bits: int = 5, use_ho: bool = True,
                    scale_num: int = 3, scale_den: int = 4) -> dict:
    """Evaluate exact-arithmetic TRCR (alpha=3):
        W = sqrt(c^2 + 3*Delta) - c
        z = W / (3*c) = W / (3 * 2^(9-m) * d)
        3*z = W / (2^(9-m) * d)
        h_exact(3z) = 3 * (1/sqrt(1 + 2z + 3z^2) - (1 - z)) = 6 z^3 - 15 z^4 + ...
        Y_hat = round( (scale_num / scale_den) * 2^(y_bits + 10) * (1/3) * (3 - 3z + h_table(3z)) / c * ... )
    Specifically for scale_num/scale_den = 3/4, y_bits = 25:
        Y_hat = floor( (3 * 2^(26) + U) / (2 * d) * 2^7 )  [or generalized by m]
    Wait: 1/sqrt(N) = (1 / (3 * c)) * (3 - 3z + h(3z)).
    And 2^k / sqrt(N) = 2^k * (4/3) * [ (3/4) / sqrt(N) ].
    Let Y_hat approximate (3/4) * 2^(y_bits + 10) / sqrt(N) in [0.75 * 2^(y_bits-1), 1.5 * 2^(y_bits-1)).
    Then phase = (4/3) * 2^(-y_bits - 10) * (Y_hat << k) turns!
    Check: for y_bits=25, phase = (4/3) * 2^-35 * (Y_hat << k) turns.
    Since Y_hat < 1.5 * 2^24 and k <= 9 (for x >= 4), Y_hat << k < 1.5 * 2^33 < 2^34 -> 34 bits (0..33)!
    """
    # Step 1: build optimal 1D HO table on quantized 3z (using top ho_bits of signed 3z)
    # Max |3z| <= 3 * 2^(9-m) / 1024 * 1.03 = 3 * 2^(-m-1) * 1.03
    # Let Z_int represent -3z in fixed point: Z_int = round(-3z * 2^S_z)
    # Wait: scale so |Z_int| < 2^(W_z - 1) where W_z = 26 - m (19 bits at m=7, 20 at m=6, 21 at m=5).
    # Actually let U_scale = 2^27 (like key13, where 3*2^27 is the base numerator!).
    # Exact numerator before dividing by d:
    #   (3/4) * 2^(y_bits + 10) / sqrt(N) = (3/4) * 2^(y_bits + 10) / (2^(9-m) * d) * (1/3) * (3 - 3z + h(3z))
    #                                     = 2^(y_bits + m - 1) * (3 - 3z + h(3z)) / d
    # Check m=7, y_bits=25: 2^(25+7-1) / d = 2^31 / d.
    # For d=257: 3 * 2^31 / 257 = 25,067,900 < 1.5 * 2^24 (25,165,824)!
    # For d=511: 3 * 2^31 / 511 = 12,607,535 > 0.75 * 2^24 (12,582,912)!
    # Check! Notice 2^31 = 2^24 * 2^7, so MAIN computes 18 integer bits + 7 tail bits = 25 bits,
    # dividing (3 * 2^24 + U_m7) by d, then 7 tail bits! Wait: in key13, U was in units of 2^-27 of 1,
    # here 3 - 3z has 3 at 3 * 2^24 (Wait: to have U_m7 have 20 bits like key13, scale numerator by 2^26 or 2^27:
    # 3 * 2^25 / d at d=257 is 391,685 (19 bits), + 6 tail bits = 25 bits!).

    # First check ideal continuous + quantized table error on all x >= 4 (x=1,2,3 handled as special NORM constants like key13)
    # Build table for h_3(u) = 3 * (1/sqrt(1 - 2u/3 + u^2/3) - (1 + u/3)) where u = -3z in [-3*2^(-m), +3*2^(-m)].
    # Check sign: z = W/(3c), delta = 2z + 3z^2. Let u = -3z, so z = -u/3.
    # Then 1 + delta = 1 - 2u/3 + u^2/3, and 3/sqrt(1+delta) = 3 + u + h_3(u).
    u_lim = 3.2 * (2.0 ** (-(m + 1)))  # slightly above max |3z|
    # Use signed bin grid of size 2^ho_bits covering [-u_bound, +u_bound) with power-of-2 step!
    # Choose power-of-2 u_bound >= max |3z|:
    # m=7: max |3z| = 0.01172 -> u_bound = 2^-6 = 0.015625!
    # m=6: max |3z| = 0.02344 -> u_bound = 2^-5 = 0.03125!
    # m=5: max |3z| = 0.04688 -> u_bound = 2^-4 = 0.0625!
    u_bound = 2.0 ** (-(m - 1))
    n_bins = 1 << ho_bits
    bin_w = (2.0 * u_bound) / n_bins
    # Midpoint of bin idx in [0, n_bins-1]: u_mid = -u_bound + (idx + 0.5) * bin_w
    idx_grid = np.arange(n_bins)
    u_mid = -u_bound + (idx_grid + 0.5) * bin_w
    z_mid = -u_mid / 3.0
    h_table_float = 3.0 / np.sqrt(1.0 + 2.0 * z_mid + 3.0 * z_mid * z_mid) - (3.0 + u_mid)
    # Quantize h_table to units of 2^-26 (relative to 3, i.e., 2^-24.4 relative to 1)
    # Actually quantize in units of the numerator LSB: let num = 3 * 2^25 + U, so 1 ULP of U is 2^-25 of 1 (2^-26.58 of 3)
    num_shift = 26  # 3 * 2^26 + U_int; for m=7: d=257 -> 3*2^26 / 257 = 783,371 (20 bits + 5 tail = 25 bits!)
    h_table_int = np.rint(h_table_float * (1 << num_shift)).astype(np.int64) if use_ho else np.zeros(n_bins, dtype=np.int64)

    # Ideal phase angle per unit of Y_hat << k: (4/3) * 2^(-y_bits - 10) turns = (4/3) * 2^(64 - y_bits - 10) ticks
    # Check exact tick step for y_bits=25: (4/3) * 2^29 ticks!
    # Wait: for x >= 4, k <= 9, Y_hat in [0.75*2^(y_bits-1), 1.5*2^(y_bits-1)),
    # Y_hat << k < 1.5 * 2^(y_bits - 1 + 9) = 1.5 * 2^(y_bits + 8).
    # For y_bits = 25: Y_hat << k < 1.5 * 2^33 < 2^34 -> bits 0..33 (34 bits)!
    # For y_bits = 26: Y_hat << k < 1.5 * 2^34 < 2^35 -> bits 0..34 (35 bits)!
    step_num = 1 << (64 - y_bits - 8)  # 4 * 2^(64 - y_bits - 10)
    # Exact rounded angles for each bit j: round( (4/3) * 2^(64 - y_bits - 10 + j) )
    n_rot = y_bits + 9  # 34 for y_bits=25, 35 for y_bits=26
    ang_base = np.array([((step_num << j) + 1) // 3 for j in range(n_rot)], dtype=np.uint64)

    worst_ratio = -1.0
    worst_x = 0
    min_slack = 1 << 62
    n_fail = 0
    max_abs_u = 0.0
    max_abs_h_int = int(np.max(np.abs(h_table_int)))

    # Collect tight rows for LP check
    tight_xs = []
    tight_ws = []
    tight_errs = []
    tight_tols = []

    for start in range(4, MAX_X + 1, CHUNK):
        stop = min(MAX_X + 1, start + CHUNK)
        xs = np.arange(start, stop, dtype=np.int64)
        target = target_all[start - 1 : stop - 1]
        tol = tol_all[start - 1 : stop - 1]
        k, n, q, delta = norm_root_m(xs, m)
        d = 2 * q + 1
        c = (d << (9 - m)).astype(np.float64)
        # Exact W = sqrt(c^2 + 3*delta) - c
        w_exact = np.sqrt(c * c + 3.0 * delta.astype(np.float64)) - c
        u_exact = -w_exact / (c / 1.0)  # u = -3z = -W/c
        max_abs_u = max(max_abs_u, float(np.max(np.abs(u_exact))))

        # Quantize u to bin index
        b_idx = np.floor((u_exact + u_bound) / bin_w).astype(np.int64)
        b_idx = np.clip(b_idx, 0, n_bins - 1)
        h_val = h_table_int[b_idx]

        # Ideal quantized U_int = round(u_exact * 2^num_shift) + h_val
        u_int = np.rint(u_exact * (1 << num_shift)).astype(np.int64) + h_val

        # Exact rounded division by d to get y_bits-bit Y_hat:
        # Target Y_hat = 2^(y_bits + m - 1) * (3 + u + h) / d
        #              = (3 * 2^num_shift + u_int) * 2^(y_bits + m - 1 - num_shift) / d
        sh = y_bits + m - 1 - num_shift
        num_val = (3 << num_shift) + u_int
        if sh >= 0:
            # Round to nearest integer
            y_hat = ((num_val << sh) + (d >> 1)) // d
        else:
            denom = d << (-sh)
            y_hat = (num_val + (denom >> 1)) // denom

        w_shift = y_hat << k
        # Compute phase from bit-decomposed nominal angles
        # Using exact rational (4/3)*2^(64-y_bits-10) * w_shift:
        # Note: sum_j ((w_shift >> j) & 1) * ang_base[j]
        # Let's compute exact bit-wise phase mod 2^64!
        phase = np.zeros(len(xs), dtype=np.uint64)
        for j in range(n_rot):
            phase += (((w_shift >> j) & 1).astype(np.uint64)) * ang_base[j]

        err = (phase - target).view(np.int64)
        used = np.abs(err)
        slack = tol - used
        bad = slack <= 0
        n_fail += int(np.sum(bad))
        cur_min = int(np.min(slack))
        if cur_min < min_slack:
            min_slack = cur_min
        ratios = used / tol
        idx_max = int(np.argmax(ratios))
        if float(ratios[idx_max]) > worst_ratio:
            worst_ratio = float(ratios[idx_max])
            worst_x = int(xs[idx_max])

    # Compute rotation cost if passing
    if min_slack > 0:
        eps = math.pi * min_slack / (2**64 * n_rot)
        c_rot = (n_rot / 4.0) * (0.56 * math.log2(1.0 / eps) + 5.3)
    else:
        c_rot = float('inf')

    return dict(
        m=m, y_bits=y_bits, ho_bits=ho_bits, use_ho=use_ho, n_rot=n_rot,
        max_abs_3z=round(max_abs_u, 6), max_abs_h_int=max_abs_h_int,
        n_fail=n_fail, min_slack_ticks=min_slack,
        worst_ratio=round(worst_ratio, 6), worst_x=worst_x,
        c_rot_nominal=round(c_rot, 4) if math.isfinite(c_rot) else None,
    )


def main():
    t0 = time.time()
    configs = [
        # (m, y_bits, ho_bits, use_ho)
        (7, 25, 4, False),  # ZERO HO table at all! Pure alpha=3!
        (7, 25, 3, True),
        (7, 25, 4, True),
        (7, 26, 4, False),
        (7, 26, 4, True),
        (6, 25, 4, True),
        (6, 25, 5, True),
        (6, 25, 6, True),
        (6, 26, 5, True),
        (5, 25, 5, True),
        (5, 25, 6, True),
        (5, 25, 7, True),
        (5, 26, 6, True),
    ]
    target_all, tol_all = build_reference_all()
    print(f"Reference tabulated in {time.time()-t0:.2f}s", flush=True)
    results = []
    for m, yb, hb, uho in configs:
        t1 = time.time()
        r = trcr_ideal_eval(target_all, tol_all, m, yb, hb, uho)
        r['elapsed_s'] = round(time.time() - t1, 2)
        results.append(r)
        print(json.dumps(r), flush=True)
    out = Path(__file__).resolve().parent / "trcr_ideal_sweep.json"
    out.write_text(json.dumps(dict(total_s=round(time.time() - t0, 2), results=results), indent=2) + "\n")
    print(f"Saved {out} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
