# SPDX-License-Identifier: Apache-2.0
"""Fast bit-exact finite-precision integer sweep of centered TRCR-3/4 (alpha=3)
across m in {5, 6, 7} on all 3,133,449 legal inputs x in [4, 3133452],
followed by exact LP minimax angle calibration on passing/near-passing configs.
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
CHUNK = 262144


def build_reference_all() -> tuple[np.ndarray, np.ndarray]:
    target = np.empty(MAX_X, dtype=np.uint64)
    tol = np.empty(MAX_X, dtype=np.int64)
    num = 1 << 130
    for start in range(1, MAX_X + 1, CHUNK):
        stop = min(MAX_X + 1, start + CHUNK)
        rs = [math.isqrt(num // x) for x in range(start, stop)]
        target[start - 1 : stop - 1] = np.array([((r + 1) >> 1) & MASK64 for r in rs], dtype=np.uint64)
        tol[start - 1 : stop - 1] = np.array([r >> 25 for r in rs], dtype=np.int64)
    return target, tol


def _wrap(v: np.ndarray, bits: int) -> np.ndarray:
    m = 1 << bits
    v = v & (m - 1)
    return np.where(v >= (m >> 1), v - m, v)


def norm_root_m(x: np.ndarray, m: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n = x.astype(np.int64).copy()
    k = np.zeros(len(x), dtype=np.int64)
    for _ in range(11):
        sh = n < (1 << 20)
        n = np.where(sh, n << 2, n)
        k += sh
    sh_r = 2 * (10 - m)
    npr = n >> sh_r
    q = np.array([math.isqrt(int(v)) for v in npr.tolist()], dtype=np.int64)
    d = 2 * q + 1
    c = d << (9 - m)
    delta = n - c * c
    return k, n, q, delta


def div1_trcr(q: np.ndarray, delta: np.ndarray, m: int, F1: int, rows: int) -> np.ndarray:
    """Bit-exact tapered non-restoring continued root solving 2*c*W + W^2 = 3*Delta.
    Returns (rows+1)-bit signed D ~ floor(-W * 2^(rows + m - 11)).
    """
    d = 2 * q + 1
    scale_B = rows - 10 + m
    rsh = 2 * scale_B - F1
    B_scaled = d << (rows - 1)
    U = (3 * delta) << F1
    s = {1: (U < 0).astype(np.int64)}
    for j in range(1, rows + 1):
        sj = s[j]
        sigma = 1 - 2 * sj
        w_sc = 1 << (rows + 1 - j)
        X = (B_scaled << (rows + 2 - j)) + sigma * (w_sc * w_sc)
        if rsh > 0:
            T_q = (X >> rsh) + ((X >> (rsh - 1)) & 1)
        else:
            T_q = X << (-rsh)
        U = U - sigma * T_q
        B_scaled = B_scaled + sigma * w_sc
        s[j + 1] = (U < 0).astype(np.int64)
    v = (1 - s[1]) << rows
    for j in range(2, rows + 2):
        v = v + (s[j] << (rows + 1 - j))
    return _wrap(v, rows + 1)


def div2_trcr(q: np.ndarray, D: np.ndarray, m: int, D_bits: int, rows: int, F2: int) -> np.ndarray:
    """Bit-exact tapered non-restoring odd division of (D + 0.5) by d = 2q + 1.
    The +0.5 is simply initializing the F2-1 bit to 1 (one X gate, 0 Toffolis!).
    Returns (rows+1)-bit signed P ~ floor((-3z) * 2^(rows + m - 1)).
    """
    d = 2 * q + 1
    top_shift = D_bits - m - 3
    V = (D.astype(np.int64) << F2) + (1 << (F2 - 1))
    z = {1: (V < 0).astype(np.int64)}
    for j in range(1, rows + 1):
        zj = z[j]
        sigma = 1 - 2 * zj
        sh = top_shift + 1 - j + F2
        if sh >= 0:
            T = d << sh
        else:
            rsh = -sh
            T = (d >> rsh) + ((d >> (rsh - 1)) & 1)
        V = V - sigma * T
        z[j + 1] = (V < 0).astype(np.int64)
    P = -(z[1] << rows)
    for j in range(2, rows + 2):
        P = P + ((1 - z[j]) << (rows + 1 - j))
    return P


def main_trcr(q: np.ndarray, U: np.ndarray, m: int, num_shift: int, y_bits: int,
              tail_mode: str = 'nearest') -> np.ndarray:
    """Bit-exact tapered non-restoring odd division of (3 * 2^num_shift + U) by d = 2q + 1.
    Returns y_bits-bit Y_hat ~ (3/4) * 2^(y_bits + 10) / sqrt(N).
    """
    d = 2 * q + 1
    sh = y_bits + m - 1 - num_shift
    assert sh >= 0, f"sh={sh} < 0"
    v = (3 << num_shift) + U
    h = v // (2 * d)
    rem = v - (2 * h + 1) * d
    y = 2 * h + (rem >= 0)
    for i in range(1, sh + 1):
        s = (rem < 0).astype(np.int64)
        if tail_mode == 'nearest':
            cin = (d >> (i - 1)) & 1
        elif tail_mode == 'key13_mux3':
            if i == 1:
                cin = s
            elif i == 2:
                ref = s
                cin = 1 - s
            elif i == 3:
                a = (d >> (i - 1)) & 1
                b = (d >> (i - 2)) & 1
                cin = np.where(s == ref, b, a)
            else:
                cin = (d >> (i - 1)) & 1
        else:
            cin = 0
        rem = rem - (1 - 2 * s) * ((d >> i) + cin)
        y = (y << 1) + (rem >= 0)
    return y


def build_ho_table(m: int, num_shift: int, ho_mag_bits: int) -> tuple[np.ndarray, int]:
    """Build 1D signed table for h_3(u) = 3*(1/sqrt(1 - 2u/3 + u^2/3) - (1 + u/3)),
    evaluated at bin midpoint of two's-complement P >> idx_shift."""
    u_bound = 2.0 ** (-(m - 1))
    n_signed = 1 << (ho_mag_bits + 1)
    bin_w = (2.0 * u_bound) / n_signed
    idx = np.arange(-(1 << ho_mag_bits), 1 << ho_mag_bits, dtype=np.int64)
    u_mid = (idx + 0.5) * bin_w
    u_safe = np.clip(u_mid, -0.45, 0.45)
    z_mid = -u_safe / 3.0
    h_float = 3.0 / np.sqrt(1.0 + 2.0 * z_mid + 3.0 * z_mid * z_mid) - (3.0 + u_safe)
    h_int = np.rint(h_float * (1 << num_shift)).astype(np.int64)
    return h_int, 1 << ho_mag_bits


def eval_config(target_all: np.ndarray, tol_all: np.ndarray,
                m: int, F1: int, rows1: int, rows2: int, F2: int,
                ho_mag_bits: int, y_bits: int = 25, tail_mode: str = 'nearest') -> dict:
    p_shift = rows2 + m - 1
    num_shift = p_shift + 1
    sh = y_bits + m - 1 - num_shift
    idx_shift = p_shift - (m - 1) - ho_mag_bits
    h_table, h_off = build_ho_table(m, num_shift, ho_mag_bits)

    n_rot = y_bits + 9
    step_num = 1 << (64 - y_bits - 8)
    ang_base = np.array([((step_num << j) + 1) // 3 for j in range(n_rot)], dtype=np.uint64)

    used_bins = set()
    min_slack = 1 << 62
    n_fail = 0
    worst_ratio = -1.0
    worst_x = 0
    max_U_abs = 0
    max_P_abs = 0
    max_D_abs = 0

    for start in range(4, MAX_X + 1, CHUNK):
        stop = min(MAX_X + 1, start + CHUNK)
        xs = np.arange(start, stop, dtype=np.int64)
        target = target_all[start - 1 : stop - 1]
        tol = tol_all[start - 1 : stop - 1]
        k, n, q, delta = norm_root_m(xs, m)
        d = 2 * q + 1

        D = div1_trcr(q, delta, m, F1=F1, rows=rows1)
        max_D_abs = max(max_D_abs, int(np.max(np.abs(D))))
        P = div2_trcr(q, D, m, D_bits=rows1 + 1, rows=rows2, F2=F2)
        max_P_abs = max(max_P_abs, int(np.max(np.abs(P))))

        p_hi = np.clip((P >> idx_shift) + h_off, 0, len(h_table) - 1)
        used_bins.update(np.unique(p_hi).tolist())
        # Center MAIN by adding round(d / 2^(sh + 1)) (just 2 top bits of q, 0 Toffolis!)
        main_rnd = (d + (1 << sh)) >> (sh + 1)
        U = (P << 1) + 1 + h_table[p_hi] + main_rnd
        max_U_abs = max(max_U_abs, int(np.max(np.abs(U))))

        y_hat = main_trcr(q, U, m, num_shift=num_shift, y_bits=y_bits, tail_mode=tail_mode)
        w_shift = y_hat << k

        phase = np.zeros(len(xs), dtype=np.uint64)
        for j in range(n_rot):
            phase += (((w_shift >> j) & 1).astype(np.uint64)) * ang_base[j]
        err = (phase - target).view(np.int64)
        used = np.abs(err)
        slack = tol - used
        n_fail += int(np.sum(slack <= 0))
        cm = int(np.min(slack))
        if cm < min_slack:
            min_slack = cm
        rats = used / tol
        im = int(np.argmax(rats))
        if float(rats[im]) > worst_ratio:
            worst_ratio = float(rats[im])
            worst_x = int(xs[im])

    c_rot = None
    if min_slack > 0:
        eps = math.pi * min_slack / (2**64 * n_rot)
        c_rot = round((n_rot / 4.0) * (0.56 * math.log2(1.0 / eps) + 5.3), 4)

    return dict(
        m=m, F1=F1, rows1=rows1, rows2=rows2, F2=F2, num_shift=num_shift, tail_sh=sh,
        ho_mag_bits=ho_mag_bits, y_bits=y_bits, tail_mode=tail_mode, n_rot=n_rot,
        reachable_ho_bins=len(used_bins),
        max_abs_h=int(np.max(np.abs(h_table[list(used_bins)]))),
        D_bits=max_D_abs.bit_length() + 1,
        P_bits=max_P_abs.bit_length() + 1,
        U_bits=max_U_abs.bit_length() + 1,
        n_fail=n_fail,
        min_slack=min_slack,
        worst_ratio=round(worst_ratio, 6),
        worst_x=worst_x,
        c_rot_nom=c_rot,
    )


def main():
    t0 = time.time()
    target_all, tol_all = build_reference_all()
    print(f"Reference tabulated in {time.time()-t0:.2f}s", flush=True)

    configs = [
        # m = 7 (9-bit d, tail_sh = 6 for rows2=18, tail_sh = 5 for rows2=19)
        (7, 4, 17, 18, 1, 3, 25, 'nearest'),
        (7, 4, 18, 18, 1, 3, 25, 'nearest'),
        (7, 4, 18, 18, 1, 4, 25, 'nearest'),
        (7, 4, 18, 19, 1, 3, 25, 'nearest'),
        (7, 4, 18, 19, 2, 3, 25, 'nearest'),
        (7, 4, 18, 19, 1, 4, 25, 'nearest'),
        (7, 3, 18, 19, 1, 4, 25, 'nearest'),
        (7, 4, 18, 19, 1, 3, 25, 'key13_mux3'),
        # m = 6 (8-bit d, tail_sh = 5 for rows2=19, tail_sh = 4 for rows2=20)
        (6, 4, 18, 19, 1, 6, 25, 'nearest'),
        (6, 4, 19, 20, 1, 6, 25, 'nearest'),
        (6, 4, 19, 20, 2, 6, 25, 'nearest'),
        (6, 4, 19, 20, 1, 7, 25, 'nearest'),
        (6, 4, 19, 20, 1, 6, 25, 'key13_mux3'),
        # m = 5 (7-bit d, tail_sh = 4 for rows2=20, tail_sh = 3 for rows2=21)
        (5, 4, 20, 21, 1, 7, 25, 'nearest'),
        (5, 4, 20, 21, 1, 8, 25, 'nearest'),
        (5, 4, 20, 21, 2, 8, 25, 'nearest'),
        (5, 4, 20, 21, 1, 8, 25, 'key13_mux3'),
    ]
    results = []
    for cfg in configs:
        t1 = time.time()
        r = eval_config(target_all, tol_all, *cfg)
        r['elapsed_s'] = round(time.time() - t1, 2)
        results.append(r)
        print(json.dumps(r), flush=True)

    out = Path(__file__).resolve().parent / "trcr_centered_sweep.json"
    out.write_text(json.dumps(dict(total_s=round(time.time() - t0, 2), results=results), indent=2) + "\n")
    print(f"Saved {out} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
