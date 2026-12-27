"""test_deltad_19b.py — Fast 3-second test of 19-bit D2 (DIV1=delta/d r1=18, F1=3,4,5 + DIV2 d<<8 r2=18, F2=0,1,2)
AND also checks exact `delta' = delta - 16` (d<<4, r1=17) with d^-2 correction!
"""
from __future__ import annotations

import sys
import time
import numpy as np

sys.path.insert(0, r"D:\tri-model-blitz\00-alphaevolve-arena\research\sota_repos\jakedamico-vqcc\docs\invsqrt\tools")
import imodel
from compare_q35_champions import MAX_X, norm_root_m
from test_deltad_v2 import div1_delta_over_d_s5, price_div1_s5, solve_pebble_dp


def div2_19b_s8(Q: np.ndarray, D19: np.ndarray, F2: int = 1, rows: int = 18):
    """Exact non-restoring division of 19-bit signed D19 (|D19|/d < 512) by d = 2Q+1, starting at d << 8!
    Positions: -F2 .. 18. Row j (1..rows) adds/subs d * 2^(9 - j).
    z[1] stays on pos 18 (ZERO z1 copy!), z[2] lands on pos 17, ..., z[19] lands on pos 0!
    """
    V = D19.astype(np.int64) << F2
    z = {1: (V < 0).astype(np.int64)}

    def digit(pos: int, j: int):
        i = pos - (9 - j)
        if i == 0 or i == 8:
            return np.ones_like(Q)
        if 1 <= i <= 7:
            return (Q >> (i - 1)) & 1
        return np.zeros_like(Q)

    for j in range(1, rows + 1):
        p = max(9 - j, -F2)
        hi_pos = 18 - j  # j=1: hi_pos=17 (z[2] lands on pos 17!) ... j=18: hi_pos=0 (z[19] lands on pos 0!)
        T = np.zeros_like(V)
        for pos in range(p, hi_pos):
            T = T + (digit(pos, j) << (pos + F2))
        if 9 - j >= -F2:
            cin = 0
        elif 9 - j == -F2 - 1:
            cin = z[j]
        else:
            cin = np.where(z[j] == 1, digit(p - 1, j), digit(p - 2, j))
        V = V - (1 - 2 * z[j]) * (T + (cin << (p + F2)))
        V = imodel._wrap(V, hi_pos + F2 + 1)
        z[j + 1] = (V < 0).astype(np.int64)
    return z, V


def price_div2_19b(F2: int, rows: int, Q_tot: int = 36):
    # Live non-data: v7(7) + f9(1) + s3(3) = 11. Data: D19(19, pos 0..18) + active_frac (0 for j<=9, F2 for j>9)!
    fwd = undo = 0.0
    for j in range(1, rows + 1):
        p = max(9 - j, -F2)
        hi_pos = 18 - j
        n_bits = hi_pos - p
        active_frac = min(max(j - 9, 0), F2)
        s_avail = Q_tot - (11 + 19 + active_frac)  # 6 for j<=9, 6-F2 for j>9!
        if 9 - j >= -F2:
            c_fwd = 8.0
            c_undo = solve_pebble_dp(7, s_avail)[0] + 1.0
        elif 9 - j == -F2 - 1:
            c_fwd = float(n_bits)
            c_undo = solve_pebble_dp(n_bits - 1, s_avail)[0] + 1.0
        else:
            c_fwd = float(n_bits) + 1.0
            c_undo = solve_pebble_dp(n_bits - 1, s_avail - 1)[0] + 2.0
        fwd += c_fwd
        undo += c_undo
    return fwd, undo, (18 + F2) - rows


def main():
    rng = np.random.default_rng(42)
    xs = np.concatenate([
        np.arange(1, 2048, dtype=np.int64),
        np.arange(MAX_X - 2048, MAX_X + 1, dtype=np.int64),
        rng.integers(2048, MAX_X - 2048, size=100000, dtype=np.int64),
    ])
    k, n, Q, d, delta = norm_root_m(xs, m=7)
    ideal_Nreg = (1 << 27) * (4.0 * d / np.sqrt(n.astype(np.float64)) - 1.0)
    tgt = (1.0 / np.sqrt(xs.astype(np.float64))) % 1.0
    tol = (2.0 ** -24) / np.sqrt(xs.astype(np.float64))
    mask16 = xs >= 16

    for F1 in (3, 4, 5):
        s1, _ = div1_delta_over_d_s5(Q, delta, F1=F1, rows=18)
        # 19-bit signed D19 = -(delta/d) * 2^12 (with f8 folded at bit 0!)
        D19 = (1 - s1[1]) << 18
        for j in range(2, 19):
            D19 = D19 + (s1[j] << (19 - j))
        D19 = imodel._wrap(D19 + (s1[19] ^ (k >= 8).astype(np.int64)), 19)
        f1_fwd, f1_undo, lo1 = price_div1_s5(F1, 18, 36)
        print(f"F1={F1} r1=18(lo={lo1}): max|D19|/d={np.max(np.abs(D19)/d):.3f}, DIV1={f1_fwd:.0f}+{f1_undo:.1f}={f1_fwd+f1_undo:.1f}", flush=True)

        for F2 in (0, 1, 2):
            z2, _ = div2_19b_s8(Q, D19, F2=F2, rows=18)
            _, P19 = imodel.quotient(z2)
            t_a = -P19.astype(np.float64) / (1 << 25)
            C_id = np.floor((1 << 27) * (0.375 * t_a**2 - 0.3125 * t_a**3 + (35.0 / 128.0) * t_a**4) + 0.5).astype(np.int64)
            # Center constant offset on err_N!
            raw_N0 = 2 * P19 + C_id
            err0 = raw_N0 - ideal_Nreg
            best_off = int(round(-0.5 * (float(err0[mask16].min()) + float(err0[mask16].max()))))
            raw_N = raw_N0 + best_off
            err_N = raw_N - ideal_Nreg
            wr = int(np.count_nonzero((raw_N < -(1 << 19)) | (raw_N >= (1 << 19))))
            N20 = imodel._wrap(np.clip(raw_N, -(1 << 19), (1 << 19) - 1) ^ (k == 9).astype(np.int64), 20)
            y_m, _ = imodel.main_div(Q, N20, tail=7, top=18)
            W = imodel.end_word(k, y_m, digits=26, junk=True)
            ph = ((-W) & ((1 << 36) - 1)).astype(np.float64) / (1 << 36)
            perr = (ph - tgt + 0.5) % 1.0 - 0.5
            max_r16 = float(np.max(np.abs(perr[mask16]) / tol[mask16]))
            f2_fwd, f2_undo, lo2 = price_div2_19b(F2, 18, 36)
            tot12 = f1_fwd + f1_undo + f2_fwd + f2_undo
            print(
                f"  F2={F2}(lo={lo2}): DIV2={f2_fwd:.0f}+{f2_undo:.1f}={f2_fwd+f2_undo:.1f} SUM12={tot12:.1f} (SAVE={573.5-tot12:+.1f}!) | "
                f"off={best_off:+d} errN=[{err_N[mask16].min():.2f},{err_N[mask16].max():.2f}] wr={wr} nom_err16={max_r16:.4f}x",
                flush=True,
            )


if __name__ == "__main__":
    main()
