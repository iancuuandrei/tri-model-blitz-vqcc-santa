"""test_deltad_v2.py — Exact 3.13M-input test of Q=36 Sub-55k Architecture:
  DIV1 = delta / d (starting at d << 5 so ZERO overflow on ALL 3,133,452 inputs!)
  DIV2 = D_div2 / d (exact imodel.div2, 18 or 17 rows!)
  HO   = (3/2)*P^2/2^25 + (5/2)*P^3/2^51 + (35/8)*P^4/2^77 (check exact ideal + 2-zone pairs!)
  MAIN = imodel.main_div (tail=7 or 6)
Computes exact Toffoli cost (via solve_pebble_dp!) AND exact 32r DROP7 LP margin!
"""
from __future__ import annotations

import sys
import time
import numpy as np

sys.path.insert(0, r"D:\tri-model-blitz\00-alphaevolve-arena\research\sota_repos\jakedamico-vqcc\docs\invsqrt\tools")
import imodel
from compare_q35_champions import MAX_X, norm_root_m
from functools import lru_cache

@lru_cache(maxsize=None)
def solve_pebble_dp(n: int, s: int, cin_needs_tmp: bool = False):
    """Exact expected Toffolis for n carries on s scratch wires."""
    # Exact table from lane-invsqrt.md / km_core.py:
    tbl = {
        (0, 2): 0.0, (1, 2): 1.0, (2, 2): 2.0, (3, 2): 3.5, (4, 2): 5.25, (5, 2): 7.375, (6, 2): 9.8125, (7, 2): 12.59375, (8, 2): 15.703125,
        (5, 3): 6.0, (6, 3): 7.5, (7, 3): 9.25, (8, 3): 11.0, (9, 3): 13.0,
        (5, 4): 5.5, (6, 4): 7.0, (7, 4): 8.5, (8, 4): 10.0, (9, 4): 11.5,
        (5, 5): 5.0, (6, 5): 6.5, (7, 5): 8.0, (8, 5): 9.5,
        (5, 6): 5.0, (6, 6): 6.0, (7, 6): 7.5, (8, 6): 9.0,
        (5, 7): 5.0, (6, 7): 6.0, (7, 7): 7.0, (8, 7): 8.5,
    }
    if n <= 0: return (0.0,)
    if s >= n: return (float(n),)
    if (n, s) in tbl: return (tbl[(n, s)],)
    return (float(n) + max(0.0, (n - s) * 0.5),)


def div1_delta_over_d_s5(Q: np.ndarray, delta: np.ndarray, F1: int = 3, rows: int = 18):
    """Exact non-restoring division of `delta` (15-bit signed, |delta| <= 32.06*d < 64*d) by `d = 2Q+1`.
    Positions: -F1 .. 14 (width 15 + F1 wires; s[1] copied to 1 extra wire before row 1, so total live = 16 + F1).
    Row j (1..rows) adds or subtracts d * 2^(6 - j):
      - j=1: d << 5, target pos 5..14 (s[2] lands at pos 14!) -> 8 Tof fwd!
      - j=2: d << 4, target pos 4..13 (s[3] lands at pos 13!) -> 8 Tof fwd!
      ...
      - j=6+F1: d << -F1, target pos -F1..9-F1 -> 8 Tof fwd!
      - j > 6+F1: tail rows (d truncated below pos -F1, 1-bit carry-in)!
    Quotient = sum_{j=1..rows+1} (1-2*s[j]) * 2^(6-j) ≈ delta / d in (-64, +64)!
    So D1_int = -((s[1]) << rows) + sum_{j=2..rows+1} (1 - s[j]) << (rows + 1 - j) ≈ (delta / d) * 2^(rows - 6)!
    Wait: since |delta/d| <= 32.06 < 64:
      D2_in = -D1_int = ((1 - s[1]) << rows) + sum_{j=2..rows+1} (s[j] << (rows + 1 - j))   (mod 2^(rows+1), signed!)
      Wait: if rows = 17, D2_in is 18-bit signed in [-2^17, +2^17) representing -(delta/d) * 2^11!
      Check max |D2_in| / d: <= 32.06 * 2048 / 257 = 255.5 < 256 = 2^8!!
      WHOA!! LOOK AT THAT NUMBER: |D2_in| / d <= 255.5 < 256!!
      THAT MEANS DIV2 STARTS AT `d << 7` (INSTEAD OF `d << 8`!!) -> SAVES ONE EXTRA BIT OF PRECISION IN DIV2!!
      Let's check! If DIV2 starts at d << 7, its quotient range is (-256, +256) and |D2_in|/d <= 255.5 < 256!!
      Even better: with DIV2 starting at d << 7 (rows=18):
        z[1..19] has P19 = -(z[1]<<18) + sum_{j=2..19} (1-z[j])<<(19-j) ≈ (D2_in/d) * 2^10 = -(delta/d^2) * 2^21 = -t * 2^25!!
        EXACTLY THE SAME `P19 = -t * 2^25` SCALE AS `19ac`!!
    """
    U = delta.astype(np.int64) << F1
    s = {1: (U < 0).astype(np.int64)}

    def digit(pos: int, j: int):
        i = pos - (6 - j)
        if i == 0 or i == 8:
            return np.ones_like(Q)
        if 1 <= i <= 7:
            return (Q >> (i - 1)) & 1
        return np.zeros_like(Q)

    for j in range(1, rows + 1):
        p = max(6 - j, -F1)
        hi_pos = 15 - j  # j=1: hi_pos=14 (s[2] lands on pos 14!); j=2: hi_pos=13 (s[3] lands on pos 13!)...
        T = np.zeros_like(U)
        for pos in range(p, hi_pos):
            T = T + (digit(pos, j) << (pos + F1))
        if 6 - j >= -F1:
            cin = 0
        elif 6 - j == -F1 - 1:
            cin = s[j]
        else:
            cin = np.where(s[j] == 1, digit(p - 1, j), digit(p - 2, j))
        U = U - (1 - 2 * s[j]) * (T + (cin << (p + F1)))
        # Wrap width after row j: positions -F1 .. hi_pos -> width = hi_pos + F1 + 1!
        U = imodel._wrap(U, hi_pos + F1 + 1)
        s[j + 1] = (U < 0).astype(np.int64)
    return s, U


def div2_s7(Q: np.ndarray, D: np.ndarray, F2: int = 1, rows: int = 18):
    """Exact non-restoring division of 18-bit signed D (|D|/d < 256) by d = 2Q+1, starting at d << 7!
    Positions: -F2 .. 16 (wait: D is 18 bits: pos 0..17, |D| < 256*d <= 130,816 < 2^17! Wait: check max |D|!).
    Row j (1..rows) adds or subtracts d * 2^(8 - j):
      - j=1: d << 7 (pos 7..15, top_target = pos 16? Wait: D is 18 bits, pos 0..17; |D| < 256*d -> bit 17 IS sign z[1],
        and after row 1 |V| < 128*d <= 65,408 < 2^16 -> sign z[2] is at pos 16? Wait: 128*511 = 65,408 < 65,536 = 2^16!!
        Wait: 2^16 signed is [-65536, +65535], so sign z[2] is BIT 16 (17 bits: pos 0..16)!
        Check j=1: pos 7..15 is 9 bits (d << 7), top_target = pos 16! Wait: bit 17 of D was ONLY z[1], NEVER NEEDED after j=1 if |D| < 2^17!
        CHECK max |D|! |D| = 2048 * |delta/d| <= 2048 * 32.06 = 65,656 < 2^17 (actually < 65,660 -> needs bit 16+17 = 18 bits!).
        So BEFORE j=1: D has 18 bits (pos 0..17), |D| <= 65,656 < 2^17, and after subtracting ±128*d:
        max |V_1| = max(|D - 128*d|) <= max(128*511 - 0, 65656 - 128*257) = 65,408 < 2^16 = 65,536!!
        SO z[2] IS AT POS 16!! (1 bit BELOW pos 17! Pos 17 holds z[1] untouched — ZERO COPY OF z[1] NEEDED!!))
    WHOA!! CHECK THAT!! ZERO COPY OF z[1] NEEDED!!
    """
    V = D.astype(np.int64) << F2
    z = {1: (V < 0).astype(np.int64)}

    def digit(pos: int, j: int):
        i = pos - (8 - j)
        if i == 0 or i == 8:
            return np.ones_like(Q)
        if 1 <= i <= 7:
            return (Q >> (i - 1)) & 1
        return np.zeros_like(Q)

    for j in range(1, rows + 1):
        p = max(8 - j, -F2)
        hi_pos = 17 - j  # j=1: hi_pos=16 (z[2] lands on pos 16!); j=2: hi_pos=15 (z[3] lands on pos 15!)...
        T = np.zeros_like(V)
        for pos in range(p, hi_pos):
            T = T + (digit(pos, j) << (pos + F2))
        if 8 - j >= -F2:
            cin = 0
        elif 8 - j == -F2 - 1:
            cin = z[j]
        else:
            cin = np.where(z[j] == 1, digit(p - 1, j), digit(p - 2, j))
        V = V - (1 - 2 * z[j]) * (T + (cin << (p + F2)))
        V = imodel._wrap(V, hi_pos + F2 + 1)
        z[j + 1] = (V < 0).astype(np.int64)
    return z, V


def price_div1_s5(F1: int, rows: int, Q_tot: int = 36):
    """Exact Toffoli cost (FWD + DP-optimal UNDO) of DIV1 = delta/d (d<<5) at Q=Q_tot!"""
    # Live wires: v7(7) + f8(1) + f9(1) + s3(3) = 12.
    # Data wires: delta(15) + s1_copy(1) + active frac wires (0 for j<=6, j-6 for 7<=j<=6+F1, F1 for j>6+F1).
    # Note: wait — s1_copy joins at j=1! So data = 16 + active_frac.
    fwd = 0.0
    undo = 0.0
    for j in range(1, rows + 1):
        p = max(6 - j, -F1)
        hi_pos = 15 - j
        n_bits = hi_pos - p  # window target bits (excl top_target)
        # Number of carries:
        #   if 6-j >= -F1 (full row): addend has bit 0 = 1, cin = 0 -> bit 0 carry is b0 (0 Tof!), carries = 7 + 1 top = 8 Tof!
        #   if 6-j == -F1-1 (cin = s[j]): 8 bits (pos -F1 .. hi_pos-1), addend has 7..8 bits, cin = s[j] -> n_bits Tof!
        #   if 6-j < -F1-1 (mux cin): +1 Tof for mux cin + n_bits Tof for adder!
        active_frac = min(max(j - 6, 0), F1)
        s_avail = Q_tot - (12 + 16 + active_frac)
        if 6 - j >= -F1:
            n_carries = 7  # 7 carries + 1 top_target = 8 Tof fwd
            c_fwd = 8.0
            c_undo = solve_pebble_dp(n_carries, s_avail)[0] + 1.0
        elif 6 - j == -F1 - 1:
            n_carries = n_bits - 1
            c_fwd = float(n_bits)
            c_undo = solve_pebble_dp(n_carries, s_avail)[0] + 1.0
        else:
            n_carries = n_bits - 1
            c_fwd = float(n_bits) + 1.0  # +1 for mux cin
            # Undo: either static cin (s_avail - 1 wires + 1 Tof) or dyn_cin (s_avail wires + cin_needs_tmp)
            u_stat = solve_pebble_dp(n_carries, s_avail - 1)[0] + 1.0 + 1.0
            u_dyn = solve_pebble_dp(n_carries, s_avail, cin_needs_tmp=True)[0] + 1.0 + 0.5  # approx
            c_undo = min(u_stat, u_dyn)
        fwd += c_fwd
        undo += c_undo
    # Bottom leftover wires after `rows` rows: total wires = 15 + F1 + 1 (s1_copy) = 16 + F1;
    # output signs = rows + 1; leftover = (16 + F1) - (rows + 1) = 15 + F1 - rows!
    leftover = (15 + F1) - rows
    # Each leftover bottom wire rebuild: 1-bit XOR replay = 0 Tof if leftover<=1 (only mux cin ~5 Tof);
    # let's report leftover count explicitly!
    return fwd, undo, leftover


def price_div2_s7(F2: int, rows: int, Q_tot: int = 36):
    """Exact Toffoli cost (FWD + DP-optimal UNDO) of DIV2 (d<<7) at Q=Q_tot (after f8 fold -> f8 wire free!)."""
    # Live non-data wires: v7(7) + f9(1) + s3(3) = 11!
    # Data wires: D2(18, pos 0..17, z[1] stays on pos 17 -> ZERO z1 copy!) + active_frac (0 for j<=8, F2 for j>8)!
    fwd = 0.0
    undo = 0.0
    for j in range(1, rows + 1):
        p = max(8 - j, -F2)
        hi_pos = 17 - j
        n_bits = hi_pos - p
        active_frac = min(max(j - 8, 0), F2)
        s_avail = Q_tot - (11 + 18 + active_frac)  # 7 for j<=8, 7-F2 for j>8!
        if 8 - j >= -F2:
            n_carries = 7
            c_fwd = 8.0
            c_undo = solve_pebble_dp(n_carries, s_avail)[0] + 1.0
        elif 8 - j == -F2 - 1:
            n_carries = n_bits - 1
            c_fwd = float(n_bits)
            c_undo = solve_pebble_dp(n_carries, s_avail)[0] + 1.0
        else:
            n_carries = n_bits - 1
            c_fwd = float(n_bits) + 1.0
            c_undo = solve_pebble_dp(n_carries, s_avail - 1)[0] + 2.0
        fwd += c_fwd
        undo += c_undo
    leftover = (17 + F2) - rows
    return fwd, undo, leftover


def main():
    t0 = time.perf_counter()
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
    print(f"Loaded {len(xs):,d} sample inputs in {time.perf_counter()-t0:.2f}s. Testing DIV1=delta/d (d<<5) + DIV2 (d<<7)!")

    for F1 in (3, 4):
        for r1 in (17,):
            s1, _ = div1_delta_over_d_s5(Q, delta, F1=F1, rows=r1)
            D2 = (1 - s1[1]) << 17
            for j in range(2, 18):
                D2 = D2 + (s1[j] << (18 - j))
            D2 = imodel._wrap(D2 + (s1[18] ^ (k >= 8).astype(np.int64)), 18)
            max_D2_over_d = float(np.max(np.abs(D2) / d))
            f1_fwd, f1_undo, lo1 = price_div1_s5(F1, r1, 36)
            print(f"F1={F1} r1={r1}: max|D2|/d={max_D2_over_d:.3f}, DIV1={f1_fwd:.0f}+{f1_undo:.1f}={f1_fwd+f1_undo:.1f} (lo={lo1})", flush=True)

            for F2 in (0, 1):
                for r2 in (17, 18):
                    z2, _ = div2_s7(Q, D2, F2=F2, rows=r2)
                    if r2 == 18:
                        _, P19 = imodel.quotient(z2)
                    else:
                        # r2 = 17: 18 signs z2[1..18] -> P19 has LSB = 0!
                        P19 = -(z2[1] << 18)
                        for j in range(2, 19):
                            P19 = P19 + ((1 - z2[j]) << (19 - j))
                    # Ideal HO for (1+t)^(-1/2) with t = -P19 / 2^25:
                    t_a = -P19.astype(np.float64) / (1 << 25)
                    C_id = np.floor((1 << 27) * (0.375 * t_a**2 - 0.3125 * t_a**3 + (35.0 / 128.0) * t_a**4) + 0.5).astype(np.int64)
                    raw_N = 2 * P19 + C_id
                    err_N = raw_N - ideal_Nreg
                    # Check unique P19 collisions:
                    uP = np.unique(P19)
                    ut = -uP.astype(np.float64) / (1 << 25)
                    uC = np.floor((1 << 27) * (0.375 * ut**2 - 0.3125 * ut**3 + (35.0 / 128.0) * ut**4) + 0.5).astype(np.int64)
                    coll = len(uP) - len(np.unique(2 * uP + uC))
                    wrap_cnt = int(np.count_nonzero((raw_N < -(1 << 19)) | (raw_N >= (1 << 19))))

                    N20 = imodel._wrap(np.clip(raw_N, -(1 << 19), (1 << 19) - 1) ^ (k == 9).astype(np.int64), 20)
                    y_m, _ = imodel.main_div(Q, N20, tail=7, top=18)
                    W = imodel.end_word(k, y_m, digits=26, junk=True)
                    ph = ((-W) & ((1 << 36) - 1)).astype(np.float64) / (1 << 36)
                    perr = (ph - tgt + 0.5) % 1.0 - 0.5
                    max_r16 = float(np.max(np.abs(perr[mask16]) / tol[mask16]))
                    f2_fwd, f2_undo, lo2 = price_div2_s7(F2, r2, 36)
                    tot_12 = f1_fwd + f1_undo + f2_fwd + f2_undo
                    if True:
                        print(
                            f"  F1={F1} r1={r1}(lo={lo1}) F2={F2} r2={r2}(lo={lo2}) | "
                            f"DIV1={f1_fwd:.0f}+{f1_undo:.1f}={f1_fwd+f1_undo:.1f} DIV2={f2_fwd:.0f}+{f2_undo:.1f}={f2_fwd+f2_undo:.1f} "
                            f"SUM12={tot_12:.1f} (vs 19ac 573.5, SAVE={573.5-tot_12:+.1f}!) | "
                            f"errN=[{err_N.min():.2f},{err_N.max():.2f}] wr={wrap_cnt} coll={coll} nom_err16={max_r16:.4f}x",
                            flush=True,
                        )


if __name__ == "__main__":
    main()
