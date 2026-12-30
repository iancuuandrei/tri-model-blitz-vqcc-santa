# SPDX-License-Identifier: Apache-2.0
"""Full-domain (all 3,133,449 inputs x in [4, 3133452]) bit-exact numerical verification
and HiGHS minimax LP rotation pricing for generalized alpha=1 (m in {7, 6, 5})
across intermediate precision choices (F1, rows1, F2, rows2, HO precision, tail mux_stop).

Runs strictly single-threaded, chunked to stay well under 500 MiB RAM.
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

FUSION36_DIR = Path(__file__).resolve().parents[1] / "chair" / "fusion36"
sys.path.insert(0, str(FUSION36_DIR))
from router import observable

MAX_X = 3133452
CHUNK = 250_000


def _wrap(v: np.ndarray, bits: int) -> np.ndarray:
    m = 1 << bits
    v = v & (m - 1)
    return np.where(v >= (m >> 1), v - m, v)


def norm_root_m(x: np.ndarray, m: int):
    """Exact normalization + m-bit centered square root (N = 4^k x in [2^20, 2^22)).
    Returns k, n, q (in [2^m, 2^(m+1)-1]), delta = n - c^2 where c = 2^(9-m)*(2q+1).
    """
    n = x.astype(np.int64).copy()
    k = np.zeros(len(x), dtype=np.int64)
    for _ in range(11):
        sh = n < (1 << 20)
        n = np.where(sh, n << 2, n)
        k += sh
    # Exact m-bit root q = floor(sqrt(n) / 2^(10-m)) in [2^m, 2^(m+1)-1]
    # Matches imodel.py non-restoring loop bit-for-bit!
    npr = n >> (2 * (10 - m))
    rem = ((npr >> (2 * m)) & 3) - 1
    q = np.ones_like(n)
    for j in range(m - 1, -1, -1):
        pair = (npr >> (2 * j)) & 3
        rem = np.where(rem < 0, 4 * rem + pair + 4 * q + 3, 4 * rem + pair - 4 * q - 1)
        q = 2 * q + (rem >= 0)
    c = (2 * q + 1) << (9 - m)
    delta = n - c * c
    return k, n, q, delta


def div1_m(Q: np.ndarray, delta: np.ndarray, m: int, F1: int = 5, rows: int | None = None,
           adapt: bool = True, exact_rows: int = 2):
    """Generalized bit-exact alpha=1 continued root for arbitrary m in {5, 6, 7}, F1 in {3, 4, 5}.
    At m=7, F1=5, rows=17, adapt=True: reproduces fusion36 imodel.div1 BIT-FOR-BIT!
    Let's derive exact bit positions:
      c = 2^(9-m) * (2q + 1) = 2^(10-m) q + 2^(9-m), with leading 1 of q at bit m -> 2^10.
      Step j (j >= 1): w_j = 2^(9-m-j).
      2 * B_j * w_j has:
        - leading 1 of c at position 10 + (9-m-j) + 1 = 20 - m - j  (m=7: 13 - j!)
        - bit i of v = q - 2^m (0 <= i < m) at position (10-m+i) + (9-m-j) + 1?
          Wait: check m=7: bit i of q (0..6) has weight 2^(3+i), times 2*w_j = 2^(3-j) -> 2^(6+i-j)!
          General m: bit i of q (0..m-1) has weight 2^(10-m+i), times 2*w_j = 2^(10-m-j) -> pos = 20 - 2m + i - j!
          Check m=7: 20 - 14 + i - j = 6 + i - j! EXACT!
          Check i = m (leading 1 of q): 20 - 2m + m - j = 20 - m - j! EXACT!
        - digit b_r = 1 - s_r (1 <= r < j) has weight 2^(9-m-r) (wait: b_1 has weight w_1 = 2^(8-m),
          NO! Check m=7: c = 8q+4, step 1 adds/subs 2*c*w_1 + w_1^2 with w_1 = 2^(2-1) = 2.
          Wait: b_1 is bit at 2^2 = 4 (center offset 4 = 2^(9-m))!
          Then in step j, 2*b_r*w_j has pos = (10-m-r) + (10-m-j) = 20 - 2m - r - j!
          Check m=7: 20 - 14 - r - j = 6 - r - j! EXACT!
        - w_j^2 has pos = 2*(9 - m - j) = 18 - 2m - 2j!
          Check m=7: 18 - 14 - 2j = 4 - 2j (j=1->2, j=2->0)! EXACT!
        - Note: the exact remainder after row j has signed width (22 - m - j + F1) bits
          (Check m=7: 15 - j + F1! EXACT!).
    """
    if rows is None:
        rows = 24 - m  # m=7->17, m=6->18, m=5->19
    U = _wrap(delta.astype(np.int64) << F1, (22 - m) + F1)
    s = {1: (U < 0).astype(np.int64)}
    b = {}

    # Track exact dropped bits below bit 0 as we enter fractional positions!
    # At step j, exact quadratic tail starts at sq_pos = 18 - 2m - 2j.
    # For any step where sq_pos >= -F1, we can EITHER keep exact down to sq_pos (if sq_pos >= 0)
    # OR truncate below p_j!
    # For clean general rule matching m=7:
    # Let j0 = 9 - m (m=7->2, m=6->3, m=5->4): for j <= j0, sq_pos = 2*(j0 - j) >= 0 -> EXACT, 0 fractional bits!
    # For j > j0, sq_pos < 0!
    # Notice at m=7 (j0=2):
    #   j=1 (j0-1): p=2 (exact)
    #   j=2 (j0):   p=0 (exact)
    #   j=3 (j0+1): p=1 (drop pos 0, cin=digit(0))
    #   j=4 (j0+2): p=0 (drop pos -1, cin=digit(-1))
    #   j=5 (j0+3): p=-2, ext brings exact remainder bits at -1,-2 from j=3,4!
    #   j=6 (j0+4): p=-3, ext brings exact bit at -3!
    #   j=7 (j0+5): p=-5, ext brings exact bits at -4,-5!
    # Wait: even cleaner AND exact-free-of-magic-constants for ANY (m, F1):
    # In exact arithmetic, starting from U = delta << F1, EVERY bit at pos >= -F1 is ALREADY in U!
    # The ONLY thing `ext` in imodel.py did was defer allocating wires r[-1..-F1] until rows j0+3..j0+5
    # while preserving the EXACT bit value of U at positions -1..-F1!
    # Wait: verify that! At j=3,4 in m=7, the exact square terms w_3^2 = 2^-2, w_4^2 = 2^-4 and
    # b_3 at pos -1, -2 were EXACTLY computed as affine XORs of s[3],s[4],s[5],s[6] and loaded into
    # r[-1..-5] at j=5,6,7!
    # Let's check: if we run exact full-precision bits down to -F1 (with cin = rounding bit at -F1-1),
    # does that match key13's accuracy (or even slightly BETTER, since we don't even drop w_3^2)?
    # Even better: let's implement BOTH:
    #   mode='key13_exact_m7' (only for m=7 F1=5 sanity check)
    #   mode='tapered' (for ANY m, F1: keep exact bits down to -F1; for any bit strictly below -F1,
    #                   use adaptive carry-in or digit(-F1-1) — identically implementable with deferred alloc!)
    j0 = 9 - m  # last exact integer step where w_j^2 >= 1

    def digit(pos: int, j: int):
        if pos == 20 - m - j:
            return 1
        i = pos - (20 - 2 * m) + j
        if 0 <= i < m:
            return (Q >> i) & 1
        r = 20 - 2 * m - j - pos
        if 1 <= r <= j - 1:
            return b[r]
        return 0

    # Wait: for j where w_j^2 is at pos >= -F1 (i.e. 18 - 2m - 2j >= -F1),
    # we keep the exact w_j^2 * (1 + 2 s_j) term! That is ALREADY affine/constant at deferred wire alloc!
    # Once 18 - 2m - 2j < -F1 (i.e. j > j0 + F1 // 2), w_j^2 falls below -F1 and is dropped,
    # and we round using cin at position -F1 - 1 (or adaptive mux on s[j] == s[j_ref]).
    j_ref = j0 + (F1 + 1) // 2 + 1  # m=7,F1=5 -> 2+3+1=6! m=6,F1=4 -> 3+2+1=6!
    for j in range(1, rows + 1):
        b[j] = 1 - s[j]
        sq_pos = 18 - 2 * m - 2 * j
        p = max(-F1, sq_pos)
        T = np.zeros_like(U)
        for pos in range(p, 21 - m - j):
            T = T + (digit(pos, j) << (pos + F1))
        if sq_pos >= -F1:
            # Include exact w_j^2 * (1 + 2 s_j) (note: at pos = sq_pos, digit(sq_pos, j) == 0!)
            # Wait: check if digit(sq_pos, j) is 0: r = 20 - 2m - j - (18 - 2m - 2j) = j + 2 > j-1 -> YES, ALWAYS 0!
            # And at sq_pos + 1: r = j + 1 > j-1 -> ALWAYS 0!
            # What about pos = sq_pos + 2? r = j -> in b[1..j-1], still 0!
            # Wait: in imodel.py, b[j] was set BEFORE calling digit(pos, j), and digit allowed r <= j!
            # At pos = sq_pos + 2: r = j -> digit = b[j] = 1 - s[j], wait:
            # 2*B_j*w_j + w_j^2 = 2*(B_{j-1} + (1-2s_j)*w_j)*w_j? NO!
            # In non-restoring sqrt:
            #   R_j = R_{j-1} - (1 - 2 s_j) * (2 * B_{j-1} * w_j + (1 - 2 s_j) * w_j^2)?
            #   WAIT: (B_{j-1} + (1-2 s_j) w_j)^2 - B_{j-1}^2 = (1-2 s_j) * 2 B_{j-1} w_j + w_j^2!
            #   Since (1 - 2 s_j) * (1 - 2 s_j) = +1, we ALWAYS subtract w_j^2 = (1 - 2 s_j) * ((1 - 2 s_j) w_j^2)!
            #   Let's check imodel.py: when s_j = 0: subtracts (2 B_{j-1} w_j + w_j^2) -> T has b_j=1 at sq_pos+2? No,
            #   at m=7, j=1: 6-1-pos=1 -> pos=4 (b_1=1-s_1 at 2^4?! Wait: c = 8q+4, so bit 2^2 is 1!
            #   2 * 4 * w_1 = 2 * 4 * 2 = 16 = 2^4! Wait: b_1 in imodel.py is NOT 4!
            #   Check imodel.py j=1: i=6-1-pos: pos=4 -> r=1 -> b[1]=1-s[1], pos=2 -> (1+2s[1])*4:
            #   When s[1]=0: 1*16 + 1*4 = 20! Wait: (8q+4+2)^2 - (8q+4)^2 = 4(8q+4) + 4 = 32q + 20!
            #   When s[1]=1: -(1-2*1)*(0*16 + 3*4) = +12! Check: (8q+4-2)^2 - (8q+4)^2 = -4(8q+4) + 4 = -32q - 12!
            #   BINGO!! Because c = 8q + 4 = 8q + 2*w_0/2, the center +4 IS ALREADY 2*w_1 = 4,
            #   so 2*(4)*w_1 + (1-2s_1)*w_1^2 = 16 + 4*(1-2s_1) = 20 (s1=0) or 12 (s1=1)!
            #   And (1-2s_1) * [16*(1-s_1) + 4*(1+2s_1)] = +20 (s1=0) and -(12) (s1=1) -> EXACT!!
            #   So digit(pos, j) MUST include r == j (which is b[j] = 1 - s[j] at pos = 20 - 2m - 2j = sq_pos + 2)!!
            T = T + ((b[j]) << (sq_pos + 2 + F1)) + ((1 + 2 * s[j]) << (sq_pos + F1))
            cin = 0
        else:
            # Include b[j] at pos = 20 - 2m - 2j if >= -F1!
            bj_pos = 20 - 2 * m - 2 * j
            if bj_pos >= -F1:
                T = T + (b[j] << (bj_pos + F1))
            # Carry-in from dropped bits below -F1:
            if adapt and j >= j_ref and j <= rows - 2:
                # Same reversible 1-virtual-bit adaptive rounding as fusion36!
                d_m2 = digit(-F1 - 2, j)
                d_m1 = digit(-F1 - 1, j)
                cin = np.where(s[j] == s[j_ref], d_m2, d_m1)
            else:
                # Nearest dropped bit (or 1-bit bias-free rounding)
                cin = digit(-F1 - 1, j)
        U = U - (1 - 2 * s[j]) * (T + (cin << (p + F1)))
        U = _wrap(U, (22 - m - j) + F1)
        s[j + 1] = (U < 0).astype(np.int64)
    return s, U


def div2_dividend_m(s: dict, k: np.ndarray, rows1: int):
    """(rows1+1)-bit signed dividend D from DIV1 signs s[1..rows1+1], folding [k>=8] into LSB."""
    D_bits = rows1 + 1
    v = (1 - s[1]) << (D_bits - 1)
    for j in range(2, rows1 + 1):
        v = v + (s[j] << (D_bits - j))
    v = v + (s[D_bits] ^ (k >= 8).astype(np.int64))
    return _wrap(v, D_bits)


def div2_m(Q: np.ndarray, D: np.ndarray, m: int, rows1: int, F2: int = 1, rows2: int | None = None):
    """Generalized bit-exact tapered odd division DIV2 for arbitrary m in {5, 6, 7}, F2 in {0, 1}.
    D is signed (rows1+1)-bit integer; d = 2*Q + 1 is (m+2)-bit odd integer.
    Produces (rows2+1)-bit signed quotient P.
    Check m=7: rows1=17 (D_bits=18), rows2=18, F2=1 -> p_base = 9 -> j=1..9 p=9-j, j=10,11 p=0, j=12..18 p=-1.
    General m: D represents S * 2^(rows1 - (9 - m)) = S * 2^(rows1 + m - 9).
      (Check m=7, rows1=17: 17+7-9 = 15 -> S * 2^15!)
      We want P = 2^26 * (S / c) = 2^26 * S / (2^(9-m) * d) = 2^(17+m) * S / d
                = 2^(17+m - (rows1+m-9)) * D / d = 2^(26 - rows1) * D / d!
      Check m=7, rows1=17: 2^9 * D / d! (So j=1 shifts d by 8 = (26-rows1)-1, j=9 shifts by 0!)
      Check m=6, rows1=18: 2^8 * D / d! Wait: D is 19b, d is 8b, D/d has 11 integer bits,
        so top shift of d for non-restoring division of D by d is:
        Wait: |D| < 2^(rows1), d >= 2^(m+1), so |D / d| < 2^(rows1 - m - 1).
        Check m=7, rows1=17: 17 - 7 - 1 = 9 -> max |D/d| < 2^9 -> top shift = 8 (9 - j for j=1)!
        Check m=6, rows1=18: 18 - 6 - 1 = 11 -> max |D/d| < 2^11 -> top shift = 10 (11 - j for j=1)!
        Wait: then step j = rows2 has shift (rows1 - m - 1) - rows2!
        For P to be in units of 2^-26, we need total shift = 26 - rows1?
        NO! Check P = 2^(26 - rows1) * (D / d):
        - m=7, rows1=17: P = 2^9 * (D / d). Top bit of D/d is 2^9 (sign), so P has 9 + 9 + 1 = 19 bits (rows2 = 18)!
        - m=6, rows1=18: P = 2^8 * (D / d). Top bit of D/d is 2^11 (sign), so P has 11 + 8 + 1 = 20 bits (rows2 = 19)!
        - m=5, rows1=19: P = 2^7 * (D / d). Top bit of D/d is 2^13 (sign), so P has 13 + 7 + 1 = 21 bits (rows2 = 20)!
      OH! THAT FORMULA IS SO CLEAN!!
        p_base = rows1 - m - 1   (m=7: 9, m=6: 11, m=5: 13)
        rows2_std = 25 - m       (m=7: 18, m=6: 19, m=5: 20)
        For row j = 1..rows2, divisor d is shifted by sh = p_base - j!
        At j = rows2_std, sh = (rows1 - m - 1) - (25 - m) = rows1 - 26 (m=7: -9, m=6: -8, m=5: -7)!
        And d has (m+2) bits (0..m+1), so MSB of d is at sh + m + 1.
        Wait: at j = rows2_std: sh + m + 1 = rows1 - 25 + m = -1? Wait: m=7, rows1=17: -9 + 8 = -1?
        Check imodel.py j=18: sh = 9 - 18 = -9, i = pos - (-9) = pos + 9, i=8 is at pos = -1! EXACT!
    """
    D_bits = rows1 + 1
    d_bits = m + 2
    p_base = rows1 - m - 1
    if rows2 is None:
        rows2 = 25 - m  # gives P in units of 2^-26!
    V = D.astype(np.int64) << F2
    z = {1: (V < 0).astype(np.int64)}

    def digit(pos: int, j: int):
        i = pos - (p_base - j)
        if i == 0 or i == m + 1:
            return 1
        if 1 <= i <= m:
            return (Q >> (i - 1)) & 1
        return 0

    for j in range(1, rows2 + 1):
        sh = p_base - j
        if sh >= 0:
            p = sh
            cin = 0
        elif F2 == 0:
            p = 0
            cin = z[j] if sh == -1 else np.where(z[j] == 1, digit(-1, j), digit(-2, j))
        else:  # F2 == 1
            if sh >= -2:
                p = 0
                cin = z[j] if sh == -1 else digit(-1, j)
            else:
                p = -1
                cin = np.where(z[j] == 1, digit(-2, j), digit(-3, j))
        T = np.zeros_like(V)
        for pos in range(p, D_bits + 1):
            T = T + (digit(pos, j) << (pos + F2))
        ext = (z[p_base + 2] ^ (Q & 1)) if (F2 == 1 and sh == -3) else 0
        V = V + ext - (1 - 2 * z[j]) * (T + (cin << (p + F2)))
        w_bits = (D_bits if j == 1 else D_bits + 1 - j) + F2
        V = _wrap(V, w_bits)
        z[j + 1] = (V < 0).astype(np.int64)

    P = -(z[1] << rows2)
    for j in range(2, rows2 + 2):
        P = P + ((1 - z[j]) << (rows2 + 1 - j))
    return z, P


def ho_table_m(m: int, shift_L: int = 7, P_shift_bits: int = 26):
    """Exact rounded 1D HO table indexed by (P >> shift_L) for alpha=1:
      eps = P / 2^P_shift_bits (so P_shift_bits=26 gives U = 2*P + h in units of 2^-27).
      Wait: in fusion36, U = 2*P + h where P approximates -2^26 * eps (SIGN CHECK!).
      Wait: let's check sign of P in imodel.py!
      If delta > 0 (N > c^2), s[1] = 0 -> D > 0 -> z[1] = 0 -> P > 0?
      WAIT! Check imodel.div2_dividend: v = (1 - s[1]) << 17 -> if s[1]=0 (delta > 0), MSB of D is 1 -> D < 0!!
      YES!! D represents -S, so P represents -eps * 2^26!
      Then 1/(1+eps) = 1 - eps + eps^2 - eps^3 + eps^4 - ...
                     = 1 + (P/2^26) + (P/2^26)^2 + (P/2^26)^3 + (P/2^26)^4 + ...!!
      WHOA! Because P = -2^26 * eps, ALL signs in 1/(1 - (-eps)) = 1 + t + t^2 + t^3 + t^4 are POSITIVE (t = P/2^26)!!
      Wait: double-check! For t = -eps: 1/(1 + eps) = 1/(1 - t) = 1 + t + t^2 + t^3 + t^4 + ...!
      So h_exact(t) = 2^27 * (t^2 / (1 - t)) = 2^27 * (t^2 + t^3 + t^4 + ...)!!
    """
    P_bits = P_shift_bits - m
    T_bits = P_bits - shift_L  # signed bits of T = P >> shift_L
    half = 1 << (T_bits - 1)
    idx = np.arange(-half, half, dtype=np.float64)
    # Center of bin: P_mid = (idx + 0.5) * 2^shift_L
    t = (idx + 0.5) * (2.0 ** (shift_L - P_shift_bits))
    h_exact = (2.0 ** (P_shift_bits + 1)) * (t * t / (1.0 - t))
    return np.rint(h_exact).astype(np.int64), half


def main_m(q: np.ndarray, u: np.ndarray, m: int, U_shift: int = 27, mux_stop: int = 3):
    """Generalized bit-exact MAIN (Euclidean prefix + m tapered tail steps) for any m in {5, 6, 7}.
    At m=7, U_shift=27, mux_stop=3: reproduces fusion36 numeric.main BIT-FOR-BIT!
    Check scaling:
      c = 2^(9-m) * d. We want Y ~ 2^35 / sqrt(N) = 2^(26+m) / d * (1 + u / 2^U_shift).
      wait: in fusion36 (m=7): v = 2^27 + u, h = v // (2*d), y_int = 2*h + (v>=0) ~ 2^27 / d,
      then 7 tail steps multiply by 2^7 -> Y ~ 2^34 / d?
      Check 2^34 / (2*128+1) = 2^34 / 257 = 66.84M < 2^26, 2^34 / 511 = 33.62M > 2^25!
      Wait: why 2^34 / d? Because 2^36 / sqrt(N) = 2^36 / (4*d) = 2^34 / d!!
      And for general m: 2^36 / (2^(9-m) * d) = 2^(27+m) / d = 2^m * (2^27 / d)!!
      LOOK AT THAT MIRACLE:
        For ANY m, v = (1 << 27) + u, divide by d, then do `m` tail steps (multiplying by 2^m),
        and you get Y ~ 2^(27+m) / d = 2^36 / c = 2^36 / sqrt(N) IN THE EXACT SAME RANGE [2^25, 2^26)!!
      Wait: if U_shift = 26 (1 bit narrower U!), then v = (1 << 26) + u, and we need (m + 1) tail steps
      to still get 2^(27+m) / d — wait, d only has (m+2) bits, so after (m+1) tail steps the window hits width 1!
      Let's support U_shift = 27 (standard, tail = m steps) AND U_shift = 26 (tail = m+1 steps)!
    """
    d = 2 * q + 1
    d_bits = m + 2
    v = (1 << U_shift) + u
    h = v // (2 * d)
    v = v - (2 * h + 1) * d
    y = 2 * h + (v >= 0)
    tail_steps = m + (27 - U_shift)
    for i in range(1, tail_steps + 1):
        s = (v < 0).astype(np.int64)
        if i == 2:
            ref = s
        a = (d >> (i - 1)) & 1
        b = (d >> max(0, i - 2)) & 1
        if i == 1:
            c = s
        elif i == 2:
            c = 1 - s
        elif i <= mux_stop:
            c = np.where(s == ref, b, a)
        elif i < tail_steps:
            c = a
        else:
            c = (d >> min(d_bits - 1, i)) & 1
        p = int(i == tail_steps)
        sh = i + p
        v = v - (1 - 2 * s) * (((d >> sh) + c) << p)
        v = _wrap(v, d_bits + 1 - i)
        y = y * 2 + (v >= 0)
    return y, v


def reference_chunk(x: np.ndarray):
    """Exact 64-bit target and tolerance from verify_submission_invsqrt.py."""
    # Vectorized exact integer sqrt using float64 seed + 2 Newton iterations (exact for all x in 1..3133452!)
    # Let's verify exactness: 2^130 // x has 109..130 bits, float64 gives 53 bits, 2 Newton iters in Python int?
    # Even faster: math.isqrt in list comp takes ~0.18s for 250k ints!
    from math import isqrt
    N130 = 1 << 130
    rs = [isqrt(N130 // int(v)) for v in x]
    targ = np.array([((r + 1) >> 1) & ((1 << 64) - 1) for r in rs], dtype=np.uint64)
    tol = np.array([r >> 25 for r in rs], dtype=np.int64)
    return targ, tol


def eval_full_domain(m: int, F1: int, rows1: int, F2: int, rows2: int,
                     shift_L: int = 7, U_shift: int = 27, mux_stop: int = 3,
                     run_lp: bool = True, exact_ref_cache: list | None = None) -> dict:
    """Evaluate bit-exact recurrence over ALL 3,133,449 inputs x in [4, 3133452]."""
    t0 = time.perf_counter()
    P_shift = rows2 + m - 1  # m=7,rows2=18 -> 24? Wait: P = 2^(26-rows1) * D/d?
    # Check P scale: D represents S * 2^(rows1 + m - 9).
    # DIV2 runs rows2 steps starting at sh = (rows1 - m - 1) - 1, ending at sh = rows1 - m - 1 - rows2.
    # Final P = D * 2^(rows2 - (rows1 - m - 1)) / d = S * 2^(rows2 + 2m - 8) / d = eps * 2^(rows2 + m + 1)!
    # Check m=7, rows2=18: 18 + 7 + 1 = 26!
    # Check m=6, rows2=19: 19 + 6 + 1 = 26!
    # Check m=5, rows2=20: 20 + 5 + 1 = 26!
    # Check m=6, rows2=18: 18 + 6 + 1 = 25 (so U_shift = 26)!
    P_shift_bits = rows2 + m + 1
    assert U_shift == P_shift_bits + 1, f"U_shift={U_shift} must equal P_shift_bits+1={P_shift_bits+1}"

    h_tbl, h_half = ho_table_m(m, shift_L=shift_L, P_shift_bits=P_shift_bits)

    # First pass: collect nominal errors + worst candidate rows for cutting-plane LP
    nom_fails = 0
    worst_ratio = 0.0
    worst_x = 0
    min_slack_nom = 1 << 62
    max_abs_err = 0

    # For cutting-plane LP: keep initial sample of ~1500 worst/diverse inputs across chunks
    # Then iteratively verify against ALL 3.13M inputs and add any violating rows until 0 violations!
    cand_x = []
    cand_w = []
    cand_e = []
    cand_t = []

    # Cache all (w, err, tol) would use 3.13M * 24 bytes = 75 MB -> EASILY fits in 500 MiB RAM!
    # Wait: 3,133,449 * 8 bytes = 25 MB per array! 3 arrays = 75 MB!
    # That makes exact cutting-plane LP over ALL 3.13M inputs take < 2 seconds!
    N_all = MAX_X - 3
    all_w = np.empty(N_all, dtype=np.uint64)
    all_err = np.empty(N_all, dtype=np.int64)
    all_tol = np.empty(N_all, dtype=np.int64)

    for ci, start in enumerate(range(4, MAX_X + 1, CHUNK)):
        end = min(MAX_X + 1, start + CHUNK)
        xs = np.arange(start, end, dtype=np.int64)
        k, _, q, dr = norm_root_m(xs, m)
        s, _ = div1_m(q, dr, m, F1=F1, rows=rows1)
        D = div2_dividend_m(s, k, rows1)
        # Note: fold k=9 bit into D[1] just like fusion36? Wait: CODE=(0,1,2) XORs 0,1,2 into D[0..1]
        # for k=7,8,9! Let's include exact CODE=(0,1,2) so k=8,9 perturbations are faithfully priced!
        D_in = D ^ np.where(k <= 7, 0, np.where(k == 8, 1, 2))
        _, P = div2_m(q, D_in, m, rows1=rows1, F2=F2, rows2=rows2)
        idx = np.clip((P >> shift_L) + h_half, 0, len(h_tbl) - 1)
        u = 2 * P + h_tbl[idx]
        # Check u fits in signed (U_shift - m)-bit register (e.g. m=7: 20b, m=6: 21b, m=5: 22b)
        u_lim = 1 << (U_shift - m - 1)
        u_ovf = int(np.sum((u < -u_lim) | (u >= u_lim)))
        y, _ = main_m(q, u, m, U_shift=U_shift, mux_stop=mux_stop)
        w = observable(y, k).astype(np.uint64)

        if exact_ref_cache is not None:
            targ, tol = exact_ref_cache[ci]
        else:
            targ, tol = reference_chunk(xs)

        # Signed modular error: (w << 28) - targ
        err = ((w << np.uint64(28)) - targ).view(np.int64)
        sl = start - 4
        el = end - 4
        all_w[sl:el] = w
        all_err[sl:el] = err
        all_tol[sl:el] = tol

        abs_e = np.abs(err)
        fails = int(np.sum(abs_e > tol))
        nom_fails += fails
        slack = tol - abs_e
        mi = int(np.argmin(slack))
        if int(slack[mi]) < min_slack_nom:
            min_slack_nom = int(slack[mi])
            worst_x = int(xs[mi])
        rat = float(np.max(abs_e / tol))
        if rat > worst_ratio:
            worst_ratio = rat
        if int(np.max(abs_e)) > max_abs_err:
            max_abs_err = int(np.max(abs_e))

    res = dict(
        m=m, F1=F1, rows1=rows1, F2=F2, rows2=rows2, shift_L=shift_L, U_shift=U_shift, mux_stop=mux_stop,
        nom_fails=nom_fails, nom_min_slack=min_slack_nom, nom_worst_x=worst_x,
        nom_worst_ratio=round(worst_ratio, 5),
        eval_s=round(time.perf_counter() - t0, 2),
    )

    if not run_lp:
        return res

    # Exact cutting-plane minimax LP on the 33 fine rotations (bits 0..32) + constant bias b!
    # Minimize -margin s.t. |err_i + b + sum_{j=0..32} d_j * bit_j(w_i)| <= tol_i - margin for ALL 3,133,449 x!
    # Note: constant bias b is realized via free phase offset (complementing controls / S/T offset, same as fusion36).
    # Initialize active set with top-1000 largest positive and top-1000 largest negative residuals.
    pos_idx = np.argpartition(-all_err + all_tol, 1000)[:1000]  # wait: want largest err - tol!
    pos_idx = np.argpartition(-(all_err - all_tol), 1000)[:1000]
    neg_idx = np.argpartition(-(-all_err - all_tol), 1000)[:1000]
    active = set(pos_idx.tolist()) | set(neg_idx.tolist())
    # Also add small-x values (4..512) since high-k classes have tight constraints
    active.update(range(min(512, N_all)))

    c_obj = np.zeros(35, dtype=np.float64)
    c_obj[34] = -1.0  # maximize margin M (variable 34)
    # Variables: d[0..32] (0..32), bias (33), margin M (34)
    # Scale ticks by 1e-9 for numerical stability in HiGHS!
    SCALE = 1e-9
    bounds = [(None, None)] * 35

    lp_ok = False
    lp_margin = -1e18
    lp_worst_x = 0
    lp_iters = 0
    d_int = np.zeros(33, dtype=np.int64)
    b_int = 0

    for it in range(1, 25):
        lp_iters = it
        idx_arr = np.fromiter(active, dtype=np.int64)
        w_sub = all_w[idx_arr]
        e_sub = all_err[idx_arr].astype(np.float64) * SCALE
        t_sub = all_tol[idx_arr].astype(np.float64) * SCALE
        A_sub = ((w_sub[:, None] >> np.arange(33, dtype=np.uint64)) & np.uint64(1)).astype(np.float64)
        ones = np.ones((len(idx_arr), 1), dtype=np.float64)
        # Constraints:
        #   A d + b + M <= tol - err
        #  -A d - b + M <= tol + err
        A_ub = np.vstack([
            np.hstack([A_sub, ones, ones]),
            np.hstack([-A_sub, -ones, ones]),
        ])
        b_ub = np.concatenate([t_sub - e_sub, t_sub + e_sub])
        sol = linprog(c_obj, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
        if not sol.success:
            break
        d_f = sol.x[:33]
        b_f = sol.x[33]
        M_f = sol.x[34]

        # Evaluate integer-rounded deltas on ALL 3,133,449 inputs!
        d_int = np.rint(d_f / SCALE).astype(np.int64)
        b_int = int(round(b_f / SCALE))
        # Fast chunked dot product over all 3.13M rows using 3-byte lookup tables (11+11+11 bits = 3x 2048 LUTs)!
        lut0 = np.zeros(1 << 11, dtype=np.int64)
        lut1 = np.zeros(1 << 11, dtype=np.int64)
        lut2 = np.zeros(1 << 11, dtype=np.int64)
        for bit in range(11):
            m_b = 1 << bit
            for v in range(1 << 11):
                if v & m_b:
                    lut0[v] += d_int[bit]
                    lut1[v] += d_int[bit + 11]
                    lut2[v] += d_int[bit + 22]
        corr = (
            b_int
            + lut0[all_w & np.uint64(0x7FF)]
            + lut1[(all_w >> np.uint64(11)) & np.uint64(0x7FF)]
            + lut2[(all_w >> np.uint64(22)) & np.uint64(0x7FF)]
        )
        new_err = all_err + corr
        slack = all_tol - np.abs(new_err)
        min_sl = int(np.min(slack))
        worst_i = int(np.argmin(slack))
        lp_margin = min_sl
        lp_worst_x = worst_i + 4

        # Check stopping condition: M_f / SCALE - min_sl < 5000 ticks (converged!)
        gap = (M_f / SCALE) - min_sl
        if gap < 5000.0:
            lp_ok = min_sl > 0
            break
        # Add worst 200 violating rows
        viol = np.argpartition(slack, 200)[:200]
        before = len(active)
        active.update(viol.tolist())
        if len(active) == before:
            lp_ok = min_sl > 0
            break

    lp_fails = int(np.sum(slack < 0))
    if lp_margin > 0:
        # Exact official verifier rotation charge formula (33 arbitrary rotations + 1 direct T = 0.25)
        c_rot_only = 33.0 / 4.0 * (0.56 * math.log2((2**64) * 33.0 / (math.pi * lp_margin)) + 5.3)
        c_phase = c_rot_only + 0.25
    else:
        c_rot_only = None
        c_phase = None

    res.update(
        lp_iters=lp_iters,
        lp_fails=lp_fails,
        lp_margin=int(lp_margin),
        lp_worst_x=int(lp_worst_x),
        c_rot_only=round(c_rot_only, 4) if c_rot_only is not None else None,
        c_phase=round(c_phase, 4) if c_phase is not None else None,
        total_s=round(time.perf_counter() - t0, 2),
    )
    return res


if __name__ == "__main__":
    print("Precomputing exact 64-bit reference target & tolerance for all 3,133,449 inputs...", flush=True)
    t0 = time.perf_counter()
    ref_cache = []
    for start in range(4, MAX_X + 1, CHUNK):
        end = min(MAX_X + 1, start + CHUNK)
        ref_cache.append(reference_chunk(np.arange(start, end, dtype=np.int64)))
    print(f"Reference cached in {time.perf_counter() - t0:.2f}s", flush=True)

    configs = [
        # Control: m=7 (key13 / fusion36 family)
        (7, 5, 17, 1, 18, 7, 27, 3),
        (7, 4, 17, 1, 18, 7, 27, 3),
        (7, 4, 17, 0, 18, 7, 27, 3),
        # Target Q=35 family: m=6
        (6, 5, 18, 1, 19, 7, 27, 3),
        (6, 4, 18, 1, 19, 7, 27, 3),
        (6, 4, 18, 0, 19, 7, 27, 3),
        (6, 3, 18, 1, 19, 7, 27, 3),
        (6, 4, 18, 1, 19, 8, 27, 3),   # coarser HO (b=11 instead of 12 -> 1 fewer row in FIVE!)
        (6, 4, 17, 1, 19, 7, 27, 3),   # 1 fewer row in DIV1 (D 18b instead of 19b!)
        (6, 5, 18, 1, 18, 7, 26, 3),   # 1 fewer bit in P/U (U_shift=26!)
        # Target Q=34 family: m=5
        (5, 5, 19, 1, 20, 7, 27, 3),
        (5, 4, 19, 1, 20, 7, 27, 3),
        (5, 4, 19, 0, 20, 7, 27, 3),
        (5, 3, 19, 1, 20, 7, 27, 3),
        (5, 4, 19, 1, 20, 8, 27, 3),   # coarser HO (b=12 instead of 13!)
        (5, 4, 18, 1, 20, 7, 27, 3),   # 1 fewer row in DIV1 (D 19b!)
    ]

    results = []
    print(f"\n{'Cfg (m,F1,r1,F2,r2,shL,Ush)':28s} | {'NomFail':7s} | {'LPFail':6s} | {'LP Margin':12s} | {'WorstX':7s} | {'C_phase':8s} | {'Time':5s}", flush=True)
    print("-" * 92, flush=True)
    for cfg in configs:
        r = eval_full_domain(*cfg, run_lp=True, exact_ref_cache=ref_cache)
        results.append(r)
        lbl = f"m={cfg[0]} F1={cfg[1]} r1={cfg[2]} F2={cfg[3]} r2={cfg[4]} L={cfg[5]} U={cfg[6]}"
        cp = f"{r['c_phase']:8.4f}" if r["c_phase"] is not None else "    FAIL"
        print(f"{lbl:28s} | {r['nom_fails']:7d} | {r['lp_fails']:6d} | {r['lp_margin']:12d} | {r['lp_worst_x']:7d} | {cp} | {r['total_s']:4.1f}s", flush=True)

    out = Path(__file__).resolve().parent / "alpha1_num_results.json"
    out.write_text(json.dumps(results, indent=2) + "\n")
    print(f"\nSaved {out}", flush=True)
