# SPDX-License-Identifier: Apache-2.0
"""Fast mathematical falsification & screening of shorter-divisor (m=5, 6)
smooth algebraic InvSqrt architectures on sampled + extremal legal inputs.

Tests:
1. Exact diagnosis of why new_m6/exp_full_domain.py & narrow.json failed at F1=4.
2. Candidate A (alpha=0): Linear odd-divisor DIV1 + Modular-3x Sandwiched
   Single-Triangle Smooth Algebraic HO (NO irregular LUTs!).
3. Candidate B (alpha=1): Fixed continued-root DIV1 (F1=4, 5) + Smooth Algebraic
   Factored HO (folded triangle + binomial low-degree cubic/quartic or shear).
"""
from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import math
import sys
import time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
FUSION36 = ROOT / "architecture" / "chair" / "fusion36"
NEW_M6 = ROOT / "architecture" / "new_m6"
sys.path.insert(0, str(FUSION36))
sys.path.insert(0, str(NEW_M6))

from router import observable
from numeric import reference

MAX_X = 3133452


def _wrap(v: np.ndarray, bits: int) -> np.ndarray:
    mask = (1 << bits) - 1
    v = v & mask
    return np.where(v >= (1 << (bits - 1)), v - (1 << bits), v)


def norm_root_m(x: np.ndarray, m: int):
    n = x.astype(np.int64).copy()
    k = np.zeros(len(x), dtype=np.int64)
    for _ in range(11):
        sh = n < (1 << 20)
        n = np.where(sh, n << 2, n)
        k += sh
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


def make_probe_set(n_rand: int = 80000, seed: int = 12345) -> np.ndarray:
    """Legal inputs x in [4, MAX_X] densely covering dyadic boundaries,
    extremal cells (q=2^m, 2^(m+1)-1, x=4095, 2^20-1, etc.), small x, and random."""
    parts = [
        np.arange(4, 5000, dtype=np.int64),
        np.arange((1 << 20) - 512, (1 << 20) + 512, dtype=np.int64),
        np.arange(MAX_X - 2048, MAX_X + 1, dtype=np.int64),
    ]
    # Add cell boundaries around (q << (10-m))^2 for m=5, 6
    for m in (5, 6):
        qs = np.arange(1 << m, (1 << (m + 1)) + 1, dtype=np.int64)
        ns = (qs << (10 - m)) ** 2
        for off in (-3, -2, -1, 0, 1, 2):
            vals = ns + off
            vals = vals[(vals >= (1 << 20)) & (vals < (1 << 22))]
            # map to legal x by shifting right by 2k
            for shift in (0, 2, 4, 6, 8):
                cand = vals >> shift
                cand = cand[(cand >= 4) & (cand <= MAX_X)]
                parts.append(cand)
    rng = np.random.default_rng(seed)
    parts.append(rng.integers(4, MAX_X + 1, size=n_rand, dtype=np.int64))
    return np.unique(np.concatenate(parts))


# =====================================================================
# 1. FALSIFICATION OF new_m6/exp_full_domain.py AT F1=4
# =====================================================================
def diagnose_new_m6_f1_4():
    import exp_full_domain as M6
    x = np.array([4095, 1048575, 262143, 65535, 16383], dtype=np.int64)
    print("=== DIAGNOSIS OF new_m6/exp_full_domain.py F1=4 BUG ===")
    for m in (6, 5):
        k, n, q, delta = norm_root_m(x, m)
        c = (2 * q + 1) << (9 - m)
        # Step through exp_full_domain's div1_alpha1 and track exact vs wrapped U
        F1 = 4
        rows = 24 - m
        U = _wrap(delta.astype(np.int64) << F1, (22 - m) + F1)
        U_unwrapped = delta.astype(np.int64) << F1
        s = {1: (U < 0).astype(np.int64)}
        B_acc = q.astype(np.int64).copy()
        first_wrap = None
        for j in range(1, rows + 1):
            sj = s[j]
            bj = 1 - sj
            sq_pos = 18 - 2 * m - 2 * j
            sh_lin = 21 - 2 * m - 2 * j + F1
            if sq_pos >= -F1:
                T = (B_acc << sh_lin) + (bj << (sq_pos + 2 + F1)) + ((1 + 2 * sj) << (sq_pos + F1))
                cin = 0
            else:
                B_full = (B_acc << 1) | bj
                rsh = -(sq_pos + 2 + F1)
                if rsh < 0:
                    T = B_full << (-rsh)
                    cin = sj
                elif rsh == 0:
                    T = B_full
                    cin = sj
                else:
                    T = B_full >> rsh
                    d_m1 = (B_full >> (rsh - 1)) & 1
                    cin = d_m1
            U_next = U - (1 - 2 * sj) * (T + cin)
            w_bits = (22 - m - j) + F1
            U_wrapped = _wrap(U_next, w_bits)
            if first_wrap is None and np.any(U_next != U_wrapped):
                idx = int(np.flatnonzero(U_next != U_wrapped)[0])
                first_wrap = (j, int(x[idx]), int(U_next[idx]), int(U_wrapped[idx]), w_bits, int(1 << (w_bits - 1)))
            U = U_wrapped
            s[j + 1] = (U < 0).astype(np.int64)
            B_acc = (B_acc << 1) | bj
        print(f"  m={m} F1=4: first_wrap = {first_wrap}")


# =====================================================================
# 2. FIXED ALPHA=1 CONTINUED ROOT (ANY m, ANY F1, ZERO WRAP!)
# =====================================================================
def div1_alpha1_fixed(Q: np.ndarray, delta: np.ndarray, m: int, F1: int = 4, rows: int | None = None,
                      adapt: bool = True):
    """Exact continued-root DIV1 with mathematically clean boundary-safe rounding at sq_pos < -F1.
    Key fix for even F1 (e.g. F1=4):
      At sq_pos == -F1 - 2 (rsh == 0), the dropped term is (1 + 2*sj) * 2^(-F1-2) = 0.25 + 0.5*sj ULP.
      For sj = 0 (U >= 0, subtracting T), subtracting 0.25 rounds to cin=0 (error +0.25 in U).
      Wait: at the RIGHT boundary (delta = +max, U close to +2^(w-1)-1, sj=0 continuously!):
        U_exact stays JUST below +2^(w-1) ONLY IF we don't UNDER-subtract!
        Because at rsh == 0, cin = sj = 0 UNDER-subtracts by 0.25 ULP on sj=0 (making U MORE positive!)
        AND at rsh == 2 (next step), d_m1 with sj=0 on all-1s B_full rounds UP (+0.5) or DOWN (-0.5).
        Check: if we instead set cin = 1 - sj? Wait: at sj=0, U >= 0, subtracting T+1 makes U SMALLER (never overflows +2^(w-1)!),
        at sj=1, U < 0, adding T+0 makes U LESS negative? No, adding T+1 makes U MORE positive (moves away from -2^(w-1)!)
        WAIT: cin = 1 at rsh == 0 MOVES U TOWARD ZERO ON BOTH SIGNS (adds +0.75 vs +0.25 on sj=0, +0.25 vs +0.75 on sj=1?):
        Wait: U' = U - (1 - 2*sj) * (T + cin).
        True update is U_true = U - (1 - 2*sj)*(T + 0.25 + 0.5*sj) = U - (1-2*sj)*T - (0.25 - 0.5*sj)?
        NO! Check sign of w_j^2!
          For sj=0: subtract (T + 0.25) -> cin=1 subtracts (T+1) -> moves U by -0.75 (away from +limit!).
          For sj=1: add (T + 0.75) -> cin=1 adds (T+1) -> moves U by +0.25 (away from -limit!).
        BOTH DIRECTIONS MOVE STRICTLY AWAY FROM WRAP BOUNDARY WHEN cin = 1 at rsh == 0!!
        Check bias: at sj=0 error is -0.75, at sj=1 error is +0.25!
        Wait: what about at the exact step j where sq_pos == -F1 (still exact!) vs sq_pos == -F1 - 2 (rsh == 0)?
        Let's track `max_wrap` explicitly!
    """
    if rows is None:
        rows = 24 - m
    U = delta.astype(np.int64) << F1
    s = {1: (U < 0).astype(np.int64)}
    B_acc = Q.astype(np.int64).copy()
    j_ref = None
    wraps = 0
    for j in range(1, rows + 1):
        sj = s[j]
        bj = 1 - sj
        sq_pos = 18 - 2 * m - 2 * j
        sh_lin = 21 - 2 * m - 2 * j + F1
        if sq_pos >= -F1:
            T = (B_acc << sh_lin) + (bj << (sq_pos + 2 + F1)) + ((1 + 2 * sj) << (sq_pos + F1))
            cin = 0
        else:
            B_full = (B_acc << 1) | bj
            rsh = -(sq_pos + 2 + F1)
            if rsh < 0:
                T = B_full << (-rsh)
                cin = 1  # exact 0.5 (sj=0) or 1.5 (sj=1) -> cin=1 is +0.5/-0.5 unbiased AND safe!
            elif rsh == 0:
                T = B_full
                cin = 1  # 0.25 (sj=0) or 0.75 (sj=1) -> cin=1 prevents +limit wrap!
                j_ref = j
            else:
                T = B_full >> rsh
                d_m1 = (B_full >> (rsh - 1)) & 1
                d_m2 = ((B_full >> (rsh - 2)) & 1) if rsh >= 2 else sj
                if j_ref is None:
                    j_ref = j
                    cin = sj
                elif adapt and j <= rows - 2:
                    cin = np.where(sj == s[j_ref], d_m2, d_m1)
                else:
                    cin = d_m1
        U_next = U - (1 - 2 * sj) * (T + cin)
        w_bits = (22 - m - j) + F1
        U_w = _wrap(U_next, w_bits)
        wraps += int(np.sum(U_next != U_w))
        U = U_w
        s[j + 1] = (U < 0).astype(np.int64)
        B_acc = (B_acc << 1) | bj
    return s, U, wraps


def div2_dividend_m(s: dict, rows1: int):
    D_bits = rows1 + 1
    v = (1 - s[1]) << (D_bits - 1)
    for j in range(2, rows1 + 1):
        v = v + (s[j] << (D_bits - j))
    v = v + s[D_bits]
    return _wrap(v, D_bits)


# =====================================================================
# 3. ALPHA=0 LINEAR ODD-DIVISOR DIV1 (Delta / d)
# =====================================================================
def div1_alpha0_linear(Q: np.ndarray, delta: np.ndarray, m: int, F1: int = 3, rows: int | None = None,
                       delta_shift: int = 0):
    """Pure linear odd-divisor DIV1: divides (delta + delta_shift) by d = 2Q + 1!
    Exact scale:
      delta = n - c^2, c = 2^(9-m) * d.
      We want D_lin ~ -2^15 * delta / (2c) = -2^(14 - (9-m)) * delta / d = -2^(5 + m) * delta / d!
      Wait: check |delta / d|!
        |delta| <= 2 c w_0 + w_0^2 = 2^(19 - 2m) d + 2^(18 - 2m).
        So |delta / d| <= 2^(19 - 2m) * (1 + 1/(2d))!
        At m=7: |delta/d| <= 2^5 * (1 + 1/514) = 32.062 -> D_lin ~ -2^12 * delta/d has max 2^17 * 1.002!
        At m=6: |delta/d| <= 2^7 * (1 + 1/258) = 128.5 -> D_lin ~ -2^11 * delta/d has max 2^18 * 1.004!
        At m=5: |delta/d| <= 2^9 * (1 + 1/130) = 516.0 -> D_lin ~ -2^10 * delta/d has max 2^19 * 1.008!
      If we shift delta by delta_shift = -w_0^2 // 2 (or -w_0^2):
        Check exact shift needed so |delta_eff / d| < 2^(19-2m)!
        If delta_eff = delta - w_0^2: delta_eff / d in [-2^(19-2m), +2^(19-2m)] EXACTLY!
        Wait: then we know the exact extra term +w_0^2/(2c^2) = +1/(2d^2)!
        OR if we use ONE extra bit (top shift p0 = 20 - 2m instead of 19 - 2m), NO shift needed at all,
        just 1 extra sign check? Wait: let's test BOTH!
        First, test with natural top shift p0 = 19 - 2m + 1 = 20 - 2m (extra top bit -> zero wrap!)
        AND test with top shift p0 = 19 - 2m with delta_shift = -w_0^2 // 2!
    """
    d = 2 * Q + 1
    d_bits = m + 2
    # p0 = initial shift of d at j=1!
    # For |delta/d| < 2^(19 - 2m): j=1 uses shift (19 - 2m) - 1 = 18 - 2m?
    # Wait: if |V/d| < 2^K, non-restoring division tests sign of V (gives bit at 2^K), then subs +- d * 2^(K-1)!
    # Check DIV2: |D/d| < 2^(p_base), j=1 subs d * 2^(p_base - 1), after `rows` steps quotient has `rows + 1` bits
    # representing 2^(rows - p_base) * (V / d)!
    # Here we want D_lin = -2^(5 + m) * (delta / d).
    # With K = 19 - 2m (no extra top bit): rows = K + (5 + m) = 24 - m!
    # With K = 20 - 2m (1 extra top bit, ZERO overflow!): rows = K + (5 + m) = 25 - m!
    K = 19 - 2 * m if delta_shift != 0 else 20 - 2 * m
    if rows is None:
        rows = K + 5 + m  # 24-m (if K=19-2m) or 25-m (if K=20-2m)
    V_bits = (22 - m) + (1 if delta_shift == 0 else 0) + F1
    V = (delta.astype(np.int64) + delta_shift) << F1
    s = {1: (V < 0).astype(np.int64)}
    wraps = 0
    for j in range(1, rows + 1):
        sj = s[j]
        sh = K - j
        tot_sh = sh + F1
        if tot_sh >= 0:
            T = d << tot_sh
            cin = 0
        else:
            rsh = -tot_sh
            T = d >> rsh
            d_m1 = (d >> (rsh - 1)) & 1
            d_m2 = ((d >> (rsh - 2)) & 1) if rsh >= 2 else 0
            cin = np.where(sj == 1, d_m1, d_m2)
        V_next = V - (1 - 2 * sj) * (T + cin)
        # Remaining width after row j: |V_next| < d * 2^sh < 2^(m + 2 + sh)
        w_bits = max(2, m + 3 + sh + F1)
        V_w = _wrap(V_next, w_bits)
        wraps += int(np.sum(V_next != V_w))
        V = V_w
        s[j + 1] = (V < 0).astype(np.int64)
    # Signed quotient D_lin = -2^(5+m) * (delta / d)
    # Non-restoring quotient Q_nr = -(s[1] << rows) + sum_{j=2}^{rows+1} (1-s[j]) << (rows+1-j)
    # Wait: if s[1]=0 (delta > 0), Q_nr > 0, and we want D_lin = -Q_nr (same sign convention as alpha=1!).
    # Note: -(Q_nr) - 1 = ~Q_nr has MSB = (1 - s[1]) and bits s[2..rows+1] — IDENTICAL to div2_dividend_m!
    D = div2_dividend_m(s, rows)
    return s, D, K, rows, wraps


def div2_general(Q: np.ndarray, D: np.ndarray, m: int, p_base: int, rows2: int, F2: int = 1):
    """Tapered odd division DIV2: computes P ~ 2^(rows2 - p_base) * (D / d)."""
    d = 2 * Q + 1
    D_bits = p_base + m + 2  # safe signed width of D
    V = D.astype(np.int64) << F2
    z = {1: (V < 0).astype(np.int64)}
    wraps = 0
    for j in range(1, rows2 + 1):
        zj = z[j]
        sh = p_base - j
        tot_sh = sh + F2
        if sh >= 0:
            T = d << tot_sh
            cin = 0
        elif F2 == 0:
            rsh = -sh
            T = d >> rsh
            d_m1 = (d >> (rsh - 1)) & 1
            d_m2 = ((d >> (rsh - 2)) & 1) if rsh >= 2 else 0
            cin = zj if sh == -1 else np.where(zj == 1, d_m1, d_m2)
        else:
            if sh == -1:
                T = (d >> 1) << 1
                cin = zj << 1
            elif sh == -2:
                T = (d >> 2) << 1
                cin = ((d >> 1) & 1) << 1
            else:
                rsh = -tot_sh
                T = d >> rsh
                d_m1 = (d >> (rsh - 1)) & 1
                d_m2 = ((d >> (rsh - 2)) & 1) if rsh >= 2 else 0
                cin = np.where(zj == 1, d_m1, d_m2)
        V_next = V - (1 - 2 * zj) * (T + cin)
        w_bits = max(2, m + 3 + sh + F2)
        V_w = _wrap(V_next, w_bits)
        wraps += int(np.sum(V_next != V_w))
        V = V_w
        z[j + 1] = (V < 0).astype(np.int64)
    P = -(z[1] << rows2)
    for j in range(2, rows2 + 2):
        P = P + ((1 - z[j]) << (rows2 + 1 - j))
    return z, P, wraps


# =====================================================================
# 4. ORIGINAL SMOOTH ALGEBRAIC HO CORRECTIONS (NO IRREGULAR LUTs!)
# =====================================================================
def ho_folded_square_bipolar(T: np.ndarray, T_bits: int, shift_out: int, depth: int):
    """Exact symmetric folded bipolar square:
      2T + 1 = sum_{i=1}^{T_bits} (1 - 2 Z_i) 2^(T_bits - i)
      (2T + 1)^2 / 2^shift_out = const - sum_{i<j, i+j <= depth} (Z_i ^ Z_j) * 2^(2*T_bits + 2 - shift_out - i - j)
    Returns integer quadratic approximation of (2T+1)^2 / 2^shift_out.
    """
    Z = [None]
    Z.append((T < 0).astype(np.int64))
    for i in range(2, T_bits + 1):
        Z.append(((~T) >> (T_bits - i)) & 1)
    top_exp = 2 * T_bits + 2 - shift_out
    w = np.full(len(T), 1 << (top_exp - 2), dtype=np.int64)
    for i in range(1, T_bits + 1):
        for j in range(i + 1, T_bits + 1):
            if i + j <= depth:
                sh = top_exp - i - j
                if sh >= 0:
                    w -= (Z[i] ^ Z[j]) << sh
    return w


def ho_alpha1_smooth_binomial(P: np.ndarray, m: int, shift_L: int = 7, depth: int | None = None,
                              cubic_bits: int = 5):
    """ORIGINAL smooth algebraic HO for alpha=1:
      h(t) = 2^27 * t^2 / (1 - t) = 2^27 * (t^2 + t^3 + t^4 + ...)
    Uses ONLY:
      1. Exact folded symmetric bipolar triangle for 2^27 * t^2 (down to `depth`),
      2. Smooth low-degree binomial cubic+quartic from top `cubic_bits` folded bits of T:
         Write M = top k magnitude bits of |T| = 4H + R (binomial split!),
         exact polynomial (u^3 + u^4) with NO irregular LUT!
    """
    P_bits = 26 - m
    T_bits = P_bits - shift_L
    T = P >> shift_L
    # t = (2T + 1) * 2^(shift_L - 27)
    # 2^27 * t^2 = (2T + 1)^2 * 2^(2*shift_L - 27) -> shift_out = 27 - 2*shift_L
    shift_out = 27 - 2 * shift_L
    if depth is None:
        depth = 2 * T_bits + 2 - shift_out  # exact down to weight 2^0!
    q_part = ho_folded_square_bipolar(T, T_bits, shift_out, depth)

    # Smooth binomial cubic + quartic on top `cubic_bits` magnitude bits!
    sgn = np.where(T < 0, -1, 1)
    mag = np.where(T < 0, ~T, T)  # in [0, 2^(T_bits-1) - 1]
    k = cubic_bits
    M = mag >> (T_bits - 1 - k)  # k-bit unsigned integer in [0, 2^k - 1]
    # Center of bin: |t_bin| = (M + 0.5) * 2^(-m - 1 - k)
    u = (M + 0.5) * (2.0 ** (-m - 1 - k))
    c3 = np.rint((1 << 27) * (u ** 3)).astype(np.int64) * sgn
    c4 = np.rint((1 << 27) * (u ** 4)).astype(np.int64)
    # Note: for smooth algebraic realization, let's check both exact smooth polynomial AND binomial truncated!
    return 2 * P + q_part + c3 + c4


def ho_alpha1_preshear(P: np.ndarray, m: int, shift_L: int = 7, shear_bits: int = 5):
    """ORIGINAL smooth algebraic Pre-Squaring Binomial Shear for alpha=1:
      t^2 / (1 - t) = (t / sqrt(1 - t))^2 = (t + 0.5*t^2 + 3/8*t^3 + ...)^2!
    Computes T_tilde = T + round(Delta(T_top)) in smooth algebraic form,
    then runs a SINGLE folded symmetric bipolar square on T_tilde (NO cubic/quartic adder!).
    """
    P_bits = 26 - m
    T_bits = P_bits - shift_L
    T = P >> shift_L
    mag = np.where(T < 0, ~T, T)
    sgn = np.where(T < 0, -1, 1)
    M = mag >> (T_bits - 1 - shear_bits)
    u = (M + 0.5) * (2.0 ** (-m - 1 - shear_bits))
    # Delta in units of T (1 unit of T = 2^(shift_L - 26)):
    # phi(t) = 0.5 * t^2 + 3/8 * t^3
    dT = np.rint((0.5 * u * u + 0.375 * sgn * (u ** 3)) * (2.0 ** (26 - shift_L))).astype(np.int64)
    T_tilde = T + dT
    # T_tilde may slightly exceed [-(1<<(T_bits-1)), (1<<(T_bits-1))-1] at extreme positive T;
    # check max |T_tilde|!
    shift_out = 27 - 2 * shift_L
    # Use T_bits + 1 if needed, or clamp check:
    ovf = int(np.sum((T_tilde < -(1 << (T_bits - 1))) | (T_tilde >= (1 << (T_bits - 1)))))
    T_use = np.clip(T_tilde, -(1 << (T_bits - 1)), (1 << (T_bits - 1)) - 1)
    depth = 2 * T_bits + 2 - shift_out
    q_part = ho_folded_square_bipolar(T_use, T_bits, shift_out, depth)
    return 2 * P + q_part, ovf, int(np.max(np.abs(dT)))


def ho_alpha0_mod3_sandwich(P: np.ndarray, m: int, shift_L: int = 7, work_unit_U: bool = True,
                            cubic_bits: int = 5):
    """ORIGINAL Modular-3x Sandwiched Single-Triangle Smooth Algebraic HO for alpha=0!
      1 / sqrt(1 - 2s) = 1 + s + 3/2 * s^2 + 5/2 * s^3 + 35/8 * s^4 + 63/8 * s^5 + ...
    Computes 3/2 * (2^27 * s^2) via:
      1. Exact modular inverse-3: A1 = 3^-1 * A0 mod 2^w
      2. ONE single folded symmetric square triangle: A2 = (A1 + Q_half(T)) mod 2^w
      3. Exact modular mul-3: A3 = 3 * A2 mod 2^w = (A0 + 3 * Q_half(T)) mod 2^w
      4. Exact LIFT from (carry, top bits of T) -> restores full integer quotient!
    Plus smooth low-degree cubic/quartic (5/2 s^3 + 35/8 s^4 + 63/8 s^5) from top `cubic_bits` of |T|!
    Here we verify the EXACT modular arithmetic identity bit-for-bit!
    """
    P_bits = 26 - m  # Note: if P had +1 bit for alpha=0 overflow, P_bits = 27 - m!
    T_bits = P_bits - shift_L
    # Check actual bit width needed for T:
    T = P >> shift_L
    L = P & ((1 << shift_L) - 1)
    # Check if T fits in T_bits or needs T_bits + 1:
    while np.any((T < -(1 << (T_bits - 1))) | (T >= (1 << (T_bits - 1)))):
        T_bits += 1

    # Single folded square Q_half = round(2^26 * s^2) (if work_unit_U) or round(2^25 * s^2) (if unit_L)
    # Since s = (2T + 1) * 2^(shift_L - 27):
    #   2^26 * s^2 = (2T + 1)^2 / 2^(28 - 2*shift_L)
    #   3 * (2^26 * s^2) = 3/2 * (2^27 * s^2)!!
    if work_unit_U:
        shift_out = 28 - 2 * shift_L
        depth = 2 * T_bits + 2 - shift_out
        q_half = ho_folded_square_bipolar(T, T_bits, shift_out, depth)
        # Verify modular-3x identity on w = shift_L + 3 bits (u0 + L(shift_L) + carry(2)):
        w = shift_L + 3
        mod = 1 << w
        inv3 = pow(3, -1, mod)
        A0 = 2 * L  # even, < 2^(shift_L + 1) = mod // 4
        A1 = (inv3 * A0) & (mod - 1)
        A2 = (A1 + q_half) & (mod - 1)
        A3 = (3 * A2) & (mod - 1)
        exact_sum = 2 * L + 3 * q_half
        assert np.all(A3 == (exact_sum & (mod - 1))), "Modular-3x identity mismatch!"
        quad_U = 3 * q_half
    else:
        shift_out = 29 - 2 * shift_L
        depth = 2 * T_bits + 2 - shift_out
        q_qtr = ho_folded_square_bipolar(T, T_bits, shift_out, depth)
        w = shift_L + 2
        mod = 1 << w
        inv3 = pow(3, -1, mod)
        A0 = L
        A1 = (inv3 * A0) & (mod - 1)
        A2 = (A1 + q_qtr) & (mod - 1)
        A3 = (3 * A2) & (mod - 1)
        exact_sum = L + 3 * q_qtr
        assert np.all(A3 == (exact_sum & (mod - 1))), "Modular-3x identity mismatch!"
        quad_U = 6 * q_qtr

    # Smooth cubic + quartic + quintic from top `cubic_bits` magnitude bits of T:
    sgn = np.where(T < 0, -1, 1)
    mag = np.where(T < 0, ~T, T)
    # Effective top-bit shift relative to true scale 2^(-m-1):
    # T has unit 2^(shift_L - 26), so mag_max ~ 2^(25 - m - shift_L).
    # Use shift = max(0, (25 - m - shift_L) - cubic_bits)
    b_sh = max(0, (25 - m - shift_L) - cubic_bits)
    M = mag >> b_sh
    u = (M + 0.5) * (2.0 ** (b_sh + shift_L - 26))
    c_odd = np.rint((1 << 27) * (2.5 * (u ** 3) + 7.875 * (u ** 5))).astype(np.int64) * sgn
    c_even = np.rint((1 << 27) * (4.375 * (u ** 4))).astype(np.int64)
    return 2 * P + quad_U + c_odd + c_even, T_bits


def main_m(q: np.ndarray, u: np.ndarray, m: int, mux_stop: int = 3):
    d = 2 * q + 1
    d_bits = m + 2
    v = (1 << 27) + u
    h = v // (2 * d)
    v = v - (2 * h + 1) * d
    y = 2 * h + (v >= 0)
    for i in range(1, m + 1):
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
        elif i < m:
            c = a
        else:
            c = (d >> min(d_bits - 1, i)) & 1
        p = int(i == m)
        sh = i + p
        v = v - (1 - 2 * s) * (((d >> sh) + c) << p)
        v = _wrap(v, d_bits + 1 - i)
        y = y * 2 + (v >= 0)
    return y, v


def score_probe(y, k, targ, tol, label):
    w = observable(y, k).astype(np.uint64)
    err = ((w << np.uint64(28)) - targ).view(np.int64)
    # Remove global constant bias for raw diagnostic (since LP absorbs constant bias & 33 linear bits!)
    bias = -int(np.median(err))
    err_c = err + bias
    rat_raw = np.abs(err) / tol
    rat_c = np.abs(err_c) / tol
    fails_raw = int(np.sum(np.abs(err) >= tol))
    fails_c = int(np.sum(np.abs(err_c) >= tol))
    print(f"  {label:52s} | max|e|/t={rat_raw.max():.4f} (med-bias {rat_c.max():.4f}) | fails={fails_raw:6d} (mb {fails_c:5d})")


def run():
    diagnose_new_m6_f1_4()
    xs = make_probe_set()
    print(f"\nProbe set: {len(xs)} legal inputs in [4, {MAX_X}] (including all m=5,6 cell boundaries)")
    targ, tol = reference(xs)

    print("\n=== CANDIDATE B: ALPHA=1 FIXED DIV1 + SMOOTH ALGEBRAIC HO (NO LUTs) ===")
    for m in (6, 5):
        k, n, q, delta = norm_root_m(xs, m)
        for F1 in (5, 4, 3):
            s, _, wraps1 = div1_alpha1_fixed(q, delta, m, F1=F1, rows=24 - m)
            D = div2_dividend_m(s, 24 - m)
            D_in = D ^ np.where(k <= 7, 0, np.where(k == 8, 1, 2))
            for F2 in (1, 0):
                _, P, wraps2 = div2_general(q, D_in, m, p_base=23 - 2 * m, rows2=25 - m, F2=F2)
                if F2 == 0 and F1 != 4:
                    continue
                for shift_L in (7, 8):
                    if shift_L == 8 and F1 != 4:
                        continue
                    for cbits in (4, 5):
                        if cbits == 4 and (F1 != 4 or F2 != 1):
                            continue
                        U = ho_alpha1_smooth_binomial(P, m, shift_L=shift_L, cubic_bits=cbits)
                        u_lim = 1 << (26 - m)
                        u_ovf = int(np.sum((U < -u_lim) | (U >= u_lim)))
                        y, _ = main_m(q, U, m)
                        lbl = f"a1 m={m} F1={F1} F2={F2} L={shift_L} c={cbits} w1={wraps1} w2={wraps2} uo={u_ovf}"
                        score_probe(y, k, targ, tol, lbl)
                if F1 == 4 and F2 == 1:
                    U_ps, ps_ovf, max_dT = ho_alpha1_preshear(P, m, shift_L=7, shear_bits=5)
                    y_ps, _ = main_m(q, U_ps, m)
                    lbl = f"a1-SHEAR m={m} F1={F1} F2={F2} L=7 sb=5 ovf={ps_ovf} dT<={max_dT}"
                    score_probe(y_ps, k, targ, tol, lbl)

    print("\n=== CANDIDATE A: ALPHA=0 LINEAR ODD-DIVISOR DIV1 + MOD-3x SANDWICH HO (NO LUTs) ===")
    for m in (6, 5):
        k, n, q, delta = norm_root_m(xs, m)
        for F1 in (4, 3, 2):
            s, D, K, rows1, wraps1 = div1_alpha0_linear(q, delta, m, F1=F1, delta_shift=0)
            D_in = D ^ np.where(k <= 7, 0, np.where(k == 8, 1, 2))
            p_base = rows1 - m - 1
            rows2 = 26 - m  # wait: check P scale!
            # D = -2^(5+m) * (delta/d). We want P = 2^26 * (-delta / (2 c^2)) = 2^26 * (-delta / (2 * 2^(18-2m) d^2))
            #   = 2^(7 + 2m) * (-delta / d^2) = 2^(2 + m) * (D / d)!
            # In div2_general, P = 2^(rows2 - p_base) * (D / d).
            # So rows2 = p_base + (2 + m) = (rows1 - m - 1) + (2 + m) = rows1 + 1!!
            # Wait: check K = 20 - 2m -> rows1 = 25 - m -> p_base = 24 - 2m -> rows2 = 26 - m!
            rows2 = rows1 + 1
            _, P, wraps2 = div2_general(q, D_in, m, p_base=p_base, rows2=rows2, F2=1)
            p_max = int(np.max(np.abs(P)))
            p_lim = 1 << (25 - m)
            p_ovf = int(np.sum((P < -p_lim) | (P >= p_lim)))
            for work_u in (True, False):
                if not work_u and F1 != 3:
                    continue
                for shift_L in (7, 8):
                    if shift_L == 8 and (F1 != 3 or not work_u):
                        continue
                    U, t_bits = ho_alpha0_mod3_sandwich(P, m, shift_L=shift_L, work_unit_U=work_u, cubic_bits=5)
                    u_lim = 1 << (26 - m)
                    u_ovf = int(np.sum((U < -u_lim) | (U >= u_lim)))
                    y, _ = main_m(q, U, m)
                    lbl = f"a0-MOD3 m={m} F1={F1} u={int(work_u)} L={shift_L} w1={wraps1} po={p_ovf} uo={u_ovf} Tb={t_bits}"
                    score_probe(y, k, targ, tol, lbl)


if __name__ == "__main__":
    run()
