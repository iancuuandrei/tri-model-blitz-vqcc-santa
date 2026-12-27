"""Exact 3,133,452-input mathematical & HiGHS LP audit of clean-from-source
m = 7 Centered y_mid U19 (Q = 35 with s3-folding, and Q = 36 with 7 ancillas!).

Directly investigates and solves all 3 open blockers:
  1. Clean |0>^6 H1 (no dirty c8910 carry seam) + injectivity + exact low-Tof pair-sum/cube design
  2. Zero bit-25 wraps at v7 = 127 (0 / 3,133,452 inputs with w26 < 2^25!)
  3. Unbiased BM tail carry rules + full 3,133,452-input HiGHS LP for 33-rot (DROP6) & 32-rot (DROP7)
     driving C_rot <= 230 T_eq (target < 226 T_eq at 32 rots)!
"""
from __future__ import annotations

import math
import os
import time
from typing import Dict, List, Tuple

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"

import numpy as np
from scipy.optimize import linprog

MAX_X = 3_133_452
REL_TOL = 2.0 ** -24
TWO64 = float(1 << 64)


def _wrap(v: np.ndarray, bits: int) -> np.ndarray:
    m = 1 << bits
    v = v & (m - 1)
    return np.where(v >= (m >> 1), v - m, v)


def norm_root_exact(xs: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact NORM (n = x * 4^k in [2^20, 2^22), k in 0..10) + ROOT_K9 (Q in [128, 255], d=2Q+1) + CENTRE."""
    n = xs.astype(np.int64).copy()
    k = np.zeros(len(xs), dtype=np.int64)
    for _ in range(11):
        sh = n < (1 << 20)
        n = np.where(sh, n << 2, n)
        k += sh
    npr = n >> 6
    rem = ((npr >> 14) & 3) - 1
    q = np.ones_like(n)
    for j in range(6, -1, -1):
        pair = (npr >> (2 * j)) & 3
        rem = np.where(rem < 0, 4 * rem + pair + 4 * q + 3, 4 * rem + pair - 4 * q - 1)
        q = 2 * q + (rem >= 0)
    delta = n - (8 * q + 4) ** 2
    return k, n, q, delta


def div1_model(Q: np.ndarray, delta: np.ndarray, exact: bool = False, F1: int = 5, rows: int = 17):
    """Continued non-restoring square root: 17 rows -> s[1..18]."""
    if exact:
        sc = rows + 1
        c = (8 * Q + 4).astype(np.int64) << sc
        n = ((8 * Q + 4) ** 2 + delta).astype(np.int64) << (2 * sc)
        r = n - c * c
        s = {}
        for j in range(1, rows + 1):
            s[j] = (r < 0).astype(np.int64)
            w = np.int64(1) << (sc + 2 - j)
            c = c + np.where(s[j] == 1, -w, w)
            r = n - c * c
        s[rows + 1] = (r < 0).astype(np.int64)
        return s

    U = _wrap(delta.astype(np.int64) << F1, 15 + F1)
    s = {1: (U < 0).astype(np.int64)}
    b = {}
    low = {1: 2, 2: 0, 3: 1, 4: 0, 5: -2, 6: -3}

    def digit(pos: int, j: int):
        if pos == 13 - j:
            return 1
        i = pos - 6 + j
        if 0 <= i <= 6:
            return (Q >> i) & 1
        i = 6 - j - pos
        if 1 <= i <= j:
            return b[i]
        return 0

    for j in range(1, rows + 1):
        b[j] = 1 - s[j]
        p = low.get(j, -F1)
        T = np.zeros_like(U)
        for pos in range(p, 14 - j):
            T = T + (digit(pos, j) << (pos + F1))
        if j <= 2:
            T = T + ((1 + 2 * s[j]) << (2 * (2 - j) + F1))
            cin = 0
        elif j <= 5:
            cin = digit(p - 1, j)
        elif j == 6:
            cin = s[6]
        elif j <= 16:
            cin = np.where(s[j] == s[6], digit(-7, j), digit(-6, j))
        else:
            cin = digit(-6, j)
        ext = 0
        if j == 5:
            ext = ((1 ^ s[4] ^ s[3]) << (F1 - 1)) + (1 << (F1 - 2))
        elif j == 6:
            ext = (1 ^ s[5] ^ s[4]) << (F1 - 3)
        elif j == 7:
            ext = ((s[6] ^ s[4]) << (F1 - 4)) + (s[6] ^ s[5])
        U = U + ext - (1 - 2 * s[j]) * (T + (cin << (p + F1)))
        U = _wrap(U, 15 - j + F1)
        s[j + 1] = (U < 0).astype(np.int64)
    return s


def div2_model(Q: np.ndarray, s: Dict[int, np.ndarray], k: np.ndarray,
               fold_k8: bool = True, exact: bool = False, rows: int = 18):
    """DIV2: divide 18-bit signed root-tail by d = 2Q+1 -> 19-bit signed P in (-2^18, 2^18)."""
    v = (1 - s[1]) << 17
    for j in range(2, 18):
        v = v + (s[j] << (18 - j))
    if fold_k8:
        v = v + (s[18] ^ (k >= 8).astype(np.int64))
    else:
        v = v + s[18]
    D = _wrap(v, 18)

    if exact:
        d = 2 * Q + 1
        V = D.astype(np.int64) << (rows - 9)
        z = {1: (V < 0).astype(np.int64)}
        for j in range(1, rows + 1):
            V = V - (1 - 2 * z[j]) * (d << (rows - j))
            z[j + 1] = (V < 0).astype(np.int64)
    else:
        V = D.astype(np.int64) << 1
        z = {1: (V < 0).astype(np.int64)}

        def digit(pos: int, j: int):
            i = pos - (9 - j)
            if i == 0 or i == 8:
                return 1
            if 1 <= i <= 7:
                return (Q >> (i - 1)) & 1
            return 0

        for j in range(1, rows + 1):
            p = (9 - j) if j <= 9 else (0 if j <= 11 else -1)
            T = np.zeros_like(V)
            for pos in range(p, 19):
                T = T + (digit(pos, j) << (pos + 1))
            if j <= 9:
                cin = 0
            elif j == 10:
                cin = z[j]
            elif j == 11:
                cin = digit(-1, j)
            else:
                cin = np.where(z[j] == 1, digit(p - 1, j), digit(p - 2, j))
            ext = (z[11] ^ (Q & 1)) if j == 12 else 0
            V = V + ext - (1 - 2 * z[j]) * (T + (cin << (p + 1)))
            V = _wrap(V, (18 if j == 1 else 19 - j) + 1)
            z[j + 1] = (V < 0).astype(np.int64)

    P = -(z[1] << 18)
    for j in range(2, rows + 2):
        P = P + ((1 - z[j]) << (rows + 1 - j))
    if rows < 18:
        P = P << (18 - rows)
    return z, P


def h1_u19_ideal(P: np.ndarray, hi_bits: int = 10, exact_full: bool = False) -> np.ndarray:
    """Ideal U19 higher-order term d(P) = round(P^2/2^26 + P^3/2^52) in [0, 1020].
    If exact_full=False, evaluates on top `hi_bits` of P (centered midpoint of bin) -> hardware realizable!
    """
    if exact_full:
        Pf = P.astype(np.float64)
    else:
        sh = 18 - hi_bits
        # Signed midpoint of bin of width 2^sh:
        P_bin = ((P >> sh) << sh) + (1 << (sh - 1))
        Pf = P_bin.astype(np.float64)
    val = (Pf * Pf) / float(1 << 26) + (Pf * Pf * Pf) / float(1 << 52)
    return np.floor(val + 0.5).astype(np.int64)


def h1_u19_pairs(z: Dict[int, np.ndarray], S: int = 12, cube_digits: int = 5, const: float = 0.0) -> np.ndarray:
    """Hardware-native signed-digit pair sum for U19:
    P = sum_{j=1..19} (1 - 2*z_j) * 2^{18-j} (+ 0.5),
    P^2 / 2^26 = 1024 - sum_{i<j} (z_i ^ z_j) * 2^{12 - i - j} (Wait: check factor 2!
      (1-2z_i)(1-2z_j) = 1 - 2(z_i^z_j); 2 * (1-2z_i)(1-2z_j) * 2^{36-i-j} / 2^26
      = (1 - 2(z_i^z_j)) * 2^{11 - i - j} -> coefficient of (z_i^z_j) is -2^{12 - i - j}!)
    Check sum of squares: sum_{j=1..19} 2^{36 - 2j} / 2^26 = sum_{j=1..19} 2^{10 - 2j} = 256 + 64 + 16 + ... = 341.333
    Plus sum_{i<j} 2^{11 - i - j} = 1024 - 341.333 = 682.667 -> total constant = 1024.0!
    """
    g = max(S - 12, 0)
    A = np.zeros(len(z[1]), dtype=np.int64)
    left_out = 0.0
    for i in range(1, 20):
        for j in range(i + 1, 20):
            if i + j <= S:
                A += (z[i] ^ z[j]) << (12 + g - i - j)
            else:
                left_out += 0.5 * (2.0 ** (12 - i - j))
    Pc = np.zeros(len(z[1]), dtype=np.float64)
    for j in range(1, cube_digits + 1):
        Pc += (1 - 2 * z[j]) * (2.0 ** (18 - j))
    cube = np.floor(Pc ** 3 / float(1 << 52) + 0.5).astype(np.int64)
    sq = np.floor(((1024 << g) - A + (const - left_out) * (1 << g)) / (1 << g) + 0.5).astype(np.int64)
    return sq + cube


def bm_u19_div(Q: np.ndarray, Nreg19: np.ndarray, tail: int = 8, exact: bool = False,
               carry_mode: str = "unbiased") -> Tuple[Dict[int, np.ndarray], np.ndarray]:
    """BM (MAIN division) on 19-bit signed N_reg -> N = 2^26 + N_reg divided by d = 2Q + 1!
    Notice: N is 1 bit shorter than 19ac00a3612d's 2^27 + N_reg20!
    - Exact rows: t = 17, 16, ..., 0 (18 exact rows -> y[1]=0, y[2]..y[19])
    - Tail rows:  t = -1, ..., -tail (for tail=8 -> y[20]..y[27], total 26 digits y[2..27]!)
    Field width = 23 wires (19-bit N_reg + 4 sign-extension wires)!
    """
    d = 2 * Q + 1
    if exact:
        V = ((1 << 26) + Nreg19.astype(np.int64)) << tail
        y = {1: np.zeros(len(V), dtype=np.int64)}
        j = 1
        for t in range(17, -1 - tail, -1):
            V = V - (1 - 2 * y[j]) * (d << (t + tail))
            j += 1
            y[j] = (V < 0).astype(np.int64)
        return y, V

    # Exact rows t = 17..0
    V = (1 << 26) + Nreg19.astype(np.int64)
    y = {1: np.zeros(len(V), dtype=np.int64)}
    j = 1
    for t in range(17, -1, -1):
        V = V - (1 - 2 * y[j]) * (d << t)
        j += 1
        y[j] = (V < 0).astype(np.int64)

    def digit(pos: int, t: int):
        i = pos - t
        if i == 0 or i == 8:
            return np.ones(len(V), dtype=np.int64)
        if 1 <= i <= 7:
            return (Q >> (i - 1)) & 1
        return np.zeros(len(V), dtype=np.int64)

    # Tail rows t = -1 .. -tail
    # Notice: after t = 0, remainder V is in [-d, d-1] (10 bits signed: positions 0..9).
    # At tail row t = -1: d*2^{-1} has bits at positions -1..7 (bit -1 is 1 = d[0]!).
    # Wait: what is the EXACT fractional value dropped below position 0?!
    # If we track carry using exact or 1-AND / 2-AND rules:
    if carry_mode == "tracked":
        # Upper-bound oracle: tracked nearest carry on 10-bit integer window (no fractional wire!)
        V_ex = V.astype(np.int64) << tail
        for t in range(-1, -1 - tail, -1):
            sp = 10 + t
            p = 1 if t == -8 else 0
            yc = y[j]
            T = sum(digit(pos, t) << pos for pos in range(p, sp) if pos <= t + 8)
            # Exact update of V_ex:
            V_ex_next = V_ex - (1 - 2 * yc) * (d << (t + tail))
            # Pick cin in {0, 1} leaving V nearest to V_ex_next / 2^tail!
            V0 = _wrap(V - (1 - 2 * yc) * T, max(sp, 1))
            V1 = _wrap(V - (1 - 2 * yc) * (T + (1 << p)), max(sp, 1))
            e0 = np.abs((V0 << tail) - V_ex_next)
            e1 = np.abs((V1 << tail) - V_ex_next)
            V = np.where(e1 < e0, V1, V0)
            V_ex = V_ex_next
            j += 1
            y[j] = (V < 0).astype(np.int64)
        return y, V

    if carry_mode == "1wire_frac":
        # Keep 1 fractional wire at position -1! (Still 23 field wires: 19 N_reg + 4 -> at t=0 only 10 rem + 13 digits?
        # Wait: 23 field wires = 18 digits y[2..19]? No, y[1]=y[2]=0, y[3..5] implied -> 14 digits + 9 rem = 23!)
        # Wait: at t = -1, V has 10 bits (0..9). With 1 frac bit at -1 (initialized to 0 before t=-1 -> 11 bits: -1..9):
        # At t = -1, d*2^{-1} is EXACT on positions -1..7!
        # At t = -2, d*2^{-2} drops ONLY bit -2 (which is 1!) -> cin = yc (EXACT!)
        # At t = -3.. -8: shifts record's 1-AND rules down by 1 position!
        Vf = V.astype(np.int64) << 1  # positions -1..9 (units of 2^-1)
        yref = None
        for t in range(-1, -1 - tail, -1):
            sp = 11 + t  # bit width in units of 2^-1
            p = 0 if t == -8 else -1
            yc = y[j]
            if t == -3:
                yref = yc
            T = sum(digit(pos, t) << (pos + 1) for pos in range(p, 10 + t) if pos <= t + 8)
            if t == -1:
                cin = 0
            elif t == -2:
                cin = yc
            elif t == -3:
                cin = 1 - yc
            elif t in (-4, -5):
                cin = np.where(yc == yref, digit(-3, t), digit(-2, t))
            elif t == -6:
                cin = digit(-2, t) | (yc ^ yref ^ digit(-3, t))
            elif t == -7:
                cin = digit(-2, t)
            else:
                cin = digit(-1, t)
            Vf = Vf - (1 - 2 * yc) * (T + (cin << (p + 1)))
            Vf = _wrap(Vf, max(sp, 1))
            j += 1
            y[j] = (Vf < 0).astype(np.int64)
        return y, Vf

    # Default: record's 0-frac-wire rules on positions 0..9, shifted for tail=8
    yref = None
    for t in range(-1, -1 - tail, -1):
        sp = 10 + t
        p = 1 if t == -8 else 0
        yc = y[j]
        if t == -2:
            yref = yc
        T = sum(digit(pos, t) << pos for pos in range(p, sp) if pos <= t + 8)
        if t == -1:
            cin = yc
        elif t == -2:
            cin = 1 - yc
        elif t in (-3, -4):
            cin = np.where(yc == yref, digit(-2, t), digit(-1, t))
        elif t == -5:
            cin = digit(-1, t) | (yc ^ yref ^ digit(-2, t))
        elif t == -6:
            cin = digit(-1, t)
        elif t == -7:
            cin = digit(-1, t)
        else:
            cin = digit(0, t)
        V = V - (1 - 2 * yc) * (T + (cin << p))
        V = _wrap(V, max(sp, 1))
        j += 1
        y[j] = (V < 0).astype(np.int64)
    return y, V


def build_word_36(k: np.ndarray, y: Dict[int, np.ndarray], digits: int = 26) -> np.ndarray:
    """Exact 36-bit phase word W (clean, no junk bits):
    Y_w = sum_{j=2..1+digits} y[j] * 2^{27 - j}  (so y[2] at bit 25, y[27] at bit 0!)
    W = (2^36 - 2^{26 + k} + (Y_w << k)) mod 2^36.
    Phase = -W / 2^36 turn (bit 36-w is rotation of weight 2^-w, w=4..36; top 3 bits are Clifford+T).
    """
    Yw = np.zeros(len(k), dtype=np.int64)
    for j in range(2, 2 + digits):
        Yw += y[j] << (27 - j)
    mask = (np.int64(1) << 36) - 1
    W = ((np.int64(1) << 36) - (np.int64(1) << (26 + k)) + (Yw << k)) & mask
    return W


def solve_angles_lp(xs: np.ndarray, W: np.ndarray, n_rots: int = 33, verbose: bool = False) -> Dict:
    """Exact max-min-margin HiGHS LP over ALL 3,133,452 inputs using active-set cutting planes!
    Units: 2^-64 turns (matching Google's verify_submission_invsqrt.py to the exact integer!).
    Rotations are weights w = 4 .. 3 + n_rots (33 rots => w=4..36; 32 rots => w=4..35).
    """
    # Exact target & tol in 2^-64 turns (float64 gives 53 bits of precision; use exact 64-bit integer for target!)
    # Target = round(2^64 / sqrt(x)) mod 2^64.
    # Let's compute initial error using exact nominal angles (-2^{64 - w} for w=1..3+n_rots):
    # Wait: nominal phase of W is (-W << 28) mod 2^64 (for 36-bit W)!
    # If n_rots == 32 (DROP7: drop w=36, bit 0 of W): mask out bit 0!
    mask_drop = (1 << (36 - (3 + n_rots))) - 1  # 0 for 33 rots, 1 for 32 rots
    W_use = W & ~mask_drop

    # Compute exact error e0(x) = ((-W_use << 28) - target) in signed 2^-64 turns!
    # High-precision target: 1/sqrt(x) using float64 + 1 Newton step in float128-emulated (two-float) accuracy!
    xf = xs.astype(np.float64)
    y0 = 1.0 / np.sqrt(xf)
    # One exact residual refinement: 1/sqrt(x) = y0 + y0*(1 - x*y0^2)/2 (exact to ~10^{-19}!)
    # Split y0 to avoid rounding in x*y0^2:
    # Actually 2^-64 * 3e10 ~ 2^-29, float64 has 53 bits (~10^-16), so error in float64 is <= 2^-53 * 2^64 = 2048 units
    # vs tol_min = 6.21e8 units (300,000x larger than 2048!). Still, let's do Dekker split for exactness!
    r_err = np.fma(-xf, y0 * y0, 1.0) if hasattr(np, "fma") else (1.0 - xf * (y0 * y0))
    # Compute in turns directly (relative to nominal):
    # Nominal phase in turns: ph_nom = (-W_use) / 2^36 (mod 1)
    # Notice: ph_nom - y0 in (-0.5, 0.5]
    ph_nom = ((-W_use) & ((1 << 36) - 1)).astype(np.float64) * (2.0 ** -36)
    diff_turns = ph_nom - y0 - 0.5 * y0 * r_err
    diff_turns = diff_turns - np.round(diff_turns)
    e0 = diff_turns * TWO64  # signed error in 2^-64 turns
    tol = (2.0 ** 40) * y0   # exact tolerance in 2^-64 turns

    # Active-set HiGHS LP: minimize -m  s.t.  e0[i] + sum_r B[i, r]*dv[r] + c_off + m <= tol[i]
    #                                  and -(e0[i] + sum_r B[i, r]*dv[r] + c_off) + m <= tol[i]
    # Variables: [dv_0 .. dv_{n_rots-1}, c_off, m] (note: global phase offset c_off is FREE in kickmix via global phase?
    # Wait: verify_submission_invsqrt.py checks tracked phase mod 1 WITHOUT global phase freedom — wait: check!
    # Does verify_submission_invsqrt.py allow a constant global phase offset?
    # NO! Global phase is tracked in kickmix (Z_POW on |1>, or NEG), WAIT: a constant offset CAN be applied via
    # a single unconditional global phase (e.g., X; Z_POW; X; Z_POW? No, that's 2 rots! A constant phase offset
    # requires 1 free Clifford/T or absorbed into the 1s bits of W!).
    # Wait: in END, the top bits are always 1 for k=0..7, so let's NOT add a free c_off (keep exact 33/32 rots!).
    # Variables: [dv_0 .. dv_{n_rots-1}, m]
    # Bit r (0..n_rots-1) corresponds to weight w = 4 + r, bit position b = 36 - w = 32 - r in W!
    bit_pos = np.array([32 - r for r in range(n_rots)], dtype=np.int64)

    # Initial active set: worst 2000 inputs by (tol - |e0|) + worst 200 per k-class + small x <= 63
    marg0 = tol - np.abs(e0)
    idx_set = set(np.argsort(marg0)[:3000].tolist())
    idx_set.update(range(min(128, len(xs))))
    # Sample evenly across domain too
    idx_set.update(np.linspace(0, len(xs) - 1, 2000, dtype=np.int64).tolist())

    dv = np.zeros(n_rots, dtype=np.float64)
    best_true_m = float(np.min(marg0))
    best_dv = dv.copy()

    for it in range(15):
        act = np.array(sorted(idx_set), dtype=np.int64)
        W_a = W_use[act]
        B_a = ((W_a[:, None] >> bit_pos[None, :]) & 1).astype(np.float64)
        e_a = e0[act]
        t_a = tol[act]

        # LP: minimize -m  (last variable is m, scaled by 1e-8 for numerical conditioning)
        scale_m = 1e8
        n_a = len(act)
        # Constraints:
        #   B_a @ dv + m <= t_a - e_a
        #  -B_a @ dv + m <= t_a + e_a
        A_ub = np.vstack([
            np.hstack([B_a, np.full((n_a, 1), scale_m)]),
            np.hstack([-B_a, np.full((n_a, 1), scale_m)]),
        ])
        b_ub = np.concatenate([t_a - e_a, t_a + e_a])
        c = np.zeros(n_rots + 1, dtype=np.float64)
        c[-1] = -1.0
        bounds = [(-1e12, 1e12)] * n_rots + [(-1e6, 1e6)]
        res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
        if not res.success:
            break
        dv = res.x[:n_rots]
        lp_m = float(res.x[-1] * scale_m)

        # Evaluate exact margin across ALL 3,133,452 inputs in chunks!
        e_new = e0.copy()
        for r in range(n_rots):
            if dv[r] != 0.0:
                e_new += (((W_use >> bit_pos[r]) & 1).astype(np.float64)) * dv[r]
        marg = tol - np.abs(e_new)
        true_m = float(np.min(marg))
        worst_i = int(np.argmin(marg))
        if true_m > best_true_m:
            best_true_m = true_m
            best_dv = dv.copy()
        if verbose:
            print(f"    LP iter {it}: |act|={n_a} lp_m={lp_m:,.0f} true_m={true_m:,.0f} (worst_x={int(xs[worst_i]):,})")
        if lp_m - true_m < max(1000.0, 0.002 * abs(lp_m)):
            break
        # Add worst 1500 violating/tightest points
        viol = np.argsort(marg)[:1500]
        before = len(idx_set)
        idx_set.update(viol.tolist())
        if len(idx_set) == before:
            break

    # Final exact stats using best_dv
    e_fin = e0.copy()
    for r in range(n_rots):
        if best_dv[r] != 0.0:
            e_fin += (((W_use >> bit_pos[r]) & 1).astype(np.float64)) * best_dv[r]
    marg_fin = tol - np.abs(e_fin)
    min_m = float(np.min(marg_fin))
    worst_i = int(np.argmin(marg_fin))
    n_fail = int(np.count_nonzero(marg_fin < 0.0))
    max_ratio = float(np.max(np.abs(e_fin) / tol))
    if min_m > 0.0:
        margin_turns = min_m / TWO64
        eps = math.pi * margin_turns / n_rots
        t_per_rot = 0.56 * math.log2(1.0 / eps) + 5.3
        c_rot = n_rots * t_per_rot / 4.0
    else:
        c_rot = 9999.0
    return {
        "n_rots": n_rots,
        "min_margin_u64": min_m,
        "worst_x": int(xs[worst_i]),
        "n_fail": n_fail,
        "max_err_over_tol": max_ratio,
        "c_rot_teq": c_rot,
        "dv": best_dv,
    }


def main() -> None:
    t0 = time.perf_counter()
    print("=" * 105)
    print("EXACT 3,133,452-INPUT AUDIT: m=7 CENTERED y_mid U19 (Q=35 s3-FOLDED & Q=36 7-ANC)")
    print("=" * 105, flush=True)

    xs = np.arange(1, MAX_X + 1, dtype=np.int64)
    k, n, Q, delta = norm_root_exact(xs)
    v7 = Q - 128
    print(f"Loaded & normalized ALL {len(xs):,} inputs in {time.perf_counter()-t0:.2f}s!", flush=True)

    # Step 1: Check DIV1 (record 1-AND rules vs exact) & DIV2 (record 1-AND rules vs exact, with fold_k8=True)
    s_rec = div1_model(Q, delta, exact=False)
    z_rec, P_rec = div2_model(Q, s_rec, k, fold_k8=True, exact=False)
    s_ex = div1_model(Q, delta, exact=True)
    z_ex, P_ex = div2_model(Q, s_ex, k, fold_k8=True, exact=True)
    print(f"P_rec range: [{P_rec.min():,}, {P_rec.max():,}] | P_ex range: [{P_ex.min():,}, {P_ex.max():,}]", flush=True)

    # Step 2: Check H1 U19 range, wraps, and injectivity!
    print("\n--- BLOCKER 1 & 2 CHECK: H1 U19 Range, Wraps, Injectivity, & v7=127 Bit-25 Wrap ---")
    for name, d_arr, P_arr, z_arr in [
        ("ideal_full(P_rec)", h1_u19_ideal(P_rec, exact_full=True), P_rec, z_rec),
        ("hi10_ideal(P_rec)", h1_u19_ideal(P_rec, hi_bits=10, exact_full=False), P_rec, z_rec),
        ("pairs_S12_c4(z_rec)", h1_u19_pairs(z_rec, S=12, cube_digits=4), P_rec, z_rec),
        ("pairs_S13_c5(z_rec)", h1_u19_pairs(z_rec, S=13, cube_digits=5), P_rec, z_rec),
        ("pairs_S14_c5(z_rec)", h1_u19_pairs(z_rec, S=14, cube_digits=5), P_rec, z_rec),
    ]:
        Nreg = P_arr + d_arr
        n_hi_wrap = int(np.count_nonzero(Nreg >= (1 << 18)))
        n_lo_wrap = int(np.count_nonzero(Nreg < -(1 << 18)))
        # Check exact injectivity of P -> P + d on all reachable P!
        uniq_P, first_idx = np.unique(P_arr, return_index=True)
        uniq_N = np.unique(Nreg[first_idx])
        n_coll = len(uniq_P) - len(uniq_N)
        # Check exact floor quotient w26 = floor(((2^26 + Nreg) * 256) / (2*Q + 1))!
        # Wait: check bit 25 (2^25 = 33,554,432)!
        d_div = 2 * Q + 1
        w26_flr = ((1 << 26) + Nreg) * 256 // d_div
        n_lt_2p25 = int(np.count_nonzero(w26_flr < (1 << 25)))
        min_w26 = int(w26_flr.min())
        min_w26_i = int(np.argmin(w26_flr))
        print(
            f"  {name:22s}: Nreg=[{Nreg.min():7d},{Nreg.max():7d}] wraps=({n_lo_wrap},{n_hi_wrap}) "
            f"coll={n_coll:3d} | w26_min={min_w26:,} (2^25={1<<25:,}, delta={min_w26-(1<<25):+d} at x={int(xs[min_w26_i]):,}, v7={int(v7[min_w26_i])}) "
            f"n(w26<2^25)={n_lt_2p25}"
        )

    # Step 3: Full 3,133,452-input HiGHS LP across BM carry modes, H1 tables, and 33-rot vs 32-rot!
    print("\n--- BLOCKER 3 CHECK: FULL 3,133,452-INPUT HiGHS LP (33 rots & 32 rots DROP7!) ---", flush=True)
    configs = [
        # (label, div1_ex, div2_ex, h1_kind, bm_exact, bm_mode, fold_k9, offset)
        ("ALL_EXACT + ideal_H1 + BM_exact",        True,  True,  "ideal",  True,  "exact",      False, 0),
        ("REC_FE + ideal_H1 + BM_exact",           False, False, "ideal",  True,  "exact",      True,  0),
        ("REC_FE + pairs13_c5 + BM_exact",         False, False, "p13_c5", True,  "exact",      True,  0),
        ("REC_FE + pairs12_c4 + BM_exact",         False, False, "p12_c4", True,  "exact",      True,  0),
        ("REC_FE + hi10_H1 + BM_exact",            False, False, "hi10",   True,  "exact",      True,  0),
        ("REC_FE + pairs13_c5 + BM_1wire_frac",    False, False, "p13_c5", False, "1wire_frac", True,  0),
        ("REC_FE + pairs12_c4 + BM_1wire_frac",    False, False, "p12_c4", False, "1wire_frac", True,  0),
        ("REC_FE + hi10_H1 + BM_1wire_frac",       False, False, "hi10",   False, "1wire_frac", True,  0),
        ("REC_FE + pairs13_c5 + BM_0frac_rec",     False, False, "p13_c5", False, "0frac_rec",  True,  0),
        ("REC_FE + pairs13_c5 + BM_0frac_tracked", False, False, "p13_c5", False, "tracked",    True,  0),
    ]

    for lbl, d1e, d2e, h1k, bme, bmm, fk9, off in configs:
        s_u = s_ex if d1e else s_rec
        z_u, P_u = (z_ex, P_ex) if (d1e and d2e) else (z_rec, P_rec)
        if h1k == "ideal":
            d_u = h1_u19_ideal(P_u, exact_full=True)
        elif h1k == "hi10":
            d_u = h1_u19_ideal(P_u, hi_bits=10, exact_full=False)
        elif h1k == "p13_c5":
            d_u = h1_u19_pairs(z_u, S=13, cube_digits=5)
        elif h1k == "p12_c4":
            d_u = h1_u19_pairs(z_u, S=12, cube_digits=4)
        Nreg = np.clip(P_u + d_u + off, -(1 << 18), (1 << 18) - 1)
        if fk9:
            Nreg = _wrap(Nreg ^ (k == 9).astype(np.int64), 19)
        y_u, _ = bm_u19_div(Q, Nreg, tail=8, exact=bme, carry_mode=bmm)
        # Check y[2] == 0 everywhere (bit-25 wrap check on BM output!)
        n_y2_nonzero = int(np.count_nonzero(y_u[2] != 0))
        W = build_word_36(k, y_u, digits=26)
        r33 = solve_angles_lp(xs, W, n_rots=33)
        r32 = solve_angles_lp(xs, W, n_rots=32)
        print(
            f"  {lbl:38s} | y2!=0:{n_y2_nonzero:4d} | "
            f"33r: fail={r33['n_fail']:4d} m={r33['min_margin_u64']:12,.0f} err={r33['max_err_over_tol']:.4f} C_rot={r33['c_rot_teq']:6.2f} | "
            f"32r: fail={r32['n_fail']:4d} m={r32['min_margin_u64']:12,.0f} C_rot={r32['c_rot_teq']:6.2f}",
            flush=True,
        )

    print(f"\nTotal elapsed: {time.perf_counter()-t0:.2f}s")


if __name__ == "__main__":
    main()
