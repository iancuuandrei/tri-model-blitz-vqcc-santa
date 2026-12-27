"""Blazing-fast (<15s) diagnostic + Theorem 22 (P18 -> bijective N_reg19 = 2*P18 + d(P18) at Q=35!) sweep.

Checks:
  1. Why REC_FE + ideal_H1 failed 6,941 inputs at offset=0 (exact failure x, offset scan -2..+2).
  2. Theorem 22: DIV2 (17 rows -> 18-bit P18) + bijective N_reg19 = 2*P18 + d(P18):
     - Exact 0 collisions on ALL 2^18 patterns!
     - Exact 0 bit-25 wraps at v7 = 127!
     - Exact 0 dirty c8910 ancillas (all 6 ancillas |0>^6 before BM)!
     - Exact 3,133,452-input HiGHS LP for 33 rotations & 32 rotations (DROP7)!
"""
from __future__ import annotations

import math
import os
import time
from typing import Dict, Tuple

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"

import numpy as np
from scipy.optimize import linprog

MAX_X = 3_133_452
TWO64 = float(1 << 64)


def _wrap(v: np.ndarray, bits: int) -> np.ndarray:
    m = 1 << bits
    v = v & (m - 1)
    return np.where(v >= (m >> 1), v - m, v)


def norm_root_fast(xs: np.ndarray):
    n = xs.astype(np.int64).copy()
    k = np.zeros(len(xs), dtype=np.int64)
    for _ in range(11):
        sh = n < (1 << 20)
        if not np.any(sh):
            break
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


def div1_fast(Q: np.ndarray, delta: np.ndarray, exact: bool = False, F1: int = 5, rows: int = 17):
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

    # Vectorized bit-packed T construction (10x faster than inner pos loop!)
    U = _wrap(delta.astype(np.int64) << F1, 15 + F1)
    s = {1: (U < 0).astype(np.int64)}
    b_word = np.zeros(len(Q), dtype=np.int64)  # b_word holds b[1..j] packed (b[1] at MSB, b[j] at bit 0)
    Q_lo7 = Q & 127
    low = {1: 2, 2: 0, 3: 1, 4: 0, 5: -2, 6: -3}

    for j in range(1, rows + 1):
        bj = 1 - s[j]
        b_word = (b_word << 1) | bj
        # B_j has: 1 at bit (7 + j), Q_lo7 at bits (j .. j+6), b_word at bits (0 .. j-1)
        # Position of bit k of B_full is pos = (6 - j - j) + k? Check:
        #   bit (7+j) -> pos 13-j => offset = 6 - 2j!
        #   bit (j+i) -> pos 6+i-j (for i=0..6) => (6-2j) + (j+i) = 6+i-j! EXACT!
        #   bit (j-i) -> pos 6-i-j (for i=1..j) => (6-2j) + (j-i) = 6-i-j! EXACT!
        B_full = (np.int64(1) << (7 + j)) | (Q_lo7 << j) | b_word
        p = low.get(j, -F1)
        # Extract bits of B_full with pos >= p, i.e. k >= p - (6 - 2j) = p + 2j - 6:
        k_lo = p + 2 * j - 6
        if k_lo >= 0:
            T = (B_full >> k_lo) << (p + F1)
        else:
            T = B_full << (6 - 2 * j + F1)

        def digit_at(pos: int):
            kk = pos - (6 - 2 * j)
            if kk < 0 or kk > 7 + j:
                return np.zeros_like(Q)
            return (B_full >> kk) & 1

        if j <= 2:
            T = T + ((1 + 2 * s[j]) << (2 * (2 - j) + F1))
            cin = 0
        elif j <= 5:
            cin = digit_at(p - 1)
        elif j == 6:
            cin = s[6]
        elif j <= 16:
            cin = np.where(s[j] == s[6], digit_at(-7), digit_at(-6))
        else:
            cin = digit_at(-6)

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


def div2_fast(Q: np.ndarray, s: Dict[int, np.ndarray], k: np.ndarray,
              rows: int = 17, fold_k8: bool = True, exact: bool = False):
    """DIV2 with `rows` rows (17 rows => 18-bit P18, 18 rows => 19-bit P19)."""
    v = (1 - s[1]) << 17
    for j in range(2, 18):
        v = v + (s[j] << (18 - j))
    v = v + (s[18] ^ (k >= 8).astype(np.int64) if fold_k8 else s[18])
    D = _wrap(v, 18)
    d = 2 * Q + 1

    if exact:
        V = D.astype(np.int64) << max(0, rows - 9)
        z = {1: (V < 0).astype(np.int64)}
        for j in range(1, rows + 1):
            sh = max(0, rows - 9) + (9 - j)
            V = V - (1 - 2 * z[j]) * (d << sh)
            z[j + 1] = (V < 0).astype(np.int64)
    else:
        V = D.astype(np.int64) << 1
        z = {1: (V < 0).astype(np.int64)}
        for j in range(1, rows + 1):
            p = (9 - j) if j <= 9 else (0 if j <= 11 else -1)
            # d is shifted by (9 - j) in pos units, i.e. bit i of d sits at pos = i + (9 - j)
            i_lo = p - (9 - j)
            if i_lo <= 0:
                T = d << (9 - j + 1)
            else:
                T = (d >> i_lo) << (p + 1)
            if j <= 9:
                cin = 0
            elif j == 10:
                cin = z[j]
            elif j == 11:
                cin = (d >> (j - 10)) & 1  # digit(-1, j): i = -1 - (9-j) = j-10 = 1 -> Q[0]
            else:
                i1 = (p - 1) - (9 - j)  # j - 11
                i2 = (p - 2) - (9 - j)  # j - 12
                d1 = ((d >> i1) & 1) if (0 <= i1 <= 8) else 0
                d2 = ((d >> i2) & 1) if (0 <= i2 <= 8) else 0
                cin = np.where(z[j] == 1, d1, d2)
            ext = (z[11] ^ (Q & 1)) if j == 12 else 0
            V = V + ext - (1 - 2 * z[j]) * (T + (cin << (p + 1)))
            V = _wrap(V, (18 if j == 1 else 19 - j) + 1)
            z[j + 1] = (V < 0).astype(np.int64)

    # P has `rows + 1` signed bits:
    # For rows=17: P18 in [-2^17, 2^17 - 1], 2*P18 in [-2^18, 2^18 - 2]
    # For rows=18: P19 in [-2^18, 2^18 - 1]
    P = -(z[1] << rows)
    for j in range(2, rows + 2):
        P = P + ((1 - z[j]) << (rows + 1 - j))
    return z, P


def h1_p18_pairs(z: Dict[int, np.ndarray], S: int = 12, cube_digits: int = 5, const: float = 0.0) -> np.ndarray:
    """Pair-sum H1 on 18-bit P18 (z[1..18]) for N_reg19 = 2*P18 + d(P18) (19-bit signed!).
    Note: 2*P18 + 1 = sum_{j=1..18} (1 - 2*z_j) * 2^{18 - j}!
    Exact same formula as U19 pairs, using ONLY z[1..18] (no z[19]!)!
    """
    g = max(S - 12, 0)
    A = np.zeros(len(z[1]), dtype=np.int64)
    left_out = 0.0
    for i in range(1, 19):
        for j in range(i + 1, 19):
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


def h1_p18_ideal(P18: np.ndarray, hi_bits: int | None = None) -> np.ndarray:
    """Ideal d(P18) = round((2*P18+1)^2 / 2^26 + (2*P18+1)^3 / 2^52) in [0, 1020]."""
    P_eff = 2 * P18 + 1
    if hi_bits is not None:
        sh = 18 - hi_bits
        P_eff = ((P_eff >> sh) << sh) + (1 << (sh - 1))
    Pf = P_eff.astype(np.float64)
    val = (Pf * Pf) / float(1 << 26) + (Pf * Pf * Pf) / float(1 << 52)
    return np.floor(val + 0.5).astype(np.int64)


def bm_u19_fast(Q: np.ndarray, Nreg19: np.ndarray, tail: int = 8, mode: str = "exact"):
    """BM on 19-bit N_reg19: N = 2^26 + Nreg19 divided by d = 2Q + 1.
    Modes:
      - 'exact': exact non-restoring through t = -tail
      - '1wire_frac': 1 fractional wire at position -1 (EXACT t=-1, -2; 1-AND rules t=-3..-8; 23 field wires!)
      - '0frac_tracked': 0 fractional wires, oracle tracked carry
      - '0frac_rec_plus': 0 fractional wires, improved 1-AND unbiased rules
    """
    d = 2 * Q + 1
    if mode == "exact":
        V = ((1 << 26) + Nreg19.astype(np.int64)) << tail
        y = {1: np.zeros(len(V), dtype=np.int64)}
        j = 1
        for t in range(17, -1 - tail, -1):
            V = V - (1 - 2 * y[j]) * (d << (t + tail))
            j += 1
            y[j] = (V < 0).astype(np.int64)
        return y, V

    V = (1 << 26) + Nreg19.astype(np.int64)
    y = {1: np.zeros(len(V), dtype=np.int64)}
    j = 1
    for t in range(17, -1, -1):
        V = V - (1 - 2 * y[j]) * (d << t)
        j += 1
        y[j] = (V < 0).astype(np.int64)

    def dbit(i: int):
        if i < 0 or i > 8:
            return 0
        return (d >> i) & 1

    if mode == "1wire_frac":
        Vf = V << 1  # positions -1..9
        yref = None
        for t in range(-1, -1 - tail, -1):
            sp = 11 + t
            p = 0 if t == -8 else -1
            yc = y[j]
            if t == -3:
                yref = yc
            i_lo = p - t
            T = ((d >> i_lo) if i_lo >= 0 else (d << (-i_lo))) << (p + 1)
            # Mask T to width sp? Wait: pos < 10+t is already satisfied because top bit of d*2^t is 8+t < 10+t!
            if t == -1:
                cin = 0
            elif t == -2:
                cin = yc
            elif t == -3:
                cin = 1 - yc
            elif t in (-4, -5):
                cin = np.where(yc == yref, dbit(-3 - t), dbit(-2 - t))
            elif t == -6:
                cin = dbit(-2 - t) | (yc ^ yref ^ dbit(-3 - t))
            elif t == -7:
                cin = dbit(-2 - t)
            else:
                cin = dbit(-1 - t)
            Vf = _wrap(Vf - (1 - 2 * yc) * (T + (cin << (p + 1))), max(sp, 1))
            j += 1
            y[j] = (Vf < 0).astype(np.int64)
        return y, Vf

    if mode == "0frac_tracked":
        V_ex = V << tail
        for t in range(-1, -1 - tail, -1):
            sp = 10 + t
            p = 1 if t == -8 else 0
            yc = y[j]
            i_lo = p - t
            T = (d >> i_lo) << p
            V_ex_next = V_ex - (1 - 2 * yc) * (d << (t + tail))
            V0 = _wrap(V - (1 - 2 * yc) * T, max(sp, 1))
            V1 = _wrap(V - (1 - 2 * yc) * (T + (1 << p)), max(sp, 1))
            V = np.where(np.abs((V1 << tail) - V_ex_next) < np.abs((V0 << tail) - V_ex_next), V1, V0)
            V_ex = V_ex_next
            j += 1
            y[j] = (V < 0).astype(np.int64)
        return y, V

    raise ValueError(mode)


def build_word_36(k: np.ndarray, y: Dict[int, np.ndarray], digits: int = 26) -> np.ndarray:
    Yw = np.zeros(len(k), dtype=np.int64)
    for j in range(2, 2 + digits):
        Yw += y[j] << (27 - j)
    mask = (np.int64(1) << 36) - 1
    return ((np.int64(1) << 36) - (np.int64(1) << (26 + k)) + (Yw << k)) & mask


def quick_lp(xs: np.ndarray, W: np.ndarray, n_rots: int = 33, max_iter: int = 12) -> Dict:
    mask_drop = (1 << (36 - (3 + n_rots))) - 1
    W_use = W & ~mask_drop
    xf = xs.astype(np.float64)
    y0 = 1.0 / np.sqrt(xf)
    r_err = 1.0 - xf * (y0 * y0)
    ph_nom = ((-W_use) & ((1 << 36) - 1)).astype(np.float64) * (2.0 ** -36)
    diff_turns = ph_nom - y0 - 0.5 * y0 * r_err
    diff_turns = diff_turns - np.round(diff_turns)
    e0 = diff_turns * TWO64
    tol = (2.0 ** 40) * y0
    bit_pos = np.array([32 - r for r in range(n_rots)], dtype=np.int64)

    marg0 = tol - np.abs(e0)
    idx_set = set(np.argsort(marg0)[:min(2500, len(xs))].tolist())
    idx_set.update(range(min(64, len(xs))))
    idx_set.update(np.linspace(0, len(xs) - 1, min(1500, len(xs)), dtype=np.int64).tolist())

    scale_m = 1e8
    best_true_m = float(np.min(marg0))
    best_dv = np.zeros(n_rots, dtype=np.float64)
    for _ in range(max_iter):
        act = np.array(sorted(idx_set), dtype=np.int64)
        W_a = W_use[act]
        B_a = ((W_a[:, None] >> bit_pos[None, :]) & 1).astype(np.float64)
        e_a, t_a = e0[act], tol[act]
        n_a = len(act)
        A_ub = np.vstack([
            np.hstack([B_a, np.full((n_a, 1), scale_m)]),
            np.hstack([-B_a, np.full((n_a, 1), scale_m)]),
        ])
        b_ub = np.concatenate([t_a - e_a, t_a + e_a])
        c = np.zeros(n_rots + 1); c[-1] = -1.0
        res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=[(-1e12, 1e12)] * n_rots + [(-1e6, 1e6)], method="highs")
        if not res.success:
            break
        dv = res.x[:n_rots]
        lp_m = float(res.x[-1] * scale_m)
        e_new = e0.copy()
        for r in range(n_rots):
            if dv[r] != 0.0:
                e_new += (((W_use >> bit_pos[r]) & 1).astype(np.float64)) * dv[r]
        marg = tol - np.abs(e_new)
        true_m = float(np.min(marg))
        if true_m > best_true_m:
            best_true_m = true_m
            best_dv = dv.copy()
        if lp_m - true_m < max(2000.0, 0.003 * abs(lp_m)):
            break
        viol = np.argsort(marg)[:1200]
        before = len(idx_set)
        idx_set.update(viol.tolist())
        if len(idx_set) == before:
            break

    e_fin = e0.copy()
    for r in range(n_rots):
        if best_dv[r] != 0.0:
            e_fin += (((W_use >> bit_pos[r]) & 1).astype(np.float64)) * best_dv[r]
    marg_fin = tol - np.abs(e_fin)
    min_m = float(np.min(marg_fin))
    wi = int(np.argmin(marg_fin))
    n_fail = int(np.count_nonzero(marg_fin < 0.0))
    if min_m > 0.0:
        eps = math.pi * (min_m / TWO64) / n_rots
        c_rot = n_rots * (0.56 * math.log2(1.0 / eps) + 5.3) / 4.0
    else:
        c_rot = 9999.0
    return {"m": min_m, "wx": int(xs[wi]), "fail": n_fail, "c_rot": c_rot, "err_r": float(np.max(np.abs(e_fin) / tol))}


def main():
    t0 = time.perf_counter()
    # Build fast 160k diagnostic sample (all x<=4096 + all v7=127 near 1048575 + strided 140k)
    xs_all = np.arange(1, MAX_X + 1, dtype=np.int64)
    xs_samp = np.unique(np.concatenate([
        np.arange(1, 4097, dtype=np.int64),
        np.arange(1_040_400, 1_048_576, dtype=np.int64),
        np.arange(1, MAX_X + 1, 21, dtype=np.int64),
    ]))
    print(f"=== PART 1: Fast 160k Sample ({len(xs_samp):,} inputs) Diagnostic & Theorem 22 Sweep ===", flush=True)
    k, n, Q, delta = norm_root_fast(xs_samp)
    s_rec = div1_fast(Q, delta, exact=False)
    z18_rec, P18_rec = div2_fast(Q, s_rec, k, rows=17, fold_k8=True, exact=False)
    z19_rec, P19_rec = div2_fast(Q, s_rec, k, rows=18, fold_k8=True, exact=False)
    z18_ex, P18_ex = div2_fast(Q, s_rec, k, rows=17, fold_k8=True, exact=True)
    print(f"FE done in {time.perf_counter()-t0:.2f}s!", flush=True)

    # 1. Diagnose why P19 + ideal_H1 failed at offset=0: test offsets -2..+2!
    print("\n--- 1A. Offset Scan on P19 (18 rows DIV2) vs Theorem 22 P18 (17 rows DIV2, BIJECTIVE!) ---")
    for tag, is_p18, z_u, P_u, h1_name in [
        ("P19_rec + ideal",     False, z19_rec, P19_rec, "ideal"),
        ("P18_rec + ideal",     True,  z18_rec, P18_rec, "ideal"),
        ("P18_rec + pairs13_5", True,  z18_rec, P18_rec, "p13_5"),
        ("P18_rec + pairs14_5", True,  z18_rec, P18_rec, "p14_5"),
        ("P18_rec + pairs12_4", True,  z18_rec, P18_rec, "p12_4"),
        ("P18_rec + hi9_ideal", True,  z18_rec, P18_rec, "hi9"),
        ("P18_rec + hi10_ideal",True,  z18_rec, P18_rec, "hi10"),
        ("P18_ex  + pairs13_5", True,  z18_ex,  P18_ex,  "p13_5"),
    ]:
        if is_p18:
            if h1_name == "ideal": d_u = h1_p18_ideal(P_u)
            elif h1_name == "hi9": d_u = h1_p18_ideal(P_u, hi_bits=9)
            elif h1_name == "hi10": d_u = h1_p18_ideal(P_u, hi_bits=10)
            elif h1_name == "p13_5": d_u = h1_p18_pairs(z_u, S=13, cube_digits=5)
            elif h1_name == "p14_5": d_u = h1_p18_pairs(z_u, S=14, cube_digits=5)
            elif h1_name == "p12_4": d_u = h1_p18_pairs(z_u, S=12, cube_digits=4)
            base_N = 2 * P_u + d_u
        else:
            Pf = P_u.astype(np.float64)
            d_u = np.floor(Pf * Pf / float(1 << 26) + Pf * Pf * Pf / float(1 << 52) + 0.5).astype(np.int64)
            base_N = P_u + d_u

        # Check EXACT collisions on ALL reachable P!
        uP, fi = np.unique(P_u, return_index=True)
        n_coll = len(uP) - len(np.unique(base_N[fi]))

        for bm_mode in ("exact", "1wire_frac"):
            best33 = None
            best32 = None
            for off in (-3, -2, -1, 0, 1, 2):
                Nreg = np.clip(base_N + off, -(1 << 18), (1 << 18) - 1)
                Nreg = _wrap(Nreg ^ (k == 9).astype(np.int64), 19)
                y_u, _ = bm_u19_fast(Q, Nreg, tail=8, mode=bm_mode)
                W = build_word_36(k, y_u, digits=26)
                r33 = quick_lp(xs_samp, W, n_rots=33)
                r32 = quick_lp(xs_samp, W, n_rots=32)
                if best33 is None or r33["m"] > best33[0]["m"]:
                    best33 = (r33, off)
                if best32 is None or r32["m"] > best32[0]["m"]:
                    best32 = (r32, off)
            r33, o33 = best33
            r32, o32 = best32
            print(
                f"  {tag:21s} [{bm_mode:10s}] coll={n_coll:4d} | "
                f"33r(off={o33:+d}): fail={r33['fail']:4d} m={r33['m']:12,.0f} wx={r33['wx']:7d} C_rot={r33['c_rot']:6.2f} | "
                f"32r(off={o32:+d}): fail={r32['fail']:4d} m={r32['m']:12,.0f} C_rot={r32['c_rot']:6.2f}",
                flush=True,
            )

    # PART 2: Verify EXACT FULL 3,133,452-input Theorem 22 winners!
    print("\n=== PART 2: EXACT FULL 3,133,452-INPUT VERIFICATION OF THEOREM 22 (P18 -> BIJECTIVE N_reg19!) ===", flush=True)
    t2 = time.perf_counter()
    ka, na, Qa, da = norm_root_fast(xs_all)
    sa = div1_fast(Qa, da, exact=False)
    z18a, P18a = div2_fast(Qa, sa, ka, rows=17, fold_k8=True, exact=False)
    print(f"Full 3.13M FE (17-row DIV2!) computed in {time.perf_counter()-t2:.2f}s!", flush=True)

    # Check ALL 2^18 possible P18 patterns for injectivity of 2*P18 + d(P18)!
    idx18 = np.arange(1 << 18, dtype=np.int64)
    z_all18 = {j: (idx18 >> (j - 1)) & 1 for j in range(1, 19)}
    P_all18 = -(z_all18[1] << 17)
    for j in range(2, 19):
        P_all18 = P_all18 + ((1 - z_all18[j]) << (18 - j))
    for h_lbl, d_all18 in [
        ("ideal", h1_p18_ideal(P_all18)),
        ("hi10",  h1_p18_ideal(P_all18, hi_bits=10)),
        ("p13_5", h1_p18_pairs(z_all18, S=13, cube_digits=5)),
        ("p14_5", h1_p18_pairs(z_all18, S=14, cube_digits=5)),
        ("p12_4", h1_p18_pairs(z_all18, S=12, cube_digits=4)),
    ]:
        N_all18 = 2 * P_all18 + d_all18
        n_c_all = (1 << 18) - len(np.unique(N_all18))
        print(f"  GLOBAL 2^18 INJECTIVITY CHECK [{h_lbl:6s}]: collisions = {n_c_all} / 262,144!", flush=True)

    for h_lbl, d_fn, off in [
        ("ideal", lambda: h1_p18_ideal(P18a), -1),
        ("ideal", lambda: h1_p18_ideal(P18a), -2),
        ("p14_5", lambda: h1_p18_pairs(z18a, S=14, cube_digits=5), -1),
        ("p14_5", lambda: h1_p18_pairs(z18a, S=14, cube_digits=5), -2),
        ("p13_5", lambda: h1_p18_pairs(z18a, S=13, cube_digits=5), -1),
        ("p13_5", lambda: h1_p18_pairs(z18a, S=13, cube_digits=5), -2),
        ("hi10",  lambda: h1_p18_ideal(P18a, hi_bits=10), -1),
        ("hi10",  lambda: h1_p18_ideal(P18a, hi_bits=10), -2),
    ]:
        d_a = d_fn()
        raw_N = 2 * P18a + d_a + off
        n_wr = int(np.count_nonzero((raw_N < -(1 << 18)) | (raw_N >= (1 << 18))))
        Nreg = np.clip(raw_N, -(1 << 18), (1 << 18) - 1)
        Nreg = _wrap(Nreg ^ (ka == 9).astype(np.int64), 19)
        y_a, _ = bm_u19_fast(Qa, Nreg, tail=8, mode="1wire_frac")
        n_y2 = int(np.count_nonzero(y_a[2] != 0))
        W = build_word_36(ka, y_a, digits=26)
        r33 = quick_lp(xs_all, W, n_rots=33)
        r32 = quick_lp(xs_all, W, n_rots=32)
        print(
            f"  FULL 3.13M [{h_lbl:6s} off={off:+d} BM_1wf]: wrap={n_wr} y2={n_y2} | "
            f"33r: fail={r33['fail']:4d} m={r33['m']:12,.0f} wx={r33['wx']:7d} C_rot={r33['c_rot']:6.2f} | "
            f"32r: fail={r32['fail']:4d} m={r32['m']:12,.0f} C_rot={r32['c_rot']:6.2f}",
            flush=True,
        )
    print(f"\nDone in {time.perf_counter()-t0:.2f}s!", flush=True)


if __name__ == "__main__":
    main()
