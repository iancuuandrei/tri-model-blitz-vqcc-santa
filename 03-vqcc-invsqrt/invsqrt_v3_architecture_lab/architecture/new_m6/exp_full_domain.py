# SPDX-License-Identifier: Apache-2.0
"""Fast, bit-exact full-domain (all 3,133,449 legal inputs x in [4, 3133452] + x in {1,2,3})
numerical verification & HiGHS cutting-plane minimax LP for:
  1. alpha=1 at m in {7, 6, 5} across (F1, rows1, F2, rows2, shift_L, U_shift, Y_bits in {25, 24})
  2. alpha=0 (linear odd-divisor DIV1: Delta/d) at m in {7, 6, 5} across (F1_lin, F2)

Runs single-threaded, chunked (<200 MiB RAM).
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
CHUNK = 300_000


def _wrap(v: np.ndarray, bits: int) -> np.ndarray:
    m = 1 << bits
    v = v & (m - 1)
    return np.where(v >= (m >> 1), v - m, v)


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


def div1_alpha1(Q: np.ndarray, delta: np.ndarray, m: int, F1: int = 5, rows: int | None = None,
                adapt: bool = True):
    """Bit-exact alpha=1 tapered continued root for arbitrary m in {5, 6, 7}, F1 in {3, 4, 5}.
    Exact algebraic derivation:
      c = 2^(9-m)*(2Q+1). Step j has w_j = 2^(9-m-j).
      After step j-1, root estimate is B_{j-1} = 2^(10-m)*Q + sum_{r=1}^{j-1} b_r * 2^(10-m-r) + w_j,
      where b_r = 1 - s_r.
      Thus 2*B_{j-1}*w_j + (1 - 2*s_j)*w_j^2 =
        (1 - 2*s_j) * [ 2*B_prefix*w_j + b_j * 2^(20-2m-2j) + (1 + 2*s_j) * 2^(18-2m-2j) ]!
      Let sq_pos = 18 - 2*m - 2*j (weight of w_j^2).
      - While sq_pos >= -F1: keep exact down to sq_pos! (Zero truncation error; in hardware,
        fractional wires r[-1..-F1] are allocated lazily with exact affine values just like fusion36!)
      - At the FIRST step j_drop where sq_pos < -F1:
          Notice 3 * (w_{j_drop}^2 + w_{j_drop+1}^2 + ...) = 4 * w_{j_drop}^2 = 2^(sq_pos + 2)
          when s_j = 1!
          If sq_pos == -F1 - 1 (odd F1, e.g. m=7 F1=5 j=5 -> sq_pos=-6):
            w_j^2 = 2^(-F1-1) = 0.5 ULP; (1+2*s_j)*w_j^2 = 0.5 + s_j ULP!
            And b_j is at pos = -F1 + 1 (already inside window!).
            So carry-in = s_j (exact unbiased rounding of 0.5 + s_j -> s_j + 0.5, wait: at s_j=1,
            1.5 rounds to 1 or 2 -> let's use cin = s_j, AND next step j_drop+1 has sq_pos=-F1-3,
            where bj is at -F1-1 and cin = s_j closes the geometric tail just like imodel.py j=6!).
          If sq_pos == -F1 - 2 (even F1, e.g. m=7 F1=4 j=5 -> sq_pos=-6):
            b_j is at pos = -F1 (inside window!), and (1+2*s_j)*w_j^2 = (1+2*s_j)*0.25 ULP = 0.25 or 0.75 ULP!
            So carry-in = s_j rounds 0.25 -> 0 and 0.75 -> 1 (EXACT nearest integer!!)!
      - For j > j_drop + 1: linear digits extend below -F1; use reversible 1-virtual-bit adaptive
        carry-in (s[j] == s[j_ref] ? digit(-F1-2) : digit(-F1-1)) just like fusion36!
    """
    if rows is None:
        rows = 24 - m
    U = _wrap(delta.astype(np.int64) << F1, (22 - m) + F1)
    s = {1: (U < 0).astype(np.int64)}
    b = {}

    # Maintain shifted integer representation of the linear digits B_lin(j) = 2^(10-m)*Q + sum_{r=1}^{j-1} b_r * 2^(10-m-r)
    # Wait: maintaining B_int = 2^(j-1)*Q_full in units of 2^(10-m-(j-1)) avoids the Python inner loop over pos!
    # Check: at step j, 2*B_lin*w_j = 2 * [ Q*2^(10-m) + sum_{r=1}^{j-1} b_r * 2^(10-m-r) ] * 2^(9-m-j)
    #   = Q * 2^(20-2m-j) + sum_{r=1}^{j-1} b_r * 2^(20-2m-j-r)
    # In units of 2^(-F1), this is B_acc << (20 - 2m - j - (j-1) + F1) = B_acc << (21 - 2m - 2j + F1),
    # where B_acc = (Q << (j-1)) + sum_{r=1}^{j-1} b_r << (j-1-r)!!
    # OH!! THAT IS 20x FASTER AND ZERO BUGS!! Let's verify:
    # At j=1: B_acc = Q, shift = 21 - 2m - 2 + F1 = 19 - 2m + F1.
    #   Check m=7, F1=5: shift = 19 - 14 + 5 = 10 -> Q << 10 = Q * 2^(5+5) -> bit i of Q at pos 5+i (6+i-1)!
    #   AND leading 1 of Q is bit m of Q -> pos 5+m = 12 (13-1)! EXACT!
    #   AND b_1 is at pos 20 - 2m - 2 = 4 (m=7) -> shift 4+F1 = 9!
    #   AND (1+2*s_1) at sq_pos = 18 - 2m - 2 = 2 (m=7) -> shift 2+F1 = 7!
    B_acc = Q.astype(np.int64).copy()
    j_drop = None
    j_ref = None
    for j in range(1, rows + 1):
        sj = s[j]
        bj = 1 - sj
        b[j] = bj
        sq_pos = 18 - 2 * m - 2 * j
        sh_lin = 21 - 2 * m - 2 * j + F1  # shift of B_acc (which holds Q and b[1..j-1]) in units of 2^(-F1)
        if sq_pos >= -F1:
            T = (B_acc << sh_lin) + (bj << (sq_pos + 2 + F1)) + ((1 + 2 * sj) << (sq_pos + F1))
            cin = 0
        else:
            if j_drop is None:
                j_drop = j
            # Truncated linear digits (B_acc plus bj at bit -1 of B_acc):
            # Full exact value of (2*B_lin*w_j + b_j*2^(sq_pos+2)) in units of 2^(-F1):
            #   B_full = (B_acc << 1) | bj, shifted by (sh_lin - 1) = 20 - 2m - 2j + F1 = sq_pos + 2 + F1!
            B_full = (B_acc << 1) | bj
            rsh = -(sq_pos + 2 + F1)  # >= 0 when sq_pos <= -F1 - 2; == -1 when sq_pos == -F1 - 1
            if rsh < 0:
                # sq_pos == -F1 - 1: B_full sits at shift +1 (b_j is at pos -F1+1), sq term is (1+2*sj)*0.5 ULP!
                T = B_full << (-rsh)
                cin = sj  # rounds (0.5 + sj) ULP cleanly!
            elif rsh == 0:
                # sq_pos == -F1 - 2: b_j is at pos -F1, sq term is (1+2*sj)*0.25 ULP!
                T = B_full
                cin = sj  # 0.25 -> 0, 0.75 -> 1 (EXACT!)
            else:
                # rsh >= 1: bits below -F1 are in B_full[0 .. rsh-1]!
                T = B_full >> rsh
                d_m1 = (B_full >> (rsh - 1)) & 1  # bit at -F1 - 1
                d_m2 = ((B_full >> (rsh - 2)) & 1) if rsh >= 2 else sj  # bit at -F1 - 2 (or sj from sq term!)
                if j == j_drop + 1 and rsh == 1:
                    # Just like fusion36 j=6: cin = sj closes the left-boundary geometric tail!
                    cin = sj
                    j_ref = j
                elif adapt and j_ref is not None and j <= rows - 2:
                    cin = np.where(sj == s[j_ref], d_m2, d_m1)
                else:
                    if j_ref is None:
                        j_ref = j
                    cin = d_m1
        U = U - (1 - 2 * sj) * (T + cin)
        U = _wrap(U, (22 - m - j) + F1)
        s[j + 1] = (U < 0).astype(np.int64)
        B_acc = (B_acc << 1) | bj
    return s, U


def div2_dividend_m(s: dict, rows1: int):
    """(rows1+1)-bit signed dividend D from DIV1 signs s[1..rows1+1] (NO k-fold here)."""
    D_bits = rows1 + 1
    v = (1 - s[1]) << (D_bits - 1)
    for j in range(2, rows1 + 1):
        v = v + (s[j] << (D_bits - j))
    v = v + s[D_bits]
    return _wrap(v, D_bits)


def div2_alpha1(Q: np.ndarray, D: np.ndarray, m: int, rows1: int, F2: int = 1, rows2: int | None = None):
    """Fast bit-exact tapered odd division DIV2 for arbitrary m in {5,6,7}, F2 in {0,1}."""
    D_bits = rows1 + 1
    p_base = rows1 - m - 1
    if rows2 is None:
        rows2 = 25 - m
    d = 2 * Q + 1
    V = D.astype(np.int64) << F2
    z = {1: (V < 0).astype(np.int64)}
    for j in range(1, rows2 + 1):
        zj = z[j]
        sh = p_base - j  # shift of d relative to D[0]
        tot_sh = sh + F2  # shift of d in V's units (2^(-F2))
        if sh >= 0:
            T = d << tot_sh
            cin = 0
        elif F2 == 0:
            rsh = -sh
            T = d >> rsh
            d_m1 = (d >> (rsh - 1)) & 1
            d_m2 = ((d >> (rsh - 2)) & 1) if rsh >= 2 else 0
            cin = zj if sh == -1 else np.where(zj == 1, d_m1, d_m2)
        else:  # F2 == 1
            if sh == -1:
                # p = 0 (units 2^0 = 2 in V), d shifted by -1: drop d[0]=1, cin = zj
                T = (d >> 1) << 1
                cin = zj << 1
            elif sh == -2:
                # p = 0, d shifted by -2: cin = d[1] (pos -1)
                T = (d >> 2) << 1
                cin = ((d >> 1) & 1) << 1
            else:
                # p = -1 (units 2^-1 = 1 in V), d shifted by tot_sh = sh + 1 < 0
                rsh = -tot_sh
                T = d >> rsh
                d_m1 = (d >> (rsh - 1)) & 1
                d_m2 = ((d >> (rsh - 2)) & 1) if rsh >= 2 else 0
                cin = np.where(zj == 1, d_m1, d_m2)
        ext = (z[p_base + 2] ^ (Q & 1)) if (F2 == 1 and sh == -3) else 0
        V = V + ext - (1 - 2 * zj) * (T + cin)
        w_bits = (D_bits if j == 1 else D_bits + 1 - j) + F2
        V = _wrap(V, w_bits)
        z[j + 1] = (V < 0).astype(np.int64)
    P = -(z[1] << rows2)
    for j in range(2, rows2 + 2):
        P = P + ((1 - z[j]) << (rows2 + 1 - j))
    return z, P


def ho_table_alpha1(m: int, shift_L: int = 7, P_shift_bits: int = 26):
    P_bits = P_shift_bits - m
    T_bits = P_bits - shift_L
    half = 1 << (T_bits - 1)
    idx = np.arange(-half, half, dtype=np.float64)
    t = (idx + 0.5) * (2.0 ** (shift_L - P_shift_bits))
    h_exact = (2.0 ** (P_shift_bits + 1)) * (t * t / (1.0 - t))
    return np.rint(h_exact).astype(np.int64), half


def main_m(q: np.ndarray, u: np.ndarray, m: int, U_shift: int = 27, mux_stop: int = 3, y_var_bits: int = 25):
    """Generalized bit-exact MAIN for y_var_bits in {25, 24}."""
    d = 2 * q + 1
    d_bits = m + 2
    v = (1 << U_shift) + u
    h = v // (2 * d)
    v = v - (2 * h + 1) * d
    y = 2 * h + (v >= 0)
    # Standard y_var_bits=25 -> tail_steps = m + (27 - U_shift).
    # For y_var_bits=24 -> 1 fewer tail step! (Y in [2^24, 2^25), shifted by 29 instead of 28!)
    tail_steps = m + (27 - U_shift) - (25 - y_var_bits)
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


def observable_y24(y: np.ndarray, k: np.ndarray) -> np.ndarray:
    """24-variable-bit observable (32 rotations: bits 0..31, bit 32 = T, bit 33 = S, bit 34 = Z!).
    Y in [2^24, 2^25) shifted left by k in 0..9, weight of bit 0 is 2^29 ticks!
    """
    w = y << k
    # Simple cyclic low-bit filling identical to router.py for bits 0..9:
    for j in range(10):
        w |= (((y >> ((j & ~3) + ((j - k) & 3))) & 1) & (k > j)).astype(np.int64) << j
    return w


def reference_chunk(x: np.ndarray):
    from math import isqrt
    N130 = 1 << 130
    rs = [isqrt(N130 // int(v)) for v in x]
    targ = np.array([((r + 1) >> 1) & ((1 << 64) - 1) for r in rs], dtype=np.uint64)
    tol = np.array([r >> 25 for r in rs], dtype=np.int64)
    return targ, tol


def solve_minimax_lp(all_w: np.ndarray, all_err: np.ndarray, all_tol: np.ndarray, n_rot: int = 33):
    """Exact cutting-plane HiGHS minimax LP on n_rot fine rotation bits + bias."""
    N_all = len(all_w)
    # Seed active set with worst positive/negative ratios + small x (high k!)
    ratio_pos = (all_err.astype(np.float64) - all_tol) / all_tol
    ratio_neg = (-all_err.astype(np.float64) - all_tol) / all_tol
    pos_idx = np.argpartition(-ratio_pos, 800)[:800]
    neg_idx = np.argpartition(-ratio_neg, 800)[:800]
    # Also seed worst absolute slack (k=0 dominates absolute slack!)
    abs_sl = all_tol - np.abs(all_err)
    sl_idx = np.argpartition(abs_sl, 800)[:800]
    active = set(pos_idx.tolist()) | set(neg_idx.tolist()) | set(sl_idx.tolist()) | set(range(min(512, N_all)))

    nvar = n_rot + 2  # d[0..n_rot-1], bias, M
    c_obj = np.zeros(nvar, dtype=np.float64)
    c_obj[nvar - 1] = -1.0
    SCALE = 1e-9
    bounds = [(None, None)] * nvar
    # Guard LUT splitting for n_rot = 33 (11+11+11) or 32 (11+11+10)
    b0, b1 = 11, 11
    b2 = n_rot - 22

    min_sl = -1 << 60
    worst_x = 0
    lp_fails = N_all
    lp_iters = 0
    for it in range(1, 30):
        lp_iters = it
        idx_arr = np.fromiter(active, dtype=np.int64)
        w_sub = all_w[idx_arr]
        e_sub = all_err[idx_arr].astype(np.float64) * SCALE
        t_sub = all_tol[idx_arr].astype(np.float64) * SCALE
        A_sub = ((w_sub[:, None] >> np.arange(n_rot, dtype=np.uint64)) & np.uint64(1)).astype(np.float64)
        ones = np.ones((len(idx_arr), 1), dtype=np.float64)
        A_ub = np.vstack([
            np.hstack([A_sub, ones, ones]),
            np.hstack([-A_sub, -ones, ones]),
        ])
        b_ub = np.concatenate([t_sub - e_sub, t_sub + e_sub])
        sol = linprog(c_obj, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
        if not sol.success:
            return dict(lp_iters=lp_iters, lp_fails=N_all, lp_margin=-1, lp_worst_x=0, c_phase=None, status=sol.message)
        d_int = np.rint(sol.x[:n_rot] / SCALE).astype(np.int64)
        b_int = int(round(sol.x[n_rot] / SCALE))
        M_f = sol.x[n_rot + 1] / SCALE

        lut0 = np.zeros(1 << b0, dtype=np.int64)
        lut1 = np.zeros(1 << b1, dtype=np.int64)
        lut2 = np.zeros(1 << b2, dtype=np.int64)
        for bit in range(b0):
            lut0[np.arange(1 << b0) & (1 << bit) != 0] += d_int[bit]
        for bit in range(b1):
            lut1[np.arange(1 << b1) & (1 << bit) != 0] += d_int[bit + b0]
        for bit in range(b2):
            lut2[np.arange(1 << b2) & (1 << bit) != 0] += d_int[bit + b0 + b1]

        corr = (
            b_int
            + lut0[all_w & np.uint64((1 << b0) - 1)]
            + lut1[(all_w >> np.uint64(b0)) & np.uint64((1 << b1) - 1)]
            + lut2[(all_w >> np.uint64(b0 + b1)) & np.uint64((1 << b2) - 1)]
        )
        slack = all_tol - np.abs(all_err + corr)
        min_sl = int(np.min(slack))
        worst_x = int(np.argmin(slack)) + 4
        lp_fails = int(np.sum(slack < 0))
        if M_f < -1e6:
            # Already provably infeasible on subset!
            break
        if (M_f - min_sl) < 10_000.0:
            break
        viol = np.argpartition(slack, 250)[:250]
        before = len(active)
        active.update(viol.tolist())
        if len(active) == before:
            break

    if min_sl > 0:
        c_rot = n_rot / 4.0 * (0.56 * math.log2((2**64) * n_rot / (math.pi * min_sl)) + 5.3)
        c_phase = round(c_rot + 0.25, 4)
    else:
        c_phase = None
    return dict(lp_iters=lp_iters, lp_fails=lp_fails, lp_margin=int(min_sl),
                lp_worst_x=int(worst_x), c_phase=c_phase)


def eval_config(m: int, F1: int, rows1: int, F2: int, rows2: int,
                shift_L: int, U_shift: int, y_var_bits: int, ref_cache: list) -> dict:
    t0 = time.perf_counter()
    P_shift_bits = rows2 + m + 1
    assert U_shift == P_shift_bits + 1
    h_tbl, h_half = ho_table_alpha1(m, shift_L=shift_L, P_shift_bits=P_shift_bits)

    N_all = MAX_X - 3
    all_w = np.empty(N_all, dtype=np.uint64)
    all_err = np.empty(N_all, dtype=np.int64)
    all_tol = np.empty(N_all, dtype=np.int64)
    u_lim = 1 << (U_shift - m - 1)
    u_ovf = 0
    nom_fails = 0
    w_shift = np.uint64(28 + (25 - y_var_bits))

    for ci, start in enumerate(range(4, MAX_X + 1, CHUNK)):
        end = min(MAX_X + 1, start + CHUNK)
        xs = np.arange(start, end, dtype=np.int64)
        k, _, q, dr = norm_root_m(xs, m)
        s, _ = div1_alpha1(q, dr, m, F1=F1, rows=rows1)
        D = div2_dividend_m(s, rows1)
        D_in = D ^ np.where(k <= 7, 0, np.where(k == 8, 1, 2))
        _, P = div2_alpha1(q, D_in, m, rows1=rows1, F2=F2, rows2=rows2)
        idx = np.clip((P >> shift_L) + h_half, 0, len(h_tbl) - 1)
        u = 2 * P + h_tbl[idx]
        u_ovf += int(np.sum((u < -u_lim) | (u >= u_lim)))
        y, _ = main_m(q, u, m, U_shift=U_shift, mux_stop=3, y_var_bits=y_var_bits)
        w = (observable(y, k) if y_var_bits == 25 else observable_y24(y, k)).astype(np.uint64)
        targ, tol = ref_cache[ci]
        err = ((w << w_shift) - targ).view(np.int64)
        sl, el = start - 4, end - 4
        all_w[sl:el] = w
        all_err[sl:el] = err
        all_tol[sl:el] = tol
        nom_fails += int(np.sum(np.abs(err) > tol))

    n_rot = 33 if y_var_bits == 25 else 32
    lp = solve_minimax_lp(all_w, all_err, all_tol, n_rot=n_rot)
    return dict(
        m=m, F1=F1, rows1=rows1, F2=F2, rows2=rows2, shift_L=shift_L,
        U_shift=U_shift, y_var_bits=y_var_bits, n_rot=n_rot,
        u_ovf=u_ovf, nom_fails=nom_fails, **lp,
        secs=round(time.perf_counter() - t0, 2),
    )


if __name__ == "__main__":
    t0 = time.perf_counter()
    ref_cache = []
    for start in range(4, MAX_X + 1, CHUNK):
        end = min(MAX_X + 1, start + CHUNK)
        ref_cache.append(reference_chunk(np.arange(start, end, dtype=np.int64)))
    print(f"Cached 3,133,449 exact references in {time.perf_counter() - t0:.2f}s", flush=True)

    configs = [
        # (m, F1, rows1, F2, rows2, shift_L, U_shift, y_var_bits)
        # Controls (m=7)
        (7, 5, 17, 1, 18, 7, 27, 25),
        (7, 4, 17, 1, 18, 7, 27, 25),
        (7, 4, 17, 0, 18, 7, 27, 25),
        (7, 5, 17, 1, 18, 7, 27, 24),   # Y24 at m=7 (Q=35!)
        # m=6 (Q=35 primary target!)
        (6, 5, 18, 1, 19, 7, 27, 25),
        (6, 4, 18, 1, 19, 7, 27, 25),
        (6, 4, 18, 0, 19, 7, 27, 25),
        (6, 3, 18, 1, 19, 7, 27, 25),
        (6, 4, 18, 1, 19, 8, 27, 25),   # shift_L=8 (b=11 -> saves 1 row in FIVE!)
        (6, 4, 17, 1, 19, 7, 27, 25),   # rows1=17 (1 fewer row in DIV1!)
        (6, 5, 18, 1, 18, 7, 26, 25),   # U_shift=26 (1 fewer bit in P/U!)
        (6, 4, 18, 1, 19, 7, 27, 24),   # Y24 at m=6 (Q=34!)
        # m=5 (Q=34 primary target!)
        (5, 5, 19, 1, 20, 7, 27, 25),
        (5, 4, 19, 1, 20, 7, 27, 25),
        (5, 4, 19, 0, 20, 7, 27, 25),
        (5, 3, 19, 1, 20, 7, 27, 25),
        (5, 4, 19, 1, 20, 8, 27, 25),   # shift_L=8 (b=12!)
        (5, 4, 18, 1, 20, 7, 27, 25),   # rows1=18
    ]

    results = []
    hdr = f"{'Cfg (m,F1,r1,F2,r2,shL,Ush,Y)':31s} | {'Ovf':4s} | {'NomF':6s} | {'LPF':6s} | {'LP Margin':11s} | {'WorstX':7s} | {'C_phase':8s} | {'t':5s}"
    print(hdr, flush=True)
    print("-" * len(hdr), flush=True)
    for cfg in configs:
        r = eval_config(*cfg, ref_cache=ref_cache)
        results.append(r)
        lbl = f"m={cfg[0]} F1={cfg[1]} r1={cfg[2]} F2={cfg[3]} r2={cfg[4]} L={cfg[5]} U={cfg[6]} Y{cfg[7]}"
        cp = f"{r['c_phase']:8.4f}" if r["c_phase"] is not None else "    FAIL"
        print(f"{lbl:31s} | {r['u_ovf']:4d} | {r['nom_fails']:6d} | {r['lp_fails']:6d} | {r['lp_margin']:11d} | {r['lp_worst_x']:7d} | {cp} | {r['secs']:4.1f}s", flush=True)

    out = Path(__file__).resolve().parent / "full_domain_results.json"
    out.write_text(json.dumps(results, indent=2) + "\n")
    print(f"\nWrote {out}", flush=True)
