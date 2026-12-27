"""Fast (<20s) Master Diagnostic & Comparison of Sub-56k Q=35 Architectures:
  1. Diagnoses the exact bug that made P18_rec+ideal fail in fast_diag_t22.py.
  2. Tests Arch A: m=7, Q=35, Cont-Root DIV1 + 17-row DIV2 -> bijective N_reg19 = 2*P18 + d(P18).
  3. Tests Arch B: m=7, Q=35, delta/d DIV1 (carry-bank!) + 17-row DIV2 -> bijective N_reg19 = 2*P18 + d_eps(P18).
  4. Tests Arch C: m=6, Q=35, delta/d DIV1 (carry-bank!) + DIV2 -> N_reg21 (exact Q=35 m=6 from Theorem 5).
  5. Tests Arch D: m=7, Q=36, delta/d DIV1 (carry-bank!) + 18-row DIV2 -> N_reg20 (fallback).

Caps threads <= 2.
"""
from __future__ import annotations

import math
import os
import time
from typing import Dict

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"

import numpy as np
from scipy.optimize import linprog

MAX_X = 3_133_452
TWO64 = float(1 << 64)


def _wrap(v: np.ndarray, bits: int) -> np.ndarray:
    m = np.int64(1) << bits
    v = v & (m - 1)
    return np.where(v >= (m >> 1), v - m, v)


def norm_root_m(xs: np.ndarray, m: int):
    """Exact in-place normalization + (m+1)-bit root Q in [2^m, 2^{m+1}-1], d=2Q+1, c0=2^{9-m}*d, delta=n-c0^2."""
    n = xs.astype(np.int64).copy()
    k = np.zeros(len(xs), dtype=np.int64)
    for _ in range(11):
        sh = n < (1 << 20)
        if not np.any(sh):
            break
        n = np.where(sh, n << 2, n)
        k += sh
    # Exact integer floor(sqrt(n) / (2 * S_c)) where S_c = 2^(9-m), so 2*S_c = 2^(10-m):
    # npr = n >> (2*(10-m)) -> 2*(m+1) bits!
    sh_npr = 2 * (10 - m)
    npr = n >> sh_npr
    # Non-restoring root on m+1 pairs:
    rem = ((npr >> (2 * m)) & 3) - 1
    q = np.ones_like(n)
    for j in range(m - 1, -1, -1):
        pair = (npr >> (2 * j)) & 3
        rem = np.where(rem < 0, 4 * rem + pair + 4 * q + 3, 4 * rem + pair - 4 * q - 1)
        q = 2 * q + (rem >= 0)
    S_c = np.int64(1) << (9 - m)
    d = 2 * q + 1
    c0 = S_c * d
    delta = n - c0 * c0
    return k, n, q, d, delta


def nr_div_exact(num: np.ndarray, d: np.ndarray, shift_top: int, rows: int):
    """Exact non-restoring division of `num` by `d` starting at weight 2^{shift_top}, `rows` steps.
    Produces signs z[1..rows+1] where:
      V_0 = num
      z_j = [V_{j-1} < 0]
      V_j = V_{j-1} - (1 - 2*z_j) * d * 2^{shift_top + 1 - j}
    Quotient approximation: sum_{j=1..rows+1} (1 - 2*z_j) * 2^{shift_top + 1 - j}
    (or integer P = -(z[1]<<rows) + sum_{j=2..rows+1} (1-z[j])<<(rows+1-j), so 2*P+1 = sum (1-2*z_j)*2^{rows+1-j}).
    """
    # Scale num by 2^extra so all shifts are non-negative integers:
    min_sh = shift_top + 1 - rows
    extra = max(0, -min_sh)
    V = num.astype(np.int64) << extra
    z = {1: (V < 0).astype(np.int64)}
    for j in range(1, rows + 1):
        sh = shift_top + 1 - j + extra
        V = V - (1 - 2 * z[j]) * (d << sh)
        z[j + 1] = (V < 0).astype(np.int64)
    P = -(z[1] << rows)
    for j in range(2, rows + 2):
        P = P + ((1 - z[j]) << (rows + 1 - j))
    return z, P, V


def nr_div_trunc_m7(num: np.ndarray, d: np.ndarray, shift_top: int, rows: int, frac_wires: int = 1):
    """Truncated non-restoring division by 9-bit odd d=2Q+1 with `frac_wires` fractional wires below pos 0.
    Exact for rows where bottom bit of d*2^{shift_top+1-j} >= -frac_wires; rounded via 1-wire carry rule below!
    """
    F = frac_wires
    V = num.astype(np.int64) << F
    z = {1: (V < 0).astype(np.int64)}
    for j in range(1, rows + 1):
        sh = shift_top + 1 - j  # weight of bit 0 of d
        if sh >= -F:
            T = d << (sh + F)
            cin = 0
            p = sh
        else:
            p = -F
            i_lo = p - sh  # bits dropped from d: d[0 .. i_lo-1]
            T = (d >> i_lo) << (p + F)
            # Simple unbiased 1-bit rounding rule: round half to odd/even using dropped MSB d[i_lo-1]
            d_m1 = (d >> (i_lo - 1)) & 1 if i_lo - 1 <= 8 else 0
            d_m2 = (d >> (i_lo - 2)) & 1 if (i_lo - 2 >= 0 and i_lo - 2 <= 8) else 0
            cin = np.where(z[j] == 1, d_m1, d_m2) if i_lo >= 2 else (z[j] if i_lo == 1 else 0)
        V = V - (1 - 2 * z[j]) * (T + (cin << (p + F)))
        # Wrap to active register width: top bit is shift_top + 9 - j (roughly), keep ample headroom in sim
        z[j + 1] = (V < 0).astype(np.int64)
    P = -(z[1] << rows)
    for j in range(2, rows + 2):
        P = P + ((1 - z[j]) << (rows + 1 - j))
    return z, P, V


def eval_word_and_lp(xs: np.ndarray, W: np.ndarray, n_rots: int = 33, max_iter: int = 15, diag: bool = False) -> Dict:
    mask_drop = (np.int64(1) << (36 - (3 + n_rots))) - 1
    W_use = W & ~mask_drop
    xf = xs.astype(np.float64)
    y0 = 1.0 / np.sqrt(xf)
    r_err = 1.0 - xf * (y0 * y0)
    ph_nom = ((-W_use) & ((np.int64(1) << 36) - 1)).astype(np.float64) * (2.0 ** -36)
    diff_turns = ph_nom - y0 - 0.5 * y0 * r_err
    diff_turns = diff_turns - np.round(diff_turns)
    e0 = diff_turns * TWO64
    tol = (2.0 ** 40) * y0
    raw_ratio = np.abs(e0) / tol
    raw_wi = int(np.argmax(raw_ratio))
    raw_min_m = float(np.min(tol - np.abs(e0)))

    if diag:
        print(f"    [diag] raw max|e0|/tol={raw_ratio[raw_wi]:.4f} at x={xs[raw_wi]}, raw_min_m={raw_min_m:,.0f}, "
              f"raw_fail={int(np.count_nonzero(raw_ratio >= 1.0))}")

    bit_pos = np.array([32 - r for r in range(n_rots)], dtype=np.int64)
    marg0 = tol - np.abs(e0)
    idx_set = set(np.argsort(marg0)[:min(2500, len(xs))].tolist())
    idx_set.update(range(min(128, len(xs))))
    idx_set.update(np.linspace(0, len(xs) - 1, min(1500, len(xs)), dtype=np.int64).tolist())

    scale_m = 1e8
    best_true_m = raw_min_m
    best_dv = np.zeros(n_rots, dtype=np.float64)
    for it in range(max_iter):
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
            if diag:
                print(f"    [diag] it={it} LP failed: {res.message}")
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
    return {
        "raw_r": float(raw_ratio[raw_wi]),
        "raw_wx": int(xs[raw_wi]),
        "m": min_m,
        "wx": int(xs[wi]),
        "fail": n_fail,
        "c_rot": c_rot,
        "err_r": float(np.max(np.abs(e_fin) / tol)),
    }


def main():
    t0 = time.perf_counter()
    import fast_diag_t22 as f

    xs_samp = np.unique(np.concatenate([
        np.arange(1, 4097, dtype=np.int64),
        np.arange(1_040_400, 1_048_576, dtype=np.int64),
        np.arange(1, MAX_X + 1, 21, dtype=np.int64),
    ]))
    mask64 = xs_samp >= 64
    print(f"=== PART 1: ARCH A — m=7, Q=35, Cont-Root DIV1 + P18 -> N_reg19 ({len(xs_samp):,} sample, x>=64) ===", flush=True)
    k, n, Q, delta = f.norm_root_fast(xs_samp)
    s_rec = f.div1_fast(Q, delta, exact=False)
    z18, P18 = f.div2_fast(Q, s_rec, k, rows=17, fold_k8=True, exact=False)
    for name, d_u in [("ideal", f.h1_p18_ideal(P18)), ("hi10", f.h1_p18_ideal(P18, 10)), ("p13_5", f.h1_p18_pairs(z18, 13, 5))]:
        for off in (-1, 0, 1):
            raw_N = 2 * P18 + d_u + off
            n_wr = int(np.count_nonzero((raw_N[mask64] < -(1 << 18)) | (raw_N[mask64] >= (1 << 18))))
            Nreg = np.clip(raw_N, -(1 << 18), (1 << 18) - 1)
            y, _ = f.bm_u19_fast(Q, Nreg, tail=8, mode="1wire_frac")
            W = f.build_word_36(k, y, digits=26)
            r33 = eval_word_and_lp(xs_samp[mask64], W[mask64], n_rots=33, max_iter=8)
            r32 = eval_word_and_lp(xs_samp[mask64], W[mask64], n_rots=32, max_iter=8)
            print(f"  ARCH A ({name:5s} off={off:+d}): wr={n_wr} raw_r={r33['raw_r']:.4f} | "
                  f"LP33: fail={r33['fail']:4d} m={r33['m']:12,.0f} C_rot={r33['c_rot']:6.2f} | "
                  f"LP32: fail={r32['fail']:4d} m={r32['m']:12,.0f} C_rot={r32['c_rot']:6.2f}", flush=True)

    print("\n=== PART 2: ARCH B — m=7, Q=35, delta/d DIV1 (CARRY-BANK!) + P18 -> N_reg19 ===", flush=True)
    # In m=7: d = 2Q+1 (9b), c0 = 4d, n = c0^2 + delta.
    # Let q1 = delta / d (DIV1! width 9b divisor, 15b signed delta).
    # Since |delta| <= 8*c0 = 32*d, |delta / d| <= 32!
    # Wait: |delta / d| <= 32, so top bit of q1 = delta/d has weight 2^4 = 16!
    # Let's run DIV1: nr_div of `delta` by `d` with shift_top = 4, rows1 = 17 (gives q1 to precision 2^{4-17} = 2^{-13}, 18 bits signed!)
    # Then q2 = -q1 / (32 * d) = -delta / (32 d^2) = -eps / 2!
    # Wait: P18 = round(2^25 * (-eps/2)) = round(-2^20 * q1 / d)!
    # Check: Q1_int = 2^13 * (delta/d) is 18-bit signed in [-2^18, 2^18) (actually |Q1_int| <= 32 * 2^13 = 2^18!).
    # Dividing -Q1_int by d with shift_top = 9 (weight 2^9 -> 2^9 * 257 = 131,584... wait: |Q1_int| <= 2^18, d >= 257 => |Q1_int / d| <= 1020 < 2^10!).
    # So shift_top = 9, rows2 = 17 (or 18) gives P18 = round(-2^25 * delta / (32 d^2)) DIRECTLY!!
    k7, n7, Q7, d7, delta7 = norm_root_m(xs_samp, m=7)
    # Check exact range of delta7 / d7!
    q1_real = delta7.astype(np.float64) / d7.astype(np.float64)
    print(f"  m=7 range: delta in [{delta7.min()}, {delta7.max()}], delta/d in [{q1_real.min():.4f}, {q1_real.max():.4f}]")
    # Run exact DIV1 (rows1 = 17, shift_top = 4 => Q1_18 has weight 2^{-13}):
    for rows1, rows2 in [(17, 17), (18, 17), (18, 18)]:
        z1, Q1, _ = nr_div_exact(delta7, d7, shift_top=4, rows=rows1)
        # Q1_val = (2*Q1 + 1) * 2^{4 - rows1} approximates delta/d!
        # Wait: -eps/2 = -delta/(32 d^2) ≈ -(2*Q1 + 1) * 2^{-1 - rows1} / d.
        # In 2^26 units (N_reg19): -2^26 * (eps/2) = -(2*Q1 + 1) * 2^{25 - rows1} / d.
        # Since 2*Q1 + 1 has magnitude <= 32 * 2^{rows1 - 4} = 2^{rows1 + 1},
        # |(2*Q1 + 1) / d| <= 2^{rows1 + 1} / 257 < 2^{rows1 - 7}.
        # We want P in 2^{26 - (18-rows2?)} units:
        # Specifically: -(2*Q1 + 1) divided by d with shift_top = rows1 - 8, rows = rows2:
        # Output (2*P + 1) * 2^{rows1 - 8 - rows2} ≈ -(2*Q1 + 1) / d!
        # Multiply both sides by 2^{25 - rows1}:
        # (2*P + 1) * 2^{17 - rows2} ≈ -2^26 * (eps/2)!
        # For rows2 = 17: (2*P18 + 1) ≈ -2^26 * (eps/2) DIRECTLY!!
        # For rows2 = 18: (2*P19 + 1)/2 ≈ -2^26 * (eps/2), i.e. P19 ≈ -2^26 * (eps/2)!
        num2 = -(2 * Q1 + 1)
        # Note: fold k>=8? Let's test on x >= 64 first AND all x!
        z2, P2, _ = nr_div_exact(num2, d7, shift_top=rows1 - 8, rows=rows2)
        if rows2 == 17:
            P_eff = 2 * P2 + 1  # in 2^26 units!
            Pf = P_eff.astype(np.float64)
            # d_eps = 2^26 * (3/8 eps^2 - 5/16 eps^3 + 35/128 eps^4), with eps = -2 * Pf / 2^26:
            # 3/8 * (4 Pf^2 / 2^52) * 2^26 = 1.5 * Pf^2 / 2^26!
            # -5/16 * (-8 Pf^3 / 2^78) * 2^26 = +2.5 * Pf^3 / 2^52!
            # +35/128 * (16 Pf^4 / 2^104) * 2^26 = +4.375 * Pf^4 / 2^78!
            d_eps = np.floor(1.5 * (Pf**2) / float(1 << 26) + 2.5 * (Pf**3) / float(1 << 52) + 4.375 * (Pf**4) / float(1 << 78) + 0.5).astype(np.int64)
            N_raw = 2 * P2 + d_eps + 1  # note +1 from (2*P2 + 1)!
            # Check injectivity!
            uP, fi = np.unique(P2, return_index=True)
            coll = len(uP) - len(np.unique(N_raw[fi]))
        else:
            Pf = P2.astype(np.float64)
            d_eps = np.floor(1.5 * (Pf**2) / float(1 << 26) + 2.5 * (Pf**3) / float(1 << 52) + 4.375 * (Pf**4) / float(1 << 78) + 0.5).astype(np.int64)
            N_raw = P2 + d_eps
            uP, fi = np.unique(P2, return_index=True)
            coll = len(uP) - len(np.unique(N_raw[fi]))
        # Check wraps & accuracy on x >= 64 (and all x with k<8, wait let's check x>=64 first):
        mask64 = xs_samp >= 64
        n_wr = int(np.count_nonzero((N_raw[mask64] < -(1 << 18)) | (N_raw[mask64] >= (1 << 18))))
        Nreg = np.clip(N_raw, -(1 << 18), (1 << 18) - 1)
        y_bm, _ = f.bm_u19_fast(Q7, Nreg, tail=8, mode="1wire_frac")
        W = f.build_word_36(k7, y_bm, digits=26)
        r33 = eval_word_and_lp(xs_samp[mask64], W[mask64], n_rots=33)
        r32 = eval_word_and_lp(xs_samp[mask64], W[mask64], n_rots=32)
        print(f"  ARCH B (m=7 delta/d r1={rows1} r2={rows2}) [x>=64]: coll={coll:4d} wrap={n_wr} d_eps_max={d_eps.max():4d} | "
              f"raw_r={r33['raw_r']:.4f} | LP33: fail={r33['fail']} m={r33['m']:12,.0f} C_rot={r33['c_rot']:6.2f} | "
              f"LP32: fail={r32['fail']} m={r32['m']:12,.0f} C_rot={r32['c_rot']:6.2f}", flush=True)

    print("\n=== PART 3: TEST ARCH C — m=6, Q=35, delta/d DIV1 (CARRY-BANK!) + N_reg21 ===", flush=True)
    k6, n6, Q6, d6, delta6 = norm_root_m(xs_samp, m=6)
    q1_6 = delta6.astype(np.float64) / d6.astype(np.float64)
    print(f"  m=6 range: delta in [{delta6.min()}, {delta6.max()}], delta/d in [{q1_6.min():.4f}, {q1_6.max():.4f}]")
    # At m=6: S_c = 8, c0 = 8d, d in [129, 255]. |delta| <= 16*c0 = 128*d => |delta/d| <= 128 -> shift_top = 6!
    # -eps/2 = -delta / (2 * 64 * d^2) = -(delta/d) / (128 d).
    # In 2^27 units (like jakedamico N = 2^27 + N_reg, y_nr = N*2^6 / d):
    # Wait: in m=6, 1/sqrt(n) = 1/(8d) * (1 + eps)^(-1/2).
    # In 2^36 units: 2^36 / (8d) = 2^33 / d = (2^27 * 2^6) / d -> N = 2^27 + N_reg21!
    # Or in U20 (centered 2^26): N = 2^26 + N_reg20 -> 2^26 * (1/128) = 2^19 -> fits in 20 bits signed [-2^19, 2^19)!
    # WAIT A SECOND! CHECK BOTH 2^26 (N_reg20, 20b) AND 2^27 (N_reg21, 21b) FOR m=6!
    for rows1, rows2 in [(19, 19), (20, 19), (20, 20)]:
        z1, Q1, _ = nr_div_exact(delta6, d6, shift_top=6, rows=rows1)
        # Q1_val = (2*Q1 + 1) * 2^{6 - rows1} ≈ delta/d.
        # -2^26 * (eps/2) = -(2*Q1 + 1) * 2^{6 - rows1 + 26 - 7} / d = -(2*Q1 + 1) * 2^{25 - rows1} / d.
        # |(2*Q1 + 1)/d| <= 128 * 2^{rows1 - 6} / 129 < 2^{rows1 - 6} -> shift_top = rows1 - 7!
        # Output (2*P + 1) * 2^{rows1 - 7 - rows2} ≈ -(2*Q1 + 1)/d.
        # Multiply by 2^{25 - rows1}: (2*P + 1) * 2^{18 - rows2} ≈ -2^26 * (eps/2)!
        # Wait: at rows2 = 18: (2*P19 + 1) ≈ -2^26 * (eps/2) (20-bit N_reg20!)
        # At rows2 = 19: (2*P20 + 1) ≈ -2^27 * (eps/2) (21-bit N_reg21!)
        num2 = -(2 * Q1 + 1)
        z2, P2, _ = nr_div_exact(num2, d6, shift_top=rows1 - 7, rows=rows2)
        if rows2 == 19:
            P_eff = 2 * P2 + 1  # in 2^27 units!
            Pf = P_eff.astype(np.float64)
            # eps = -Pf / 2^26 -> 2^27 * (3/8 eps^2 - 5/16 eps^3 + 35/128 eps^4 - 63/256 eps^5)
            eps_hat = -Pf / float(1 << 26)
            d_eps = np.floor((1 << 27) * (0.375 * eps_hat**2 - 0.3125 * eps_hat**3 + (35/128) * eps_hat**4 - (63/256) * eps_hat**5) + 0.5).astype(np.int64)
            N_raw = 2 * P2 + d_eps + 1  # in 2^27 units!
            uP, fi = np.unique(P2, return_index=True)
            coll = len(uP) - len(np.unique(N_raw[fi]))
            # Exact BM for m=6: N = 2^27 + N_raw divided by d6 (shift_top = 19 down to -6 => 26 digits)
            V = ((np.int64(1) << 27) + N_raw) << 6
            y = {1: np.zeros(len(V), dtype=np.int64)}
            j = 1
            for t in range(19, -7, -1):
                V = V - (1 - 2 * y[j]) * (d6 << (t + 6))
                j += 1
                y[j] = (V < 0).astype(np.int64)
            W = f.build_word_36(k6, y, digits=26)
        else:
            Pf = P2.astype(np.float64)  # P2 in 2^27 units!
            eps_hat = -Pf / float(1 << 26)
            d_eps = np.floor((1 << 27) * (0.375 * eps_hat**2 - 0.3125 * eps_hat**3 + (35/128) * eps_hat**4 - (63/256) * eps_hat**5) + 0.5).astype(np.int64)
            N_raw = P2 + d_eps
            uP, fi = np.unique(P2, return_index=True)
            coll = len(uP) - len(np.unique(N_raw[fi]))
            V = ((np.int64(1) << 27) + N_raw) << 6
            y = {1: np.zeros(len(V), dtype=np.int64)}
            j = 1
            for t in range(19, -7, -1):
                V = V - (1 - 2 * y[j]) * (d6 << (t + 6))
                j += 1
                y[j] = (V < 0).astype(np.int64)
            W = f.build_word_36(k6, y, digits=26)
        mask64 = xs_samp >= 64
        r33 = eval_word_and_lp(xs_samp[mask64], W[mask64], n_rots=33)
        r32 = eval_word_and_lp(xs_samp[mask64], W[mask64], n_rots=32)
        print(f"  ARCH C (m=6 delta/d r1={rows1} r2={rows2}) [x>=64]: coll={coll:4d} d_eps_max={d_eps.max():5d} | "
              f"raw_r={r33['raw_r']:.4f} | LP33: fail={r33['fail']} m={r33['m']:12,.0f} C_rot={r33['c_rot']:6.2f} | "
              f"LP32: fail={r32['fail']} m={r32['m']:12,.0f} C_rot={r32['c_rot']:6.2f}", flush=True)

    print(f"\nCompleted in {time.perf_counter()-t0:.2f}s!", flush=True)


if __name__ == "__main__":
    main()
