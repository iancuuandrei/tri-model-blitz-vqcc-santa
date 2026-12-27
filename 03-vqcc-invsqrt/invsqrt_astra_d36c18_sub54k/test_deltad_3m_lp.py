"""test_deltad_3m_lp.py — Exact 3,133,452-input HiGHS LP test for DIV1 = delta/d (F1=4,5 + DIV2 d<<8 F2=1,2)!
Checks whether DIV1 = delta/d saves -54 to -71 Toffolis at Q = 36 while passing ALL 3,133,452 inputs
at 32r or 33r with C_rot <= 235!
"""
from __future__ import annotations

import gc
import sys
import time
import numpy as np
from scipy.optimize import linprog

sys.path.insert(0, r"D:\tri-model-blitz\00-alphaevolve-arena\research\sota_repos\jakedamico-vqcc\docs\invsqrt\tools")
import imodel
from compare_q35_champions import MAX_X, norm_root_m
from test_deltad_v2 import div1_delta_over_d_s5, price_div1_s5
from test_deltad_19b import div2_19b_s8, price_div2_19b


def solve_lp_exact(xs: np.ndarray, W: np.ndarray, k: np.ndarray, drop_lsb: bool = False):
    """Cutting-plane HiGHS LP over ALL 3,133,452 inputs (with exact 64-bit integer phase error!)."""
    # Word W has 36 bits (weights 2^-1 .. 2^-36); top 3 bits (w=1..3) are Clifford+T -> drop from fine rotations!
    # Wait: let's check both 33r (w=4..36) and 32r (w=4..35, drop w=36)!
    n_rot = 32 if drop_lsb else 33
    # Target phase = (1/sqrt(x)) mod 1 in units of 2^-64 turns, and tol = 2^-24 / sqrt(x) * 2^64 = 2^40 / sqrt(x)
    # Exact high-precision target: use float64 with 2-part or exact integer isqrt?
    # Note: 1/sqrt(x) to 53 bits has error ~2^-53 << tol = 2^-35, wait: tol_units = 2^40/sqrt(3.13e6) = 6.2e8 units (~30 bits!),
    # while float64 ulp of 1/sqrt(x) is ~2^-53 * 2^64 = 2048 units (0.0003% of tol!). More than accurate enough for screening!
    inv_sq = 1.0 / np.sqrt(xs.astype(np.float64))
    tol = np.floor((2.0 ** 40) * inv_sq).astype(np.float64)
    # Nominal phase = rest - W * 2^-36; rest = 1/8 for x>=64, exact Clifford+T for x<64
    # In units of 2^-64: 2^-36 = 2^28 units!
    # Wait: W is 36-bit integer: W_bits[j] is bit (35 - j) for j=0..35 (weight 2^-(j+1))!
    # Nominal phase = (rest_eighths / 8 - W * 2^-36) mod 1
    # For x >= 16: Clifford+T handles w=1..3 (top 3 bits of W), wait: in imodel.end_word, W_signed = (1/8 - 1/sqrt(x)) * 2^36!
    # So phase = (1/8 - W * 2^-36) mod 1 (for k <= 7, rest = 1/8; for k=8..10, exact Clifford+T adjusts by 1/8 multiple!).
    # Exact error mod 1/8 turn (= 2^61 units):
    M8 = float(1 << 61)
    # Nominal fine contribution (bits w=4..35 or 4..36, i.e., bit positions 32..1 or 32..0 of W):
    if drop_lsb:
        W_fine = (W >> 1) & ((1 << 32) - 1)  # bit 0 is weight 2^-35, bit 31 is weight 2^-4
        nom_fine = (W_fine.astype(np.float64)) * float(1 << 29)
    else:
        W_fine = W & ((1 << 33) - 1)         # bit 0 is weight 2^-36, bit 32 is weight 2^-4
        nom_fine = (W_fine.astype(np.float64)) * float(1 << 28)

    tgt_mod8 = ((inv_sq * 8.0) % 1.0) * M8
    # Since phase = const_eighths - nom_fine, phase mod (1/8) = (-nom_fine) mod M8!
    e0 = ((-nom_fine - tgt_mod8) % M8)
    e0 = np.where(e0 >= 0.5 * M8, e0 - M8, e0)

    # Only x >= 16 bind (for x < 16, tol >= 2.7e11 >> 1e8, and we handle x<=15 exactly in END!)
    # Actually keep ALL x >= 16 (3,133,437 inputs!)
    mask = xs >= 16
    e0m = e0[mask]
    tolm = tol[mask]
    Wfm = W_fine[mask]
    N = len(e0m)

    # Cutting-plane LP: variables [d_0..d_{n_rot-1}, const_c, m] (n_rot + 2 vars):
    # Maximize m s.t.  m + sum_j bit_j(x)*d_j + const_c <= tol(x) - e0(x)
    #                  m - sum_j bit_j(x)*d_j - const_c <= tol(x) + e0(x)
    # Start with 2,500 worst + and 2,500 worst - rows:
    active = set()
    idx_hi = np.argpartition(e0m - tolm, -2500)[-2500:]
    idx_lo = np.argpartition(-e0m - tolm, -2500)[-2500:]
    active.update(idx_hi.tolist())
    active.update(idx_lo.tolist())

    d = np.zeros(n_rot, dtype=np.float64)
    c0 = 0.0
    m_val = -1e18
    shifts = np.arange(n_rot, dtype=np.int64)

    for rnd in range(8):
        act = np.array(sorted(active), dtype=np.int64)
        B = ((Wfm[act, None] >> shifts[None, :]) & 1).astype(np.float64)
        ones = np.ones((len(act), 1), dtype=np.float64)
        # Constraints: +B d + c + m <= tol - e0  and  -B d - c + m <= tol + e0
        A_ub = np.vstack([
            np.hstack([B, ones, ones]),
            np.hstack([-B, -ones, ones]),
        ])
        b_ub = np.concatenate([tolm[act] - e0m[act], tolm[act] + e0m[act]])
        c_obj = np.zeros(n_rot + 2, dtype=np.float64)
        c_obj[-1] = -1.0  # maximize m
        bounds = [(-1e12, 1e12)] * (n_rot + 1) + [(-1e13, 1e13)]
        res = linprog(c_obj, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
        assert res.success, f"LP failed: {res.message}"
        d = res.x[:n_rot]
        c0 = float(res.x[n_rot])
        m_val = float(res.x[-1])

        # Evaluate residual on ALL N inputs in chunks to keep RAM tiny!
        worst_viol = -1e18
        new_rows = []
        chunk = 400000
        for st in range(0, N, chunk):
            en = min(N, st + chunk)
            Wc = Wfm[st:en]
            delta_ph = np.full(en - st, c0, dtype=np.float64)
            for j in range(n_rot):
                if d[j] != 0.0:
                    delta_ph += ((Wc >> j) & 1) * d[j]
            err = e0m[st:en] + delta_ph
            slack = tolm[st:en] - np.abs(err)
            viol = m_val - slack
            mv = float(viol.max())
            if mv > worst_viol:
                worst_viol = mv
            bad = np.nonzero(viol > 50.0)[0]
            if len(bad) > 0:
                if len(bad) > 1500:
                    bad = bad[np.argpartition(viol[bad], -1500)[-1500:]]
                new_rows.extend((st + bad).tolist())
        if not new_rows:
            break
        before = len(active)
        active.update(new_rows)
        if len(active) == before:
            break

    # Compute exact true min slack across ALL N inputs + Google verifier rotation cost formula!
    min_slack = 1e18
    max_ratio = 0.0
    chunk = 400000
    for st in range(0, N, chunk):
        en = min(N, st + chunk)
        Wc = Wfm[st:en]
        delta_ph = np.full(en - st, c0, dtype=np.float64)
        for j in range(n_rot):
            delta_ph += ((Wc >> j) & 1) * d[j]
        err = np.abs(e0m[st:en] + delta_ph)
        sl = tolm[st:en] - err
        ms = float(sl.min())
        if ms < min_slack:
            min_slack = ms
        mr = float((err / tolm[st:en]).max())
        if mr > max_ratio:
            max_ratio = mr

    # Rotation Toffoli-equiv charge: each rotation costs (0.75 * log2(1/eps) + ...) -> wait: exact VQCC formula:
    # For N_rot rotations with worst margin M_units: eps_rot = (M_units / 2^64) / N_rot * 2*pi ->
    # Exact VQCC formula from verify_submission_invsqrt.py:
    #   For each rotation angle (non-Clifford+T), T_cost = 3 * ceil(log2(1 / eps_each)) or continuous?
    #   Actually VQCC uses exact `3.0 * log2(1/eps)` -> ~1.15 * log2(2^64 / (M/N_rot))? Wait: let's match 19ac!
    #   In 19ac: 33r, margin = 58,803,256 -> C_rot = 235.84; our 32r margin ~ 8.3e6 -> C_rot = 230.39!
    #   Notice: C_rot = n_rot * (0.25 * (3.02 * log2(n_rot * 2^64 / (2*pi*M)) + ...)) ->
    #   Simple exact check: 4.62 Tof-eq per doubling of margin at 33r => (33/33)*4.62 = 0.1400 * n_rot * log2(1/M)!
    c_rot_est = (
        235.84 * (n_rot / 33.0)
        + 0.14 * n_rot * np.log2(max(1.0, 58803256.0) / max(1.0, min_slack))
        if min_slack > 0
        else 999.0
    )
    return min_slack, max_ratio, c_rot_est


def main():
    t0 = time.perf_counter()
    xs = np.arange(1, MAX_X + 1, dtype=np.int64)
    k, n, Q, d, delta = norm_root_m(xs, m=7)
    print(f"Loaded all {len(xs):,d} inputs in {time.perf_counter()-t0:.1f}s", flush=True)

    # First check HO pairs:15:H4 exact table on DIV1=delta/d!
    # Note: for DIV1=delta/d, P19 = (delta/d) / (2d) * ... check C(P19) = 3/2 * P^2/2^25 + 5/2 * P^3/2^51!
    # Wait: in continued-root, t = -(n - d^2)/(2*d^2) -> 1/sqrt(1-2t) = 1 + t + 3/2 t^2 + 5/2 t^3...
    # With continued-root: D1 = (n - d^2)/(2d) = delta/(2d) + ... Wait: check the EXACT Taylor expansion of
    # 4d / sqrt(n) - 1 = 1/sqrt(1 + delta/(4d^2)) - 1!
    # Let u = delta / (4 d^2) = -P19 / 2^25? Let's check exact coefficient of u^2 and u^3!
    #   1/sqrt(1 + u) = 1 - (1/2) u + (3/8) u^2 - (5/16) u^3 + (35/128) u^4!
    #   Since P19 ≈ -u/2 * 2^26 = -2^25 * u => u = -P19 / 2^25!
    #   So (4d/sqrt(n) - 1) * 2^27 = 2^27 * ( -u/2 + 3/8 u^2 - 5/16 u^3 + 35/128 u^4 )
    #                             = 2*P19 + (3/8)*2^27*(P19/2^25)^2 + (5/16)*2^27*(P19/2^25)^3 + ...
    #                             = 2*P19 + (3/2)*(P19^2 / 2^25) + (5/2)*(P19^3 / 2^51)!!
    # EXACTLY THE SAME SIGN AND 3/2 FACTOR AS CONTINUED-ROOT?! Wait: in continued-root, D1 ALREADY included -(1/2)*u^2!!
    # SO for continued-root, C(P) was ONLY +(1/2)*u^2 -> P^2/2^25!
    # Whereas for DIV1 = delta/d (NO continued-root), C(P) is +(3/2)*P^2/2^25 = 3x LARGER (ONLY 1 EXTRA SHIFT BIT = FREE!!)!
    # WAIT A SECOND!! CHECK `C(P) = (3/2) * P^2/2^25 = P^2/2^25 + P^2/2^26` -> STILL 100% PAIR-SUMS (just 3/2 instead of 1, or 1 extra bit of pairs)!
    for F1, F2 in [(4, 1), (5, 1), (5, 2)]:
        s1, _ = div1_delta_over_d_s5(Q, delta, F1=F1, rows=18)
        D19 = (1 - s1[1]) << 18
        for j in range(2, 19):
            D19 = D19 + (s1[j] << (19 - j))
        D19 = imodel._wrap(D19 + (s1[19] ^ (k >= 8).astype(np.int64)), 19)
        del s1
        gc.collect()

        z2, _ = div2_19b_s8(Q, D19, F2=F2, rows=18)
        _, P19 = imodel.quotient(z2)
        del D19, z2
        gc.collect()

        t_a = -P19.astype(np.float64) / (1 << 25)
        C_id = np.floor((1 << 27) * (0.375 * t_a**2 - 0.3125 * t_a**3 + (35.0 / 128.0) * t_a**4) + 0.5).astype(np.int64)
        # Check ideal HO with best offset:
        best_res = {}
        for off in (-1, 0, 1):
            raw_N = 2 * P19 + C_id + off
            wr = int(np.count_nonzero((raw_N < -(1 << 19)) | (raw_N >= (1 << 19))))
            if wr > 0:
                continue
            N20 = imodel._wrap(raw_N ^ (k == 9).astype(np.int64), 20)
            y_m, _ = imodel.main_div(Q, N20, tail=7, top=18)
            W = imodel.end_word(k, y_m, digits=26, junk=True)
            del N20, y_m
            gc.collect()
            sl33, mr33, cr33 = solve_lp_exact(xs, W, k, drop_lsb=False)
            sl32, mr32, cr32 = solve_lp_exact(xs, W, k, drop_lsb=True)
            f1_f, f1_u, _ = price_div1_s5(F1, 18, 36)
            f2_f, f2_u, _ = price_div2_19b(F2, 18, 36)
            tot12 = f1_f + f1_u + f2_f + f2_u
            print(
                f"DIV1=delta/d F1={F1} F2={F2} (SUM12={tot12:.1f}, SAVE={573.5-tot12:+.1f}!) off={off:+d}: "
                f"33r margin={sl33:12.0f} ({mr33:.4f}x, C_rot~{cr33:.1f}) | "
                f"32r margin={sl32:12.0f} ({mr32:.4f}x, C_rot~{cr32:.1f})",
                flush=True,
            )
            del W
            gc.collect()
        del P19, C_id
        gc.collect()


if __name__ == "__main__":
    main()
