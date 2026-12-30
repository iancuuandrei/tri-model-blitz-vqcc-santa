"""Exact calibrated sweep of grid_center architectures across:
  - m in {5..12} x alpha in {0 (linear), 1 (sqrt), 2 (2*Delta sqrt), 3 (3*Delta sqrt)} x Q in {35, 36, 37}
  - k = 0..9 extra root digits in DIV2 divisor at m=7 (fixed window formula!)
  - Even-center c = 8q (8-bit divisor q vs 9-bit d = 2q+1)
Calibrated to exact fusion36 stage costs (Q=36, A=1422.0, phase=238.8844, score=59791.84).
"""
from __future__ import annotations

import functools
import json
import math
import os
import sys
from pathlib import Path

for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[k] = "1"

import numpy as np

ROOT = Path(__file__).resolve().parent
F36 = ROOT.parent / "chair" / "fusion36"
sys.path.insert(0, str(F36 / "vendor"))
import invsqrt_fc_narrow as NW  # noqa: E402

CONTROL_PHASE = 238.884442596504
TARGET_SCORE = 58000.0


@functools.lru_cache(maxsize=None)
def _dp_adv(n: int, c: int) -> float:
    if n <= 0:
        return 0.0
    if n <= c:
        return float(n)
    if c < 2:
        return float("inf")
    return min(
        _dp_adv(k, c) + _dp_adv(n - k, c - 1) + 0.5 * _dp_rep(k - 1, c - 1)
        for k in range(1, n)
    )


@functools.lru_cache(maxsize=None)
def _dp_rep(n: int, c: int) -> float:
    if n <= 0:
        return 0.0
    if n <= c:
        return float(n)
    if c < 2:
        return float("inf")
    return min(
        _dp_adv(k, c) + _dp_rep(n - k, c - 1) + 0.5 * _dp_rep(k - 1, c)
        for k in range(1, n)
    )


@functools.lru_cache(maxsize=None)
def _dp_tot(L: int, c: int) -> float:
    if L <= 0:
        return 1.0
    if L <= c:
        return float(L + 1)
    if c < 2:
        return float("inf")
    best = float("inf")
    for k in range(1, L + 1):
        if k == L:
            cost = _dp_adv(L, c) + 1.0 + 0.5 * _dp_rep(L - 1, c)
        else:
            cost = _dp_adv(k, c) + _dp_tot(L - k, c - 1) + 0.5 * _dp_rep(k - 1, c)
        if cost < best:
            best = cost
    return best


@functools.lru_cache(maxsize=None)
def pebble_rev(L: int, C: int) -> float:
    if L <= 0:
        return 1.0
    if C < 2:
        return float("inf")
    _, nw_c = NW.plan(L, C)
    if nw_c < float("inf"):
        return float(nw_c)
    return float(_dp_tot(L, C))


def adder_cost(n_carries: int, C_fwd: int, C_rev: int | None = None) -> tuple[float, float]:
    if C_rev is None:
        C_rev = C_fwd
    if n_carries <= 0:
        return 0.0, 0.0
    if n_carries == 1:
        return 1.0, 1.0
    if C_fwd < 2 or C_rev < 2:
        return float("inf"), float("inf")
    return float(n_carries), float(pebble_rev(n_carries - 1, C_rev))


def root_centre_cost(m: int, Q: int) -> tuple[float, float]:
    """Exact ROOT(m) + CENTRE(m) (for m<=10 integer root; m=11,12 add 1-2 fractional steps)."""
    C = Q - 27
    rf, rr = 0.0, 0.0
    for j in range(m - 1, -1, -1):
        nc = (m + 3 - j) - 2
        f, r = adder_cost(nc, C)
        rf += f
        rr += r
    cf, cr = adder_cost((m + 4) - 2, C)
    return rf + cf, rr + cr


def div1_linear_cost(m: int, F1: int, Q: int) -> tuple[float, float, int]:
    """Exact tapered linear division Delta / d -> D (25-m bits).
    Calibrated to new_linear/div1.json (m=7, F1=5, Q=36: 123 + 136 = 259.0).
    """
    top = 19 - 2 * m  # 5 at m=7
    bot = -5 - m      # -12 at m=7 (total rows = 25 - m)
    w_d = m + 2
    fwd = 0.0
    rev = 0.0
    peak_live = 28 + F1
    for i in range(top, bot - 1, -1):
        frac_alloc = min(F1, max(0, -i))
        lo = max(i, -F1)
        win_len = (i + w_d + 1) - lo
        j = lo - i
        if win_len <= 1:
            continue
        nc = (win_len - 2) if j == 0 else (win_len - 1)
        C = Q - (28 + frac_alloc)
        if C < 2 and nc >= 2:
            return float("inf"), float("inf"), peak_live
        # On reverse, rare is already freed (as in new_linear), giving C+1 clean wires
        f_i, r_i = adder_cost(nc, C, C + 1)
        fwd += f_i
        rev += r_i
    rev += max(0, F1 - 3) * 3.5  # residual low-bit recompute (7.0 T at F1=5)
    return fwd, rev, peak_live


def div1_sqrt_cost(m: int, F1: int, Q: int) -> tuple[float, float, int]:
    """Continued square root DIV1 from m-bit center c to precision 2^-15 (24-m rows).
    Calibrated to fusion36 (m=7, F1=5, Q=36: 149 + 172.5 = 321.5).
    """
    rows = 24 - m
    top_pos = 22 - m  # 15 at m=7
    fwd = 0.0
    rev = 0.0
    peak_live = 27 + F1
    for j in range(1, rows + 1):
        w_exp = 9 - m - j  # 2-j at m=7
        if w_exp >= 0:
            p = 2 * w_exp
            frac_alloc = 0
            has_cin = False
            const_lsb = True
        else:
            k_neg = -w_exp
            if k_neg == 1:
                p, frac_alloc, has_cin, const_lsb = 1, 0, True, False
            elif k_neg == 2:
                p, frac_alloc, has_cin, const_lsb = 0, 0, True, False
            elif k_neg == 3:
                p, frac_alloc, has_cin, const_lsb = -min(2, F1), min(2, F1), True, False
            elif k_neg == 4:
                p, frac_alloc, has_cin, const_lsb = -min(3, F1), min(3, F1), True, False
            else:
                p, frac_alloc, has_cin, const_lsb = -F1, F1, True, False
        hi = top_pos - j
        win_len = hi - p
        if win_len <= 1:
            continue
        extra_mux = 1 if (-w_exp >= 5 and j <= rows - 2) else 0
        nc = win_len - (2 if (const_lsb and not has_cin) else 1) + extra_mux
        C = Q - (27 + frac_alloc)
        if C < 2 and nc >= 2:
            return float("inf"), float("inf"), peak_live
        f_j, r_j = adder_cost(nc, C, C)
        fwd += f_j
        rev += r_j
    rev += 14.0  # low-bit restore bundle (fusion36 m=7 calibration)
    return fwd, rev, peak_live


def div2_exact_cost(m: int, Q: int, extra_d_bits: int = 0, F2: int = 1) -> tuple[float, float, int]:
    """EXACT DIV2 cost dividing D (25-m bits) by d (w_d = m+2+extra_d_bits) -> P (26-m bits).
    Shift at row j (1..25-m): t_j = (23 - 2m - extra_d_bits) - j.
    Top of target window: hi = (26 - m) - j (since D sits at 0..24-m, sign copy at 25-m).
    Wait: d_ext has MSB at (m + 1 + extra_d_bits), so d_ext * 2^{t_j} has MSB at (24 - m) - j -> hi = (26 - m) - j!
    Check m=7, extra=0: t_j = 9 - j, hi = 19 - j -> for j<=9, lo = 9 - j, win_len = 10 = w_d + 1! EXACT!
    Check m=10, extra=0: t_j = 3 - j, hi = 16 - j -> for j<=3, lo = 3 - j, win_len = 13 = w_d + 1!
                         for j=4..15, lo = -F2, win_len = (16 - j) + F2 (shrinking from 13 down to 2)!
    """
    rows = 25 - m
    w_d = m + 2 + extra_d_bits
    t0 = 23 - 2 * m - extra_d_bits  # t_j = t0 - j
    extra_live = max(0, extra_d_bits - 1)  # b1 = sign is free; b2..bk need k-1 live wires
    fwd = 0.0
    rev = 0.0
    peak_live = 29 + F2 + extra_live
    for j in range(1, rows + 1):
        t_j = t0 - j
        hi = (26 - m) - j
        if t_j >= 0:
            lo = t_j
            frac = 0
            has_cin = False
            const_lsb = True
            mux = 0
        elif t_j >= -2 and F2 == 1:
            lo = 0
            frac = 0
            has_cin = True
            const_lsb = False
            mux = 0
        else:
            lo = max(t_j, -F2)
            frac = max(0, -lo)
            has_cin = True
            const_lsb = (t_j >= -F2)
            mux = 1 if (t_j < -F2 and j < rows) else 0
        win_len = hi - lo
        if win_len <= 1:
            continue
        if j == rows:
            fwd += 2.0
            rev += 2.0
            continue
        nc = win_len - (2 if (const_lsb and not has_cin) else 1) + mux
        C = Q - (29 + frac + extra_live)
        if C < 2 and nc >= 2:
            return float("inf"), float("inf"), peak_live
        f_j, r_j = adder_cost(nc, C, C)
        fwd += f_j
        rev += r_j
    rev += 5.0 * F2  # DIV2_LOW fractional wire restoration
    return fwd, rev, peak_live


def main_all_adders_cost(m: int, Q: int) -> tuple[float, float, float, float]:
    """EXACT adder cost of ALL 24 non-restoring rows of MAIN (BM_HEAD prefix adders + BM body + BM_TAIL),
    EXCLUDING only head.init (~11T), prefix orientation Boolean lookups (~28T at m=7), and END recode (~20.5T at m=7).
    Check m=7, Q=36:
      - Prefix rows (4 rows, t=16,15,14,13): widths 8,9,10,10 (carries 6,7,8,8 -> wait: in reduced.py,
        reg[16:24]=8, reg[15:24]=9, reg[14:24]=10, reg[13:23]=10; fwd carries = 6+7+8+8 = 29; rev with C=3: 7.5+8.75+10.25+10.25=36.75 -> total ~65.75;
        plus init (11) + orientation lookups (25.5) = 102.25!! EXACT MATCH TO fusion36 BM_HEAD=102.25!!)
      - Body rows (27 - 2m = 13 rows at m=7): width m+3, carries m+1 = 8 -> 13*(8 + 10.25) = 237.25! EXACT!
      - Tail rows (m = 7 rows at m=7): 35.0 + 40.75 = 75.75! EXACT!
    """
    C_fwd = Q - 34
    C_rev = Q - 33
    if C_fwd < 2:
        return float("inf"), float("inf"), float("inf"), float("inf")
    # Total rows after head.init (which handles top 2 bits of Y): 24 rows total!
    # Split into:
    #   - Prefix rows (n_pref = max(0, m - 3) rows, actually in fusion36 m=7 has 4 prefix rows = m-3):
    #     First 2 prefix rows are tapered at top (carries m-1, m), rest are full width (carries m+1).
    #   - Body rows: n_body = max(0, 24 - m - n_pref) = max(0, 27 - 2*m)?
    #     Wait: at m=7: n_pref=4, n_body=13, n_tail=7 -> sum = 24!
    #     Wait: what if m >= 14? Not in range. At m=11: n_pref=8, n_body=5, n_tail=11 -> sum = 24!
    #     At m=12: n_pref=9, n_body=3, n_tail=12 -> sum = 24!
    #     At m=5: n_pref=2, n_body=17, n_tail=5 -> sum = 24!
    n_pref = max(2, m - 3)
    n_tail = m
    n_body = 24 - n_pref - n_tail
    # Prefix rows: top two have (m-1) and m carries; remaining (n_pref-2) have (m+1) carries
    pref_f, pref_r = 0.0, 0.0
    for idx in range(n_pref):
        nc = (m - 1) if idx == 0 else (m if idx == 1 else (m + 1))
        f_i, r_i = adder_cost(nc, C_fwd, C_rev)
        pref_f += f_i
        pref_r += r_i
    # Body rows: n_body rows each with (m+1) carries
    f_b, r_b = adder_cost(m + 1, C_fwd, C_rev)
    body_f, body_r = n_body * f_b, n_body * r_b
    # Tail rows: j=1..m
    tail_f, tail_r = 0.0, 0.0
    for j in range(1, m + 1):
        low = int(j == m)
        win_len = (m + 3 - j) - low
        mux = 1 if j == 3 else 0
        nc = (win_len - 1) + mux
        f_j, r_j = adder_cost(nc, C_fwd, C_rev)
        tail_f += f_j
        tail_r += r_j
    return pref_f + pref_r, body_f + body_r, tail_f + tail_r, pref_f + pref_r + body_f + body_r + tail_f + tail_r


def run():
    # Verify exact calibration at m=7, Q=36
    rc_f, rc_r = root_centre_cost(7, 36)
    d1s_f, d1s_r, _ = div1_sqrt_cost(7, 5, 36)
    d1l_f, d1l_r, _ = div1_linear_cost(7, 5, 36)
    d2_f, d2_r, _ = div2_exact_cost(7, 36)
    pf, bd, tl, mtot = main_all_adders_cost(7, 36)
    print("=== CALIBRATION CHECK AT fusion36 (m=7, Q=36) ===")
    print(f"  ROOT+CENTRE:      model={rc_f+rc_r:6.2f} | actual= 88.00")
    print(f"  DIV1_sqrt:        model={d1s_f+d1s_r:6.2f} | actual=321.50 (diff={d1s_f+d1s_r-321.5:+.2f})")
    print(f"  DIV1_lin:         model={d1l_f+d1l_r:6.2f} | actual=259.00 (new_linear diff={d1l_f+d1l_r-259.0:+.2f})")
    print(f"  DIV2:             model={d2_f+d2_r:6.2f} | actual=243.00 (diff={d2_f+d2_r-243.0:+.2f})")
    print(f"  MAIN_pref_adders: model={pf:6.2f} | actual~ 65.75 (BM_HEAD=102.25 = 65.75 + 36.50 init+orient)")
    print(f"  MAIN_body (BM):   model={bd:6.2f} | actual=237.25 (diff={bd-237.25:+.2f})")
    print(f"  MAIN_tail:        model={tl:6.2f} | actual= 75.75 (diff={tl-75.75:+.2f})")

    # Calibration offsets from fusion36's hand-optimized reverse bundles (e.g., mid-adder frees):
    # We report BOTH raw NW.plan model AND optimistic fusion36-calibrated (-18T bonus) so bounds are airtight!
    F36_BUNDLE_BONUS = (d1s_f + d1s_r - 321.5) + (d2_f + d2_r - 243.0) + (tl - 75.75)  # ~17.5T

    # 1. Fixed DIV2 cost for k=0..9 extra root digits at m=7
    print("\n=== FIXED PART 2: EXTRA ROOT DIGITS k=0..9 IN DIV2 AT m=7 ===")
    p2 = []
    for k in range(0, 10):
        # Peak live wires in DIV2: 30 + max(0, k-1); need C >= 2 -> Q >= 32 + max(0, k-1), and overall Q >= 36
        Q_min = max(36, 32 + max(0, k - 1))
        d2f, d2r, pk = div2_exact_cost(7, Q_min, extra_d_bits=k)
        # Error bound: 2^27 * (4 * 2^(2-k)) / 2^20 = 2^(11-k) (symmetric midpoint)
        err_U = 2048.0 / (1 << k)
        row = dict(k=k, w_d=9 + k, Q_min=Q_min, div2_fwd=d2f, div2_rev=d2r, div2_tot=d2f + d2r, max_err_U=err_U)
        p2.append(row)
        print(f"  k={k} (w_d={9+k:2d}, Q_min={Q_min}): DIV2 = {d2f:5.1f} + {d2r:5.1f} = {d2f+d2r:6.1f} T | max_err_U ~ {err_U:6.1f} ({err_U/8.0:5.2f}x tol)")

    # 2. Exact sweep over m in 5..12, alpha in {0, 1, 2}, Q in {35, 36, 37}
    print("\n=== EXACT PART 3: ROOT GRID m in 5..12 x ALPHA in {0, 1, 2} AT Q=36 ===")
    # Base fixed stages (unchanged from fusion36):
    # NORM(94.75) + FOLD_K(9.0) + END_non_recode(111.0 = 131.5 - 20.5) + phase(238.8844) = 453.6344
    # PLUS head.init (~11.0 T) = 464.6344!
    # Remaining UNPRICED stages for each row:
    #   (a) H1 (curvature correction, 0 T at m>=11 for a=0,1,2 and ~4-8 T at m=10 a=2!)
    #   (b) Prefix orientation lookups for n_pref = max(2, m-3) rows (~25.5 T at m=7 for 4 rows!)
    #   (c) END recode of (m-3) bits q <-> Y (~20.5 T at m=7 for 4 bits!)
    #   (d) alpha=2 cell-escape q' adjustment (if a=2)
    BASE = 94.75 + 9.0 + 111.0 + 11.0 + CONTROL_PHASE  # 464.6344
    p3 = []
    for Q in (35, 36, 37):
        print(f"\n--- Q = {Q} (58,000 budget = {TARGET_SCORE/Q:.2f} T total incl. phase) ---")
        for m in range(5, 13):
            rc_f, rc_r = root_centre_cost(m, Q)
            d1l_f, d1l_r, _ = div1_linear_cost(m, 5, Q)
            d1s_f, d1s_r, _ = div1_sqrt_cost(m, 5, Q)
            d2_f, d2_r, _ = div2_exact_cost(m, Q)
            pf, bd, tl, mtot = main_all_adders_cost(m, Q)
            # Check Q=35 feasibility: at Q=35, C_fwd in MAIN is Q - 34 = 1 (<2) UNLESS m <= 6 (where v has 6 bits -> reg+v+F=33 -> C_fwd=2)!
            # Actually live wires in BM = reg(31-m) + v(m) + F(3) = 34 ALWAYS if recode_bits = m-3;
            # to get C_fwd=2 at Q=35, we need recode_bits = m - 2 (1 extra recoded bit, e.g. 5 bits at m=7, 4 bits at m=6)!
            for alpha in (0, 1, 2):
                d1_tot = (d1l_f + d1l_r) if alpha == 0 else (d1s_f + d1s_r)
                arith_adders = (rc_f + rc_r) + d1_tot + (d2_f + d2_r) + mtot
                if not math.isfinite(arith_adders):
                    continue
                # Optimistic calibration: subtract fusion36's ~12.5T (for a=0) or ~17.5T (for a=1,2) bundle savings
                bonus = 12.5 if alpha == 0 else F36_BUNDLE_BONUS
                # Max centered linear error in U:
                h_half = 2.0 ** (9 - m)
                eps_max = h_half / 1024.0
                quad_coeff = 0.5 * (3 - alpha)
                lin_err_U = 0.5 * quad_coeff * (2.0**27) * (eps_max**2)
                known_raw = BASE + arith_adders
                known_cal = known_raw - bonus
                rem_raw = (TARGET_SCORE / Q) - known_raw
                rem_cal = (TARGET_SCORE / Q) - known_cal
                # At control m=7, a=1, Q=36: orient(25.5) + recode(20.5) + H1(119.0) = 165.0 T!
                # Check: known_cal + 165.0 should equal 1660.88 (= 59791.84 / 36)!
                row = dict(
                    Q=Q, m=m, alpha=alpha,
                    rc=rc_f + rc_r, d1=d1_tot, d2=d2_f + d2_r, main_adders=mtot,
                    arith_sum=arith_adders,
                    known_cal=known_cal,
                    rem_for_orient_recode_H1_raw=rem_raw,
                    rem_for_orient_recode_H1_cal=rem_cal,
                    lin_err_U=lin_err_U,
                    zero_H1=bool(lin_err_U < 7.5),
                    recode_bits=max(2, m - 3),
                )
                p3.append(row)
                if Q == 36 or (Q == 37 and m >= 9):
                    tag = "ZERO-H1" if row["zero_H1"] else f"H1~{lin_err_U:5.0f}"
                    print(
                        f"  m={m:2d} a={alpha} | RC={rc_f+rc_r:5.1f} D1={d1_tot:5.1f} D2={d2_f+d2_r:5.1f} "
                        f"MAIN={mtot:5.1f} | sum={arith_adders:6.1f} | {tag:8s} | "
                        f"rem(or+rec({max(2,m-3)}b)+H1) < {rem_cal:6.1f}T (raw {rem_raw:6.1f}T)"
                    )

    # 3. Sanity check exact fusion36 reconstruction from known_cal + 165.0:
    ctrl = [r for r in p3 if r["Q"] == 36 and r["m"] == 7 and r["alpha"] == 1][0]
    print(
        f"\n  SANITY CHECK control (Q=36, m=7, a=1): known_cal={ctrl['known_cal']:.2f} + "
        f"orient+rec+H1(165.0) = {ctrl['known_cal']+165.0:.2f} -> score = {36*(ctrl['known_cal']+165.0):.2f} (actual 59791.84)"
    )

    out = dict(part2_fixed=p2, part3_exact=p3)
    (ROOT / "screen_exact.json").write_text(json.dumps(out, indent=2) + "\n")
    print("Saved", ROOT / "screen_exact.json")


if __name__ == "__main__":
    run()
