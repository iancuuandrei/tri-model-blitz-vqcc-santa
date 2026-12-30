"""Quantitative screen for quotient encoding / grid-center / extra-root-digit aliasing.

Evaluates on actual normalized InvSqrt domain (x in 1..3,133,452):
  1. Static asymmetric cell centers c = 8q + alpha & even-center c = 8q (m=7).
  2. Aliasing k = 0..9 extra root digits into DIV2 divisor (symmetric & optimal asymmetric).
  3. Finer/coarser root grid m in 5..12 across alpha in {0 (linear), 1 (sqrt), 2 (2*Delta sqrt), 3 (3*Delta sqrt)},
     including calibrated NW.plan stage budgets for Q in {35, 36, 37}.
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
ARCH = ROOT.parent
F36 = ARCH / "chair" / "fusion36"
sys.path.insert(0, str(F36 / "vendor"))
sys.path.insert(0, str(F36))
import invsqrt_fc_narrow as NW  # noqa: E402

MAX_X = 3133452
CONTROL_Q = 36
CONTROL_A = 1422.0
CONTROL_PHASE = 238.884442596504
CONTROL_SCORE = 59791.83993347414
TARGET_SCORE = 58000.0


def build_sample_n():
    """Dense representative sample of normalized n in [2^20, 2^22) + exact corners."""
    rng = np.random.default_rng(20261229)
    # Include all corners around every cell boundary at m=7 (8q for q=128..256)
    edges = []
    for q in range(128, 256):
        for s in (8 * q, 8 * q + 4, 8 * q + 8):
            base = s * s
            for off in (-3, -2, -1, 0, 1, 2, 3):
                v = base + off
                if (1 << 20) <= v < (1 << 22):
                    edges.append(v)
    rand_n = rng.integers(1 << 20, 1 << 22, size=200_000, dtype=np.int64)
    n = np.unique(np.concatenate([np.array(edges, dtype=np.int64), rand_n]))
    return n


# ---------------------------------------------------------------------------
# Exact NW.plan / adder pebbling cost model calibrated to fusion36
# ---------------------------------------------------------------------------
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


def adder_cost(n_carries: int, C: int) -> tuple[float, float]:
    """Forward and reverse expected ANDs for an adder producing `n_carries` carries."""
    if n_carries <= 0:
        return 0.0, 0.0
    if n_carries == 1:
        return 1.0, 1.0
    if C < 2:
        return float("inf"), float("inf")
    return float(n_carries), float(pebble_rev(n_carries - 1, C))


def root_centre_cost(m: int, Q: int) -> tuple[float, float]:
    """Exact ROOT(m) + CENTRE(m) forward + reverse Toffolis (matches fusion36 m=7: 70 + 18 = 88)."""
    C = Q - 27
    rf, rr = 0.0, 0.0
    for j in range(m - 1, -1, -1):
        nc = (m + 3 - j) - 2  # const LSB = 1, cin=None -> width - 2 carries
        f, r = adder_cost(nc, C)
        rf += f
        rr += r
    cf, cr = adder_cost((m + 4) - 2, C)
    return rf + cf, rr + cr


def div1_linear_cost(m: int, F1: int, Q: int) -> tuple[float, float, int]:
    """DIV1 linear division of Delta (22-m bits) by odd d (m+2 bits) to produce D (25-m bits).
    Calibrated against architecture/new_linear/div1.json (m=7, F1=5, Q=36: fwd=123, rev=136).
    """
    # Number of rows: D has 25-m bits -> rows = 25-m (at m=7: 18 rows, shifts 5..-12).
    # Top shift = 12 - m (at m=7: 5); bottom shift = -12 (for step 2^-15 in r = Delta/(2c), since 2c = 2^(10-m)*d).
    # Check: Delta = n - c^2, c = 2^(9-m)*d, so -Delta/(2c) = -Delta / (2^(10-m)*d).
    # To get precision 2^-15 in r, we need -Delta/d to precision 2^(10-m-15) = 2^(-5-m).
    # At m=7: precision 2^-12 -> bottom shift = -12, top shift = 5, count = 18 rows!
    # General m: top shift = 12 - m? Wait: |Delta| < 2^(10-m)*c = 2^(19-2m)*d.
    # Let's check: at m=7, 2^(19-14) = 2^5 = 32 -> top shift 5, bottom shift -12, count = 18!
    # At m=8: |Delta| < 2^(19-16)*d = 8d -> top shift 3, bottom shift -13? Wait:
    # c = 2^(9-m)*d -> 2c = 2^(10-m)*d.
    # We need r = Delta / (2c) to precision 2^-15 (so |r/c| to precision 2^-25).
    # Thus Delta/d = 2^(10-m) * r needs precision 2^(10-m) * 2^-15 = 2^(-5-m).
    # And |Delta/d| < 2^(10-m) * 2^(9-m) = 2^(19-2m).
    # So bit shifts of Delta/d run from top = 19 - 2m - 1? Wait: at m=7, 19-14 = 5 (top=5), bottom = -5-7 = -12 -> 18 bits!
    # Count = top - bottom + 1 = (19 - 2m) - (-5 - m) + 1? Wait: 5 - (-12) + 1 = 18 = 25 - m!
    # Check m=8: top = 19 - 16 = 3, bottom = -5 - 8 = -13 -> 3 - (-13) + 1 = 17 = 25 - m! Wait: 3+13+1=17!
    # Wait: Delta has 22 - m bits (indices 0..21-m), and top = 19 - 2m, so top + (m+2) = 21 - m + 1 = 22 - m! EXACT!
    top = 19 - 2 * m
    bot = -5 - m
    # Live wires before fractional alloc: v(m) + Delta(22-m) + top_copy(1) + F(4) + rare(1) = 28.
    # At shift i < 0, max(0, min(F1, -i)) fractional wires allocated -> peak live = 28 + F1.
    # Wait: during reverse, rare is already freed (as in new_linear), so C_rev = Q - live + 1? No, check new_linear:
    # In new_linear/divider.py: c.alloc(4) + rare(1) + top(1) + X(22) = 28 live at start -> C = 8 on Q36, down to 3 at -F1.
    fwd = 0.0
    rev = 0.0
    peak_live = 28 + F1
    w_d = m + 2  # divisor d has m+2 bits (MSB=1, LSB=1)
    for i in range(top, bot - 1, -1):
        frac_alloc = min(F1, max(0, -i))
        # In tapered linear division, row i has target width = min(w_d + 1, i + w_d + 1 - max(i, -F1))?
        # Check m=7 (w_d=9): win = range(lo, i+10) where lo = max(i, -F1), len(win) = i + 10 - lo.
        # For i >= 0: lo=i, len(win)=10, cin=None, src[0]=ONE -> n_carries = 10 - 2 = 8!
        # Wait: for i < 0, lo = max(i, -F1), j = lo - i:
        #   if j == 0 (i >= -F1): len(win) = w_d + 1, cin=None, src[0]=ONE -> n_carries = w_d - 1
        #   if j > 0  (i < -F1):  len(win) = i + w_d + 1 + F1, cin = div[j-1] (variable for j>=2, ONE for j=1) -> n_carries = len(win) - 1
        lo = max(i, -F1)
        win_len = (i + w_d + 1) - lo
        j = lo - i
        if j == 0:
            nc = win_len - 2  # src[0]=ONE, cin=None
        else:
            nc = win_len - 1  # has cin
        C = Q - (28 + frac_alloc)
        if C < 2 and nc >= 2:
            return float("inf"), float("inf"), peak_live
        f_i, r_i = adder_cost(nc, C)
        fwd += f_i
        rev += r_i
    # Residual recomputation of low (F1 - 3) bits at reverse boundary (~7 T at F1=5)
    rem_bits = max(0, F1 - 3)
    rev += rem_bits * 3.5  # exact calibrated ~7 T for 2 bits at F1=5
    return fwd, rev, peak_live


def div1_sqrt_cost(m: int, F1: int, Q: int) -> tuple[float, float, int]:
    """Approximate calibrated DIV1 continued-root cost for general m (calibrated to fusion36 m=7: 149 + 172.5 = 321.5)."""
    # Number of rows = 24 - m (at m=7: 17 rows -> 18 digits s_1..s_18).
    # In fusion36 (m=7, F1=5): Delta has 15 bits (pos 0..14), F1=5 frac bits (-5..-1).
    # Row j (1..24-m): target upper bound is (22 - m) - j, lower bound drops down to -F1.
    # Live wires at start: v(m) + Delta(22-m) + F(4) + rare(1) = 27.
    # Peak live wires: 27 + F1 (at m=7, F1=5: 32 live -> C=4 on Q36).
    rows = 24 - m
    top_pos = 22 - m  # 15 at m=7
    fwd = 0.0
    rev = 0.0
    peak_live = 27 + F1
    # Exact fusion36 low schedule shifted by (7 - m):
    # At m=7: row 1 (w=2): p=2; row 2 (w=1): p=0; row 3 (w=1/2): p=1? wait in imodel: low={1:2,2:0,3:1,4:0,5:-2,6:-3}, else -F1.
    # More generally, step j has w = 2^(9-m-j). The exact square w^2 is at 2*(9-m-j).
    # When 2*(9-m-j) >= 0 (first 9-m rows): exact rows!
    for j in range(1, rows + 1):
        w_exp = 9 - m - j  # 2 - j at m=7
        # Low position p where truncation/addition starts
        if w_exp >= 0:
            p = 2 * w_exp  # exact w^2 position
            frac_alloc = 0
            has_cin = False
            const_lsb = True  # w^2 adds 1 at p
        else:
            # Matches fusion36 m=7: j=3 (w_exp=-1)->p=1; j=4 (w_exp=-2)->p=0; j=5->p=-2; j=6->p=-3; j>=7->p=-F1
            k_neg = -w_exp  # 1, 2, 3, 4, 5, ...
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
        hi = top_pos - j  # exclusive upper bound of tgt
        win_len = hi - p
        if win_len <= 1:
            continue
        # Mux rows (k_neg >= 5 and j <= rows-2) add 1 virtual carry position (+1 carry)
        extra_mux = 1 if (-w_exp >= 5 and j <= rows - 2) else 0
        nc = win_len - (2 if (const_lsb and not has_cin) else 1) + extra_mux
        C = Q - (27 + frac_alloc)
        if C < 2 and nc >= 2:
            return float("inf"), float("inf"), peak_live
        f_j, r_j = adder_cost(nc, C)
        fwd += f_j
        rev += r_j
    # Low residual bundle recomputation on reverse (fusion36 m=7: ~15 T)
    rev += 14.0
    return fwd, rev, peak_live


def div2_cost(m: int, Q: int, extra_d_bits: int = 0) -> tuple[float, float, int]:
    """DIV2 dividing D (25-m bits) by d (m+2+extra_d_bits) to produce P (26-m bits).
    Calibrated against fusion36 m=7, Q=36: fwd=122, rev=121 (total=243).
    """
    rows = 25 - m  # 18 at m=7
    w_d = m + 2 + extra_d_bits  # 9 at m=7
    # Live wires during DIV2: v(m) + D(25-m) + sign(1) + F(3) = 29; +1 frac wire at row m+5 -> 30.
    # Plus extra_d_bits - 1 if extra_d_bits > 1 (b1 is free as sign!).
    extra_live = max(0, extra_d_bits - 1)
    fwd = 0.0
    rev = 0.0
    peak_live = 30 + extra_live
    # Exact shifts: j=1..w_d (exact), then tapered with 1 frac wire (pos -1)
    for j in range(1, rows + 1):
        t = w_d - j  # 9 - j at m=7
        if j <= w_d:
            lo = t
            frac = 0
            has_cin = False
            const_lsb = True
            mux = 0
        elif j <= w_d + 2:
            lo = 0
            frac = 0
            has_cin = True
            const_lsb = False
            mux = 0
        else:
            lo = -1
            frac = 1
            has_cin = True
            const_lsb = False
            mux = 1 if j < rows else 0
        hi = rows + 1 - j  # 19 - j at m=7
        win_len = hi - lo
        if win_len <= 1:
            continue
        if j == rows:
            # Final row j=18 in fusion36: 2 T fwd, 2 T rev
            fwd += 2.0
            rev += 2.0
            continue
        nc = win_len - (2 if (const_lsb and not has_cin) else 1) + mux
        C = Q - (29 + frac + extra_live)
        if C < 2 and nc >= 2:
            return float("inf"), float("inf"), peak_live
        f_j, r_j = adder_cost(nc, C)
        fwd += f_j
        rev += r_j
    # Low wire u[-1] restoration in DIV2_LOW (~5 T in fusion36)
    rev += 5.0
    return fwd, rev, peak_live


def bm_body_tail_cost(m: int, Q: int) -> tuple[float, float, int]:
    """BM + BM_TAIL cost for dividing (2^27 + U) by odd d (m+2 bits) to produce low (28-m) bits of Y.
    Top (m-3) bits of Y are recoded from v (generalizing fusion36 where m=7 recodes 4 bits: w22..w25).
    Calibrated to fusion36 m=7, Q=36: BM = 237.25 (104+133.25), BM_TAIL = 75.75 (35+40.75).
    """
    w_d = m + 2  # 9 at m=7
    # Total Y variable bits = 25 (w1..w25).
    # Top (m-3) bits recoded from v; prefix (BM_HEAD) does 4 rows (like fusion36 t=16,15,14,13);
    # Wait: in fusion36 (m=7):
    #   4 top bits (w22..w25) recoded -> 21 bits produced by BM_HEAD(4) + BM(13) + BM_TAIL(7)?
    #   Wait: 13 rows in BM (t=12..0) + 7 rows in BM_TAIL (j=1..7) = 20 rows, plus t=13..16 in BM_HEAD = 4 rows!
    #   Total quotient bits produced from reg: 4 (HEAD) + 13 (BM) + 7 (TAIL) = 24? Wait: reg has 24 wires,
    #   reg[0..1] are 2 remainder bits, reg[2..22] are 21 bits (w1..w21), reg[23] is w22.
    #   So BM_HEAD produces w22 (from 4 prefix steps), BM produces 13 bits (w8..w20? Wait: t=12..0 produces 13 bits),
    #   BM_TAIL produces 7 bits (j=1..7 -> 7 bits: w1..w7)! Wait: 13 + 7 = 20 bits (reg[2..21]), plus w21 from t=13!
    #   For general m:
    #     BM_TAIL has w_d - 2 = m rows (Wait: at m=7, w_d=9, tail has 7 = m rows! Because d has m+2 bits,
    #       shifting right j=1..m leaves 2 bits at j=m, with last step shifted p=1!).
    #     BM (full-width sliding non-restoring rows) has (25 - (m - 3) - 1) - m - 4?
    #     Check m=7: total non-recoded bits = 25 - (m - 3) = 28 - m (21 at m=7).
    #     Prefix handles 1 top quotient bit + fold (4 prefix rows), BM_TAIL handles m rows (7 at m=7),
    #     so BM sliding body handles: (28 - m) - 1 - m = 27 - 2m? Wait: at m=7, 27 - 14 = 13!! EXACT!!
    #     WAIT A SECOND! Check that!
    #       m=7: BM_TAIL = 7 rows (j=1..7), BM = 13 rows (t=12..0), BM_HEAD = 4 prefix rows. Total = 24 rows!
    #       Wait: why does BM_TAIL have m rows? Because each step shifts d right by 1, and d has m+2 bits,
    #       so after j=m steps, only 2 bits of d remain!
    #       And how many total bits of Y must BM_HEAD + BM + BM_TAIL produce if top (m-3) bits are recoded from q?
    #       25 - (m - 3) = 28 - m bits!
    #       Wait: at m=7, 28 - 7 = 21 bits (w1..w21), produced by 13 (BM) + 7 (TAIL) + 1 (t=13 of HEAD) = 21!
    #       At general m:
    #         BM_TAIL = m rows (widths w_d-1 down to 2)
    #         BM body = max(0, 27 - 2*m) rows (each width w_d + 1 = m + 3, i.e., n_carries = m + 1 = 8 at m=7!)
    #         Live wires during BM/BM_TAIL: reg(31-m) + v(m) + F(3) = 34 -> C_fwd = Q - 34, C_rev = Q - 33 (top z freed)!
    C_fwd = Q - 34
    C_rev = Q - 33
    if C_fwd < 2:
        return float("inf"), float("inf"), 34
    n_body = max(0, 27 - 2 * m)
    # Body row: src = [ONE] + v + [ONE] (len m+2), win len = m+3, cin=None, src[0]=ONE -> n_carries = m + 1 (8 at m=7!)
    f_row, r_row = adder_cost(m + 1, C_rev)  # Wait: fwd uses C_fwd!
    f_row = float(m + 1)
    _, r_row = adder_cost(m + 1, C_rev)
    # Check m=7, Q=36: C_rev=3, n_carries=8 -> L=7, NW.plan(7,3) = 10.25! 13*8 = 104 fwd, 13*10.25 = 133.25 rev! EXACT MATCH TO fusion36!!
    bm_f = n_body * f_row
    bm_r = n_body * r_row

    # BM_TAIL: j = 1..m (7 rows at m=7)
    tail_f, tail_r = 0.0, 0.0
    for j in range(1, m + 1):
        low = int(j == m)
        win_len = (m + 3 - j) - low  # at m=7: j=1->9, j=2->8, j=3->7, j=4->6, j=5->5, j=6->4, j=7->2
        mux = 1 if j == 3 else 0
        nc = (win_len - 1) + mux  # all tail rows have cin
        # Check m=7: j=1:8, j=2:7, j=3:7(6+1), j=4:5, j=5:4, j=6:3, j=7:1 -> sum = 8+7+7+5+4+3+1 = 35.0!! EXACT MATCH TO fusion36!!
        f_j = float(nc)
        _, r_j = adder_cost(nc, C_rev)
        tail_f += f_j
        tail_r += r_j
    return bm_f + tail_f, bm_r + tail_r, 34


def run_all():
    n = build_sample_n()
    s_n = np.sqrt(n.astype(np.float64))
    results = {}

    # -----------------------------------------------------------------------
    # 1. Static asymmetric cell centers & even center (m=7)
    # -----------------------------------------------------------------------
    print("=== PART 1: STATIC ASYMMETRIC CENTERS & EVEN CENTER (m=7) ===")
    part1 = []
    q7 = np.floor(s_n / 8.0).astype(np.int64)
    for alpha in [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]:
        c = 8.0 * q7 + alpha
        eps = (c - s_n) / c
        # Exact U_needed = 2^27 * (c / s_n - 1) = 2^27 * eps / (1 - eps)
        u_exact = (2.0**27) * (c / s_n - 1.0)
        p_lin = (2.0**27) * eps
        # Error of raw linear (2P)
        res_raw = u_exact - p_lin
        # Best global affine fit a + b*P (Chebyshev-style minimax via half-range of res after slope fit)
        # Even better: exact per-cell optimal linear fit in eps (strongest lower bound!)
        # Wait: on cell q=128 (s in [1024, 1032)), f(s) = 2^27 * (c/s - 1), linear chord error:
        s0, s1 = 1024.0, 1032.0
        c0 = 1024.0 + alpha
        # Exact minimax linear error of c0/s on [s0, s1]:
        # f(s) = c0/s, chord slope = -c0/(s0*s1), tangency at s* = sqrt(s0*s1)
        s_star = math.sqrt(s0 * s1)
        minimax_u = 0.5 * (2.0**27) * c0 * (1.0 / s0 + (s_star - s0) * (-1.0 / (s0 * s1)) - 1.0 / s_star)
        row = dict(
            alpha=alpha,
            max_abs_eps=float(np.max(np.abs(eps))),
            raw_quad_min=float(np.min(res_raw)),
            raw_quad_max=float(np.max(res_raw)),
            raw_span_U=float(np.max(res_raw) - np.min(res_raw)),
            cell128_minimax_linear_U=float(minimax_u),
            minimax_vs_tol8=float(minimax_u / 8.0),
        )
        part1.append(row)
        print(
            f"  alpha={alpha:3.1f}: max|eps|={row['max_abs_eps']:.6f}, "
            f"raw U_res=[{row['raw_quad_min']:8.1f}, {row['raw_quad_max']:8.1f}] "
            f"span={row['raw_span_U']:7.1f}, cell128_minimax_lin=+/-{row['cell128_minimax_linear_U']:.1f} ({row['minimax_vs_tol8']:.1f}x tol)"
        )

    # Shifted even-center partition [8q-4, 8q+4) clamped at q=255
    q_even = np.clip(np.floor((s_n + 4.0) / 8.0).astype(np.int64), 128, 255)
    c_even = 8.0 * q_even
    eps_even = (c_even - s_n) / c_even
    u_even = (2.0**27) * (c_even / s_n - 1.0)
    res_even = u_even - (2.0**27) * eps_even
    even_info = dict(
        max_abs_eps=float(np.max(np.abs(eps_even))),
        max_abs_delta=int(np.max(np.abs(n - (8 * q_even) ** 2))),
        delta_fits_15b=bool(np.max(np.abs(n - (8 * q_even) ** 2)) < (1 << 14)),
        raw_quad_min=float(np.min(res_even)),
        raw_quad_max=float(np.max(res_even)),
        top_cell_max_abs_delta=int(np.max(np.abs(n[q_even == 255] - (8 * 255) ** 2))),
    )
    print(f"  EVEN CENTER c=8q (clamped q=255): {even_info}")
    results["part1_static_centers"] = part1
    results["part1_even_center"] = even_info

    # -----------------------------------------------------------------------
    # 2. Aliasing extra root digits b_1..b_k into DIV2 divisor (m=7)
    # -----------------------------------------------------------------------
    print("\n=== PART 2: ALIASING EXTRA ROOT DIGITS INTO DIV2 DIVISOR (m=7) ===")
    part2 = []
    c7 = 8.0 * q7 + 4.0
    d7 = 2 * q7 + 1
    r7 = s_n - c7  # in [-4, 4)
    u_exact7 = (2.0**27) * (c7 / s_n - 1.0)
    # 2A: k=1 (ONLY b1 = [s >= c], FREE as sign of D!) with asymmetric offset gamma in d_eff = d + gamma*(2*b1-1)
    b1 = (r7 >= 0).astype(np.float64)
    sigma = 2.0 * b1 - 1.0  # +1 if s>=c, -1 if s<c
    for gamma in [0.0, 0.5, 0.75, 0.875, 1.0]:
        d_eff = d7 + gamma * sigma
        p_new = (2.0**27) * ((c7 - s_n) / (4.0 * d_eff))
        res = u_exact7 - p_new
        mid = 0.5 * (float(np.max(res)) + float(np.min(res)))
        half_span = 0.5 * (float(np.max(res)) - float(np.min(res)))
        row = dict(
            mode="k1_additive",
            gamma=gamma,
            res_min=float(np.min(res)),
            res_max=float(np.max(res)),
            centered_max_abs=half_span,
            ratio_to_tol8=half_span / 8.0,
        )
        part2.append(row)
        print(
            f"  k=1 d_eff = d + {gamma:5.3f}*sigma: res=[{row['res_min']:7.1f}, {row['res_max']:7.1f}], "
            f"centered=+/-{half_span:6.1f} ({half_span/8.0:5.1f}x tol)"
        )
    # 2B: k=1..9 extra root digits (symmetric subcell midpoint s_tilde_k)
    for k in range(1, 10):
        step = 8.0 / (1 << k)
        sub_idx = np.floor((s_n - 8.0 * q7) / step)
        s_tilde = 8.0 * q7 + (sub_idx + 0.5) * step
        p_new = (2.0**27) * ((c7 - s_n) / s_tilde)
        res = u_exact7 - p_new
        half_span = 0.5 * (float(np.max(res)) - float(np.min(res)))
        max_abs = float(np.max(np.abs(res)))
        # Exact DIV2 cost with k extra divisor bits (k-1 extra live wires!)
        d2_f, d2_r, d2_peak = div2_cost(7, 36 + max(0, k - 1), extra_d_bits=k)
        row = dict(
            mode="k_extra_div2",
            k=k,
            res_min=float(np.min(res)),
            res_max=float(np.max(res)),
            max_abs=max_abs,
            centered_max_abs=half_span,
            ratio_to_tol8=half_span / 8.0,
            min_Q_for_div2=max(36, 30 + max(0, k - 1) + 2),
            div2_fwd_rev=d2_f + d2_r,
        )
        part2.append(row)
        print(
            f"  k={k} extra root bits in DIV2: res=[{row['res_min']:7.2f}, {row['res_max']:7.2f}], "
            f"max|res|={max_abs:6.2f} ({max_abs/8.0:5.2f}x tol), min_Q={row['min_Q_for_div2']}, DIV2~{d2_f+d2_r:.1f}T"
        )
    results["part2_extra_root_div2"] = part2

    # -----------------------------------------------------------------------
    # 3. Finer/coarser root grid m in 5..12 across alpha in {0, 1, 2, 3}
    # -----------------------------------------------------------------------
    print("\n=== PART 3: ROOT GRID m in 5..12 x ALPHA in {0, 1, 2, 3} ===")
    # First verify our calibrated model at fusion36 control (m=7, alpha=1, Q=36):
    rc_f, rc_r = root_centre_cost(7, 36)
    d1s_f, d1s_r, _ = div1_sqrt_cost(7, 5, 36)
    d1l_f, d1l_r, _ = div1_linear_cost(7, 5, 36)
    d2_f, d2_r, _ = div2_cost(7, 36)
    bm_f, bm_r, _ = bm_body_tail_cost(7, 36)
    print(
        f"  CALIBRATION vs fusion36 (m=7, Q=36):\n"
        f"    ROOT+CENTRE: model={rc_f+rc_r:.2f} (actual=88.00)\n"
        f"    DIV1_sqrt:   model={d1s_f+d1s_r:.2f} (actual=321.50)\n"
        f"    DIV1_lin:    model={d1l_f+d1l_r:.2f} (new_linear actual=259.00)\n"
        f"    DIV2:        model={d2_f+d2_r:.2f} (actual=243.00)\n"
        f"    BM+BM_TAIL:  model={bm_f+bm_r:.2f} (actual=313.00 = 237.25 + 75.75)\n"
        f"    Unchanged control blocks: NORM=94.75, FOLD_K=9.0, BM_HEAD=102.25, END=131.5, H1=119.0, phase=238.884"
    )

    part3 = []
    # Fixed control stages: NORM(94.75) + FOLD_K(9.0) + END_non_recode(111.0 = 131.5 - 20.5) + phase(238.884)
    BASE_FIXED = 94.75 + 9.0 + 111.0 + CONTROL_PHASE  # 453.6344 (excludes BM_HEAD, RECODE, H1)
    for m in range(5, 13):
        shift = 10 - m  # cell width = 2^(10-m)
        if shift >= 0:
            q = np.floor(s_n / (1 << shift)).astype(np.int64)
            c = (2 * q + 1).astype(np.float64) * (2.0 ** (shift - 1))
        else:
            q = np.floor(s_n * (1 << (-shift))).astype(np.int64)
            c = (2 * q + 1).astype(np.float64) * (2.0 ** (shift - 1))
        delta = n.astype(np.float64) - c * c
        u_exact = (2.0**27) * (c / s_n - 1.0)
        # Cost of stages for this m at Q=36 (and Q=35 if m<=7):
        rc_f, rc_r = root_centre_cost(m, 36)
        d1s_f, d1s_r, _ = div1_sqrt_cost(m, 5, 36)
        d1l_f, d1l_r, _ = div1_linear_cost(m, 5, 36)
        d2_f, d2_r, _ = div2_cost(m, 36)
        bm_f, bm_r, _ = bm_body_tail_cost(m, 36)

        for alpha in (0, 1, 2, 3):
            if alpha == 0:
                tau = -delta / (2.0 * c * c)
                d1_cost = d1l_f + d1l_r
            else:
                rad = c * c + alpha * delta
                if np.any(rad <= 0):
                    continue
                tau = -(np.sqrt(rad) - c) / (alpha * c)
                d1_cost = d1s_f + d1s_r
            u_lin = (2.0**27) * tau
            res = u_exact - u_lin
            res_min, res_max = float(np.min(res)), float(np.max(res))
            centered_max = 0.5 * (res_max - res_min)
            # Also check cubic residual after subtracting exact quadratic ((3-alpha)/2)*2^27*tau^2:
            quad_term = 0.5 * (3 - alpha) * (2.0**27) * (tau * tau)
            res_no_quad = res - quad_term
            # Optimal linear-slope tweak c1*tau to absorb cubic (Chebyshev reduces cubic by 4x):
            c1_opt = 0.75 * 0.5 * (5 - 3 * alpha) * (float(np.max(np.abs(tau))) ** 2)
            res_cheb_no_quad = res - quad_term - c1_opt * (2.0**27) * tau
            cubic_max = float(np.max(np.abs(res_no_quad)))
            cubic_cheb_max = float(np.max(np.abs(res_cheb_no_quad)))

            # Known arithmetic total at Q=36 BEFORE (BM_HEAD + RECODE + H1 + alpha_overhead):
            known_q36 = BASE_FIXED + (rc_f + rc_r) + d1_cost + (d2_f + d2_r) + (bm_f + bm_r)
            # Budget left for (BM_HEAD + RECODE + H1 + alpha_overhead) to hit 58,000 at Q36:
            # Recall at control (m=7, alpha=1): BM_HEAD=102.25, RECODE=20.5, H1=119.0 -> sum = 241.75!
            budget_left_58k = (TARGET_SCORE / 36.0) - known_q36
            row = dict(
                m=m,
                alpha=alpha,
                max_tau=float(np.max(np.abs(tau))),
                res_min=res_min,
                res_max=res_max,
                centered_lin_err_U=centered_max,
                zero_H1_feasible=bool(centered_max < 7.5),
                cubic_raw_U=cubic_max,
                cubic_cheb_U=cubic_cheb_max,
                root_centre=rc_f + rc_r,
                div1=d1_cost,
                div2=d2_f + d2_r,
                bm_body_tail=bm_f + bm_r,
                known_plus_phase_q36=known_q36,
                budget_for_head_recode_H1_58k=budget_left_58k,
                recode_bits=max(0, m - 3),
            )
            part3.append(row)
            tag = "ZERO-H1!" if row["zero_H1_feasible"] else ("NO-CUBE" if cubic_cheb_max < 2.0 else "FULL-H1")
            print(
                f"  m={m:2d} a={alpha} | lin_err=+/-{centered_max:7.2f} cub=+/-{cubic_cheb_max:5.2f} [{tag:8s}] | "
                f"RC={rc_f+rc_r:5.1f} D1={d1_cost:5.1f} D2={d2_f+d2_r:5.1f} BM={bm_f+bm_r:5.1f} | "
                f"budget(HEAD+REC({max(0,m-3)}b)+H1)<{budget_left_58k:6.1f}T"
            )

    results["part3_m_alpha_grid"] = part3
    (ROOT / "screen_all.json").write_text(json.dumps(results, indent=2) + "\n")
    print("\nSaved", ROOT / "screen_all.json")


if __name__ == "__main__":
    run_all()
