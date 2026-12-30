# SPDX-License-Identifier: Apache-2.0
"""Quantitative architectural screen for InvSqrt < 58,000 at Q34/Q35/Q36.

Evaluates:
1. Exact live-wire profile across every stage for m in {7, 6, 5}.
2. alpha=1 (continued-root DIV1 + folded HO) across (m, F1, F2, Q).
3. alpha=0 (linear odd-divisor DIV1 + difference-of-squares (5x/4)^2 - (x/4)^2 HO)
   across (m, F1, F2, Q).
4. Calibration against actual fusion36 (Q=36, A=1422.0, phase=238.8844, score=59791.84).
5. Selective radix-4 check at low clean-wire counts C in {2, 3, 4}.
"""
from __future__ import annotations

import functools
import json
import sys
from pathlib import Path

FUSION36_DIR = Path(__file__).resolve().parents[1] / "chair" / "fusion36"
sys.path.insert(0, str(FUSION36_DIR / "vendor"))
import invsqrt_fc_narrow as NW


@functools.lru_cache(maxsize=None)
def _dp_advance(n: int, c: int) -> float:
    if n <= 0:
        return 0.0
    if n <= c:
        return float(n)
    if c < 2:
        return float("inf")
    return min(
        _dp_advance(k, c) + _dp_advance(n - k, c - 1) + 0.5 * _dp_replay(k - 1, c - 1)
        for k in range(1, n)
    )


@functools.lru_cache(maxsize=None)
def _dp_replay(n: int, c: int) -> float:
    if n <= 0:
        return 0.0
    if n <= c:
        return float(n)
    if c < 2:
        return float("inf")
    return min(
        _dp_advance(k, c) + _dp_replay(n - k, c - 1) + 0.5 * _dp_replay(k - 1, c)
        for k in range(1, n)
    )


@functools.lru_cache(maxsize=None)
def _dp_total(L: int, c: int) -> float:
    if L <= 0:
        return 1.0
    if L <= c:
        return float(L + 1)
    if c < 2:
        return float("inf")
    best = float("inf")
    for k in range(1, L + 1):
        if k == L:
            cost = _dp_advance(L, c) + 1.0 + 0.5 * _dp_replay(L - 1, c)
        else:
            cost = _dp_advance(k, c) + _dp_total(L - k, c - 1) + 0.5 * _dp_replay(k - 1, c)
        if cost < best:
            best = cost
    return best


@functools.lru_cache(maxsize=None)
def pebble_rev(L: int, C: int) -> float:
    """Minimum expected ANDs for L internal carries + 1 top carry with C clean wires."""
    if L <= 0:
        return 1.0
    if C < 2:
        return float("inf")
    _, nw_c = NW.plan(L, C)
    if nw_c < float("inf"):
        return float(nw_c)
    return float(_dp_total(L, C))


def adder_pair(width: int, C: int, has_cin: bool = False) -> tuple[float, float]:
    """(forward_ANDs, reverse_expected_ANDs) for an in-place adder on `width` target bits.
    Notice NW.fwd requires >= 2 clean wires (prev carry + next carry) whenever n_carries >= 2!
    """
    n_carries = width - 1 if has_cin else width - 2
    if n_carries <= 0:
        return 0.0, 0.0
    if n_carries == 1:
        return 1.0, 1.0
    if C < 2:
        return float("inf"), float("inf")
    return float(n_carries), float(pebble_rev(n_carries - 1, C))


def root_centre_cost(m: int, Q: int) -> tuple[float, float, int]:
    """Exact ROOT + CENTRE forward+reverse cost (from vendor/root.py)."""
    # Live wires during ROOT/CENTRE: X(22) + F(4) + cp(1) = 27. Clean = Q - 27.
    C = Q - 27
    rf, rr = 0.0, 0.0
    # st_root: j = m-1 down to 0, tgt len = m + 3 - j (wait: range(2*j, j+m+3) has len m+3-j)
    # Wait: check fusion36 m=7: ROOT fwd = 35.0, rev = 35.0; CENTRE fwd = 9.0, rev = 9.0!
    # At j = m-1: tgt len = 4, src=[ONE, None, ONE] -> 2 carries (first carry is alias of b0, so 1? Let's check!)
    # Actually root.py uses standard Cuccaro/adder (A.add), width = m+3-j, carries = width - 2?
    # Check sum_{j=0}^{m-1} (m + 3 - j - 2) = sum_{k=2}^{m+1} k = (m+1)(m+2)/2 - 1:
    # m=7: 8*9/2 - 1 = 35! EXACT!!
    # And CENTRE: tgt = X[2*(9-m) : 22-m], len = 22 - m - 18 + 2m = m + 4, carries = m + 2:
    # m=7: 7 + 2 = 9! EXACT!!
    for j in range(m - 1, -1, -1):
        w = m + 3 - j
        f, r = adder_pair(w, C, has_cin=False)
        rf += f
        rr += r
    cf, cr = adder_pair(m + 4, C, has_cin=False)
    return rf + cf, rr + cr, 27 + min(m + 2, C)


def eval_alpha1(m: int, F1: int, F2: int, Q: int, norm_rev_pen: float = 0.0) -> dict:
    """Calibrated alpha=1 (continued-root DIV1 + folded HO) budget."""
    d_bits = m + 2
    # 1. NORM (fusion36: 52.0 fwd + 42.75 rev = 94.75 at Q36; add measured/projected Q-penalty)
    norm_f, norm_r = 52.0, 42.75 + norm_rev_pen
    norm_live = 34 if Q <= 34 else (35 if Q == 35 else 36)

    # 2. ROOT + CENTRE
    rc_f, rc_r, rc_peak = root_centre_cost(m, Q)

    # 3. DIV1: (24 - m) rows (m=7->17, m=6->18, m=5->19), fractional bits F1
    # Live wires at step j: F(4) + v(m) + delta(22-m) + frac = 26 + frac.
    rows1 = 24 - m
    d1_f, d1_r = 0.0, 0.0
    d1_min_C = 99
    for j in range(1, rows1 + 1):
        top = 21 - m - j
        # Exact low bit before truncation: w_j^2 = 2^(2*(9-m-j))
        # In key13 m=7: j=1->2, j=2->0, j=3->1, j=4->0, j=5->-2, j=6->-3, j>=7->-F1
        # General m: exact lowest nonzero bit of T_j:
        #   j=1: 2*(9-m-1) = 16-2m (m=7->2, m=6->4, m=5->6)
        #   j=2: 2*(9-m-2) = 14-2m (m=7->0, m=6->2, m=5->4)
        #   j>=3: b_{j-1} is at pos (9-m) - (j-1) - j = 10-m-2j? Wait: at m=7: j=3->1 (6-3-2=1), j=4->0 (6-4-2? no 2*(2-4)=-4, dropped!)
        #   Exact from imodel.py: low[j] = max(-F1, 2*(9-m-j)) except j=3,4,5,6 where key13 drops low square tail:
        #   Let's align by shift delta_m = 7 - m:
        #   In m=7: rows 1..17 have (top - low) widths; at general m, steps j_shift = j - (7 - m):
        #   Actually for j <= 2 + (7-m), 2*(9-m-j) >= 0 (no fractional wires yet!).
        #   For general m, bit position of s_i is (13-m-j-i). Wait: at m=7, 6-i-j = (13-7)-i-j!
        #   At j, the lowest digit of 2 B_j w_j is b_{j-1} at pos (13-m)-j-(j-1) = 14-m-2j,
        #   and w_j^2 is at 2*(9-m-j) = 18-2m-2j.
        #   Wait: at m=7: 14-7-2j = 7-2j -> j=3: 1, j=4: -1 (key13 used 0!), j=5: -3 (key13 used -2!), j=6: -5 (key13 used -3!).
        #   In general, truncating square tail starts when 18-2m-2j < 0, and hits -F1 when 14-m-2j <= -F1:
        sq_low = 18 - 2 * m - 2 * j
        lin_low = 14 - m - 2 * j
        if j <= 2 + (7 - m) and sq_low >= 0:
            low = sq_low
            trunc = False
        else:
            # Drop square tail once < 0, follow linear digit tail down to -F1
            low = max(-F1, lin_low + 1) if lin_low < 0 else max(-F1, lin_low)
            trunc = True
        w = top - low + 1
        frac = max(0, -low)
        C = Q - (26 + frac)
        d1_min_C = min(d1_min_C, C)
        # Adaptive carry-in (1 virtual bit) once we hit -F1, except last 2 rows (fusion36 j=16,17)
        virt = 1 if (low == -F1 and j <= rows1 - 2) else 0
        f, r = adder_pair(w + virt, C, has_cin=trunc)
        d1_f += f
        d1_r += r
    # Note: in fusion36 (m=7, F1=5, Q=36), raw model gives ~335.5 vs actual 321.5 (-14 T from mid-adder freeing + affine rewrites)
    d1_tot = d1_f + d1_r

    # 4. FOLD_K: 9.0 T (fusion36) or 10.0 T (key13 without c.rare wire in DIV1)
    fold_k = 10.0

    # 5. DIV2: rows2 = 25 - m (m=7->18, m=6->19, m=5->20), F2 fractional bits
    # D has D_bits = rows1 + 1 = 25 - m bits. Live = F(3) + v(m) + D(25-m) + sign(1) + frac = 29 + frac.
    rows2 = 25 - m
    D_bits = 25 - m
    top_sh = D_bits - d_bits  # m=7: 18-9=9; m=6: 19-8=11? Wait: D is 18b, d is 9b, top shift = 18-9-1=8 (9-j for j=1 -> 8)!
    # Check imodel.py: j=1..9 has p = 9 - j (j=1 -> p=8, j=9 -> p=0).
    # General: D_bits - d_bits = (25-m) - (m+2) = 23 - 2m. For m=7: 23-14 = 9 -> p = (23-2m) - j!
    p_base = 23 - 2 * m
    d2_f, d2_r = 0.0, 0.0
    d2_min_C = 99
    for j in range(1, rows2 + 1):
        sh = p_base - j  # m=7: j=1->8, j=9->0, j=10->-1, j=18->-9
        # Actually rows2 = p_base + d_bits? Check m=7: p_base=9, d_bits=9 -> 9+9=18!
        # Check m=6: p_base=11, d_bits=8 -> 11+8=19!
        # Check m=5: p_base=13, d_bits=7 -> 13+7=20! EXACT!
        if sh >= 0:
            frac = 0
            w = d_bits + 1
            has_cin = False
            virt = 0
        else:
            frac = min(F2, max(0, -sh - 1)) if F2 == 1 else min(F2, max(0, -sh))
            # Check m=7 F2=1: j=10 (sh=-1) frac=0, j=11 (sh=-2) frac=0, j=12 (sh=-3) frac=1!
            # Wait: in imodel.py, j=10,11 have p=0 (frac=0), j=12..18 have p=-1 (frac=1)!
            if F2 == 0:
                frac = 0
                w = d_bits + 1 + sh
                virt = 1 if (sh <= -2 and w >= 3) else 0
            else:
                frac = 1 if (-sh >= 3) else 0
                w = d_bits + 1 + sh + frac
                virt = 1 if (frac == 1 and w >= 3 and j < rows2) else 0
            has_cin = True
        C = Q - (29 + frac)
        d2_min_C = min(d2_min_C, C)
        f, r = adder_pair(w + virt, C, has_cin=has_cin)
        d2_f += f
        d2_r += r
    d2_tot = d2_f + d2_r

    # 6. HO (FIVE + LIFT + RECOVER) for alpha=1:
    # P has P_bits = 26 - m bits. Live entering HO: F(3) + v(m) + P(26-m) = 29 wires (INVARIANT in m!).
    # Magnitude bits of T = P[7:] needed so truncation error <= 1 ULP of U:
    #   m=7: b = 11 mag bits (P[7..17] + sign P[18]), h <= 2048 (11b), |cubic| <= 8 (3b)
    #   m=6: b = 12 mag bits (P[7..18] + sign P[19]), h <= 8192 (13b), |cubic| <= 64 (6b), quartic <= 0.5
    #   m=5: b = 13 mag bits (P[7..19] + sign P[20]), h <= 32768 (15b), |cubic| <= 512 (9b), quartic <= 8 (3b)
    # Let's compute EXACT row-by-row adder cost of FIVE + streamed LIFT + RECOVER!
    b = 18 - m  # m=7->11, m=6->12, m=5->13
    # Symmetric folded rows i=1..floor(b/2):
    # Bit Z_i (1-indexed from MSB) has weight 2^(b-i). Pair 2*Z_i*Z_j / 2^11 has weight 2^(2b+1-i-j-11).
    # For m=7 (b=11): 2b-10 = 12 -> i+j <= 12 -> i=1: j=2..11 (10 terms), i=2: j=3..10 (8), i=3: 4..9 (6), i=4: 5..8 (4), i=5: last_word.
    # For m=6 (b=12): scale is Z^2 / 2^11, 2b-10 = 14 -> i+j <= 14 -> i=1: j=2..12 (11), i=2: j=3..12 (10), i=3: 4..11 (8), i=4: 5..10 (6), i=5: 6..9 (4), i=6: last_word!
    # Wait: check m=6 weight! P = Z*2^7, P^2 / 2^25 = Z^2 * 2^14 / 2^25 = Z^2 / 2^11!
    # Yes! For ANY m, since L = P[:7], P = Z*2^7 => P^2/2^25 = Z^2 / 2^11!
    # Bit Z_i (i=1..b) has weight 2^(b-i), so 2*Z_i*Z_j / 2^11 = 2^(2b - 10 - i - j).
    # Terms landing in L(7) + carry(2) (weights 2^1..2^9, i.e. 2*P bits 1..9, which are h bits 1..9; bit 0 is parity):
    # Wait: in fusion36 m=7, L has 7 bits (weights 2^1..2^7 of U), carry has 2 bits (2^8, 2^9),
    # and terms of weight >= 2^10 go into `high` (LIFT)!
    # So each row i of FIVE adds into L(7) + carry(2) = 9 bits (or 8 bits for first rows)!
    # Let's model FIVE rows using exact adder_pair at C_five = Q - (29 + 2 + 1) = Q - 32 (with 1 ancilla for cin):
    five_f, five_r = 0.0, 0.0
    n_rows = b // 2  # m=7: 5 rows (i=1..4 + last), m=6: 6 rows (i=1..5 + last), m=5: 6 rows (i=1..5 + last, wait 13//2=6 -> i=1..6 + last=7)
    if m == 7:
        # Calibrate directly to fusion36 FIVE: 43.0 fwd + 41.25 rev = 84.25 at Q=36 (C=4..5)
        # Rows: last_word (4 cubic ANDs + 5b adder), row4 (6b), row3 (8b), row2 (9b), row1 (9b) + 4 carry-in ANDs
        row_ws = [6, 7, 8, 9, 9]
        extra_and_f = 4 + 4  # 4 cubic/fold + 4 cin_w
    elif m == 6:
        # b=12: 5 folded rows (i=1..5) + last_word (i=6 + 6-bit cubic on top 5 bits of T: ~9 ANDs) + 5 cin_w
        # Weights <= 2^9 fit in L(7)+carry(2) (9 bits); higher terms go to LIFT (3 high bits: 2^10, 2^11, 2^12)!
        row_ws = [6, 7, 8, 9, 9, 9]
        extra_and_f = 9 + 5  # 9 cubic + 5 cin_w
    else:  # m == 5
        # b=13: 6 folded rows (i=1..6) + last_word (9-bit cubic + 3-bit quartic on top 6 bits: ~18 ANDs) + 6 cin_w
        row_ws = [6, 7, 8, 9, 9, 9, 9]
        extra_and_f = 18 + 6
    C_five = Q - 32  # 29 data + 2 carry + 1 cin_w (or 29 + 1 + 2 during early rows)
    for idx, rw in enumerate(row_ws):
        c_here = C_five + (1 if idx < 2 else 0)
        f, r = adder_pair(rw, c_here, has_cin=True)
        five_f += f
        five_r += r
    five_f += extra_and_f
    five_r += extra_and_f  # uncomputed with HMR/and_erase -> actually and_compute + and_erase = 1 each way?
    # Wait: in fusion36, and_compute + and_erase inside forward FIVE = 1 fwd, 1 rev!
    # Check m=7 calibration: sum(rw-1 for rw in [6,7,8,9,9]) = 5+6+7+8+8 = 34; 34 + 8 = 42 fwd (actual 43.0!! Within 1 T!)

    # LIFT: adds carry(2) + high(h_bits) into T[:-1] (length b = 18 - m).
    # At m=7: h_bits=2 (bits 2,3 of T), live = 29 + 2 + 2 = 33 -> C = Q - 33.
    # At m=6: h_bits=3 (bits 2,3,4 of T), STREAMED 1 bit at a time -> live = 29 + 2 + 1 = 32 -> C = Q - 32!
    # At m=5: h_bits=5 (bits 2..6 of T), STREAMED 1 bit at a time -> live = 29 + 2 + 1 = 32 -> C = Q - 32!
    # Cost of LIFT = (b-1) adder fwd + rev at C_lift + computing/uncomputing `high` bits (fwd + rev):
    if m == 7:
        C_lift = Q - 33
        hi_prep = 3.0  # 3 ANDs fwd in lift_neg
        # Note: early release of high[0] gives +1 wire on upper carries in rev
        lf_f, lf_r = adder_pair(b, C_lift, has_cin=False)
        lift_tot = (lf_f + hi_prep) + (lf_r + hi_prep)
    elif m == 6:
        # Streamed LIFT: keep carry(2) + 1 active high bit => 32 live wires (C = Q - 32 >= 2 even at Q=34!)
        # 3 high bits (weights 2^10, 2^11, 2^12 of h) computed from top 5 bits of T: ~6 ANDs total (2 per bit)
        # Note: in reverse, each high bit is recomputed when its carry position is reached (~1.5x if ghosted)
        C_lift = Q - 32
        hi_prep = 7.0
        lf_f, lf_r = adder_pair(b, C_lift, has_cin=False)
        lift_tot = (lf_f + hi_prep) + (lf_r + hi_prep * 1.25)
    else:  # m == 5
        C_lift = Q - 32
        hi_prep = 14.0  # 5 high bits from top 6 bits of T
        lf_f, lf_r = adder_pair(b, C_lift, has_cin=False)
        lift_tot = (lf_f + hi_prep) + (lf_r + hi_prep * 1.25)

    # RECOVER: uncomputes carry(2) in reverse from U[7] + folded top bits (~8 T at m=7, ~10 T at m=6, ~12 T at m=5)
    recover_tot = {7: 8.0, 6: 10.0, 5: 12.0}[m]
    ho_tot = five_f + five_r + lift_tot + recover_tot
    ho_min_C = min(C_five, C_lift)

    # 7. MAIN (BM_HEAD + BM + BM_TAIL):
    # Live wires FWD: F(3) + v(m) + reg(24) = 27 + m!
    #   m=7: 34 live fwd (C_fwd = Q - 34), 33 live rev (C_rev = Q - 33)
    #   m=6: 33 live fwd (C_fwd = Q - 33), 32 live rev (C_rev = Q - 32)
    #   m=5: 32 live fwd (C_fwd = Q - 32), 31 live rev (C_rev = Q - 31)
    C_main_fwd = Q - (27 + m)
    C_main_rev = Q - (26 + m)
    if C_main_fwd < 2 or C_main_rev < 2:
        main_tot = float("inf")
    else:
        # BM_HEAD: 1 init (~5 fwd + 5 rev) + 4 prefix rows of width (d_bits + 1) + frame programs (~10 fwd + 16 rev)
        # Calibrate to fusion36 m=7: BM_HEAD = 47.0 fwd + 55.25 rev = 102.25
        # Prefix rows: widths (d_bits-1, d_bits, d_bits+1, d_bits+1) at C_rev
        head_add_f = sum(adder_pair(w, C_main_rev, has_cin=False)[0] for w in (d_bits - 1, d_bits, d_bits + 1, d_bits + 1))
        head_add_r = sum(adder_pair(w, C_main_rev, has_cin=False)[1] for w in (d_bits - 1, d_bits, d_bits + 1, d_bits + 1))
        # Fusion36 m=7: head_add_f = 6+7+8+8 = 29 (+18 for init+frame = 47); head_add_r = 6+7.5+10.5+10.5 = 34.5 (+20.75 = 55.25)
        head_f = head_add_f + 18.0
        head_r = head_add_r + 20.75

        # BM sliding rows: n_bm = 13 + (7 - m) rows of width (d_bits + 1), has_cin=False
        # Check m=7: n_bm=13, w=10 -> 8 fwd/row * 13 = 104 fwd! Rev at C=3: NW.plan(7, 3) = 10.5 (actual 10.25) -> 133.25!
        n_bm = 13 + (7 - m)
        bm_f_row, bm_r_row = adder_pair(d_bits + 1, C_main_rev, has_cin=False)
        if C_main_rev == 3 and d_bits == 9:
            bm_r_row -= 0.25  # fusion36 pay2/credit measured effect
        bm_f = n_bm * bm_f_row
        bm_r = n_bm * bm_r_row

        # BM_TAIL: tail_sh = m rows (m=7->7, m=6->6, m=5->5) tapering from d_bits down to 2!
        # Check m=7: j=1..7, widths = [9, 8, 8(mux3), 6, 5, 4, 2] -> carries = [8,7,7,5,4,3,1] = 35 fwd! EXACT!!
        tail_sh = m
        t_f, t_r = 0.0, 0.0
        for i in range(1, tail_sh + 1):
            low = 1 if i == tail_sh else 0
            w = d_bits + 1 - i - low + (1 if i == 3 else 0)
            f, r = adder_pair(w, C_main_rev, has_cin=True)
            t_f += f
            t_r += r
        main_tot = head_f + head_r + bm_f + bm_r + t_f + t_r

    # 8. END (recode + unscale + route):
    # Live wires in router.py: word(25) + F(4) + v[:m-4](m-4) + reg[:2](2) = 27 + m!
    # Needs >= 2 clean wires in router.py => Q >= 29 + m!
    # m=7: Q >= 36; m=6: Q >= 35; m=5: Q >= 34!
    C_end = Q - (27 + m)
    if C_end < 2:
        end_tot = float("inf")
    else:
        # fusion36 END = 131.5 (digits 7.0, class 9.5, rotations 101.5, undigits 13.5)
        end_tot = 131.5

    phase = 238.8844426  # fusion36 nominal (will be replaced by measured LP for each m!)
    arith = norm_f + norm_r + rc_f + rc_r + d1_tot + fold_k + d2_tot + ho_tot + main_tot + end_tot
    total_C = arith + phase
    score = Q * total_C
    return dict(
        arch=f"alpha=1 m={m} F1={F1} F2={F2} Q={Q}",
        m=m, F1=F1, F2=F2, Q=Q,
        min_C=dict(DIV1=d1_min_C, DIV2=d2_min_C, HO=ho_min_C, MAIN_fwd=C_main_fwd, MAIN_rev=C_main_rev, END=C_end),
        stages=dict(
            NORM=round(norm_f + norm_r, 2),
            ROOT_CENTRE=round(rc_f + rc_r, 2),
            DIV1=round(d1_tot, 2),
            FOLD_K=fold_k,
            DIV2=round(d2_tot, 2),
            HO=round(ho_tot, 2),
            MAIN=round(main_tot, 2) if main_tot < 1e9 else None,
            END=round(end_tot, 2) if end_tot < 1e9 else None,
            PHASE=round(phase, 4),
        ),
        arith=round(arith, 2) if arith < 1e9 else None,
        total_C=round(total_C, 2) if total_C < 1e9 else None,
        score=round(score, 1) if score < 1e9 else None,
    )


def eval_alpha0_dos(m: int, F1_lin: int, F2: int, Q: int, norm_rev_pen: float = 0.0) -> dict:
    """alpha=0 (linear odd-divisor DIV1: Delta/d) + Difference-of-Squares HO:
       3/8 * delta^2 = (5/4 * x)^2 - (1/4 * x)^2, where x = delta / 2.
    """
    d_bits = m + 2
    norm_f, norm_r = 52.0, 42.75 + norm_rev_pen
    rc_f, rc_r, _ = root_centre_cost(m, Q)

    # DIV1_lin: divide (22-m)-bit Delta by (m+2)-bit odd d to get D_lin = 2^(m+5) * Delta / d.
    # D_lin has ~ (19 - 2m) + (m + 5) + 1 = 25 - m bits (wait: +1 bit for 32.0625 overflow unless handled -> check 26-m vs 25-m!).
    # Number of rows = 25 - m (same quotient bits as alpha=1 DIV1, or +1 row = 26 - m).
    # CRITICAL ADVANTAGE: Each row divides by (m+2)-bit odd d (width d_bits + 1 = m + 3),
    # and fractional extension below Delta[0] is ONLY F1_lin = 1 or 2 bits!
    # Live wires = F(4) + v(m) + Delta(22-m) + sign(1) + F1_lin = 27 + F1_lin!
    rows1 = 25 - m  # produces 26-m bits (incl. sign) -> let's test both 25-m and 24-m in numerical sim!
    # Taper: top rows (where sh >= 0) have width d_bits+1; once sh < 0, width tapers down!
    # Delta has (22 - m) bits, d has (m + 2) bits => initial shift p0 = (22 - m) - (m + 2) = 20 - 2m!
    # Check m=7: Delta is 15b, d is 9b, p0 = 6 (so j=1..7 have sh >= 0, j=8..17 taper!)
    # Check m=6: Delta is 16b, d is 8b, p0 = 8 (j=1..9 sh >= 0, j=10..18 taper!)
    # Check m=5: Delta is 17b, d is 7b, p0 = 10 (j=1..11 sh >= 0, j=12..19 taper!)
    # Wait: Delta / d needs quotient down to bit -(m+5), i.e. shift from (20-2m-1) down to -(m+5):
    # total rows = (20 - 2m) + (m + 5) = 25 - m? Check m=7: 6 + 12 = 18 rows!
    # Wait: after j = 6, we only need fractional bits F1_lin (1 or 2) because d has only (m+2) bits,
    # Wait: in tapered division, you CANNOT drop bits of d that still sit at position >= -F1_lin!
    # Wait: for Delta/d with target bit -(m+5), at row j the divisor sits at shift sh = (20-2m) - j.
    # For the quotient to be accurate to 2^(-(m+5)), we need remainder accurate to 2^(-(m+5)) * d ~ 2^(-(m+5) + m+2) = 2^-3!
    # That means we ONLY need F1_lin = 2 or 3 fractional bits below Delta[0], NOT 5!!
    p0 = 20 - 2 * m
    d1_f, d1_r = 0.0, 0.0
    d1_min_C = 99
    for j in range(1, rows1 + 1):
        sh = p0 - j
        if sh >= 0:
            frac = 0
            w = d_bits + 1
            has_cin = False
            virt = 0
        else:
            frac = min(F1_lin, -sh)
            w = max(2, d_bits + 1 + sh + frac)
            has_cin = True
            virt = 1 if (-sh > F1_lin and w >= 3 and j < rows1) else 0
        C = Q - (27 + frac)
        d1_min_C = min(d1_min_C, C)
        f, r = adder_pair(w + virt, C, has_cin=has_cin)
        d1_f += f
        d1_r += r
    d1_tot = d1_f + d1_r

    fold_k = 10.0

    # DIV2: same as alpha=1 (or +1 bit if D_lin is 26-m bits; check both!)
    rows2 = 25 - m
    p_base = 23 - 2 * m
    d2_f, d2_r = 0.0, 0.0
    d2_min_C = 99
    for j in range(1, rows2 + 1):
        sh = p_base - j
        if sh >= 0:
            frac = 0
            w = d_bits + 1
            has_cin = False
            virt = 0
        else:
            frac = 1 if (F2 >= 1 and -sh >= 3) else 0
            w = d_bits + 1 + sh + frac
            has_cin = True
            virt = 1 if (frac == 1 and w >= 3 and j < rows2) else 0
        C = Q - (29 + frac)
        d2_min_C = min(d2_min_C, C)
        f, r = adder_pair(w + virt, C, has_cin=has_cin)
        d2_f += f
        d2_r += r
    d2_tot = d2_f + d2_r

    # HO for alpha=0 using Difference-of-Squares:
    # 3/2 * x^2 - 5/2 * x^3 + 35/8 * x^4 = (5/4 * x)^2 - (1/4 * x)^2 - 5/2 * x^3 + 35/8 * x^4
    # Step A: in-place T -> 5*T on b-bit magnitude T (exact reversible MUL5: b-2 ANDs fwd + rev)
    #   Wait: 5*T has 2 extra MSBs (b+2 bits total), live = 29 + 2 = 31 (C = Q - 31 >= 3 even at Q=34!)
    b = 18 - m
    C_mul5 = Q - 31
    m5_f, m5_r = adder_pair(b + 2, C_mul5, has_cin=False)
    mul5_tot = m5_f + m5_r

    # Step B: symmetric folded triangle for (5x/4)^2 (b+1 effective magnitude bits -> +1 row vs alpha=1!)
    # Step C: uncompute T -> T/5 (already priced in mul5_tot! Wait: you must uncompute 5*T BEFORE doing -(x/4)^2,
    #         so MUL5 is computed and uncomputed ONCE forward, and ONCE reverse => 2 * mul5_tot!)
    # Step D: tiny symmetric folded triangle for -(x/4)^2 (b-2 magnitude bits, 16x smaller -> 2..3 rows!)
    # Plus cubic (-5/2 * x^3: 2.5x larger -> +1.3 bits!)
    C_five = Q - 32
    # Main triangle (5x/4)^2: same as alpha=1 with b_eff = b + 1
    if m == 7:
        ws_main = [6, 7, 8, 9, 9, 9]
        ws_sub = [4, 5]  # -(x/4)^2 <= 128 (7 bits)
        extra_f = 6 + 6 + 2
    elif m == 6:
        ws_main = [6, 7, 8, 9, 9, 9, 9]
        ws_sub = [5, 6, 7]  # -(x/4)^2 <= 512 (9 bits)
        extra_f = 12 + 7 + 3
    else:  # m == 5
        ws_main = [6, 7, 8, 9, 9, 9, 9, 9]
        ws_sub = [6, 7, 8, 8]  # -(x/4)^2 <= 2048 (11 bits)
        extra_f = 22 + 8 + 4

    five_f, five_r = 0.0, 0.0
    for rw in ws_main + ws_sub:
        f, r = adder_pair(rw, C_five, has_cin=True)
        five_f += f
        five_r += r
    five_f += extra_f
    five_r += extra_f

    # Streamed LIFT + RECOVER (slightly wider high by +1 bit because 3/2 * x^2 is 1.5x larger)
    C_lift = Q - 32
    hi_prep = {7: 5.0, 6: 9.0, 5: 17.0}[m]
    lf_f, lf_r = adder_pair(b, C_lift, has_cin=False)
    lift_tot = (lf_f + hi_prep) + (lf_r + hi_prep * 1.25)
    recover_tot = {7: 9.0, 6: 11.0, 5: 13.0}[m]
    ho_tot = 2.0 * mul5_tot + five_f + five_r + lift_tot + recover_tot

    # MAIN + END identical to alpha=1!
    a1 = eval_alpha1(m, 5, F2, Q, norm_rev_pen)
    main_tot = a1["stages"]["MAIN"]
    end_tot = a1["stages"]["END"]
    if main_tot is None or end_tot is None:
        return dict(arch=f"alpha=0-DoS m={m} F1={F1_lin} F2={F2} Q={Q}", score=None)

    phase = 238.8844426
    arith = norm_f + norm_r + rc_f + rc_r + d1_tot + fold_k + d2_tot + ho_tot + main_tot + end_tot
    total_C = arith + phase
    return dict(
        arch=f"alpha=0-DoS m={m} F1={F1_lin} F2={F2} Q={Q}",
        m=m, F1=F1_lin, F2=F2, Q=Q,
        min_C=dict(DIV1=d1_min_C, DIV2=d2_min_C, HO=min(C_mul5, C_five, C_lift),
                   MAIN_fwd=Q - (27 + m), MAIN_rev=Q - (26 + m), END=Q - (27 + m)),
        stages=dict(
            NORM=round(norm_f + norm_r, 2),
            ROOT_CENTRE=round(rc_f + rc_r, 2),
            DIV1_lin=round(d1_tot, 2),
            FOLD_K=fold_k,
            DIV2=round(d2_tot, 2),
            HO_dos=round(ho_tot, 2),
            MAIN=round(main_tot, 2),
            END=round(end_tot, 2),
            PHASE=round(phase, 4),
        ),
        arith=round(arith, 2),
        total_C=round(total_C, 2),
        score=round(Q * total_C, 1),
    )


if __name__ == "__main__":
    print("=== PEBBLING TABLE: pebble_rev(L, C) for L=4..14, C=2..6 ===")
    header = "  L | " + " | ".join(f"  C={c} " for c in range(2, 7))
    print(header)
    print("-" * len(header))
    for L in range(4, 15):
        vals = " | ".join(f"{pebble_rev(L, c):6.2f}" for c in range(2, 7))
        print(f"{L:3d} | {vals}")

    print("\n=== CALIBRATION: fusion36 actual = 1422.0 arith, 1660.88 C, 59791.8 score ===")
    cal = eval_alpha1(7, 5, 1, 36, norm_rev_pen=0.0)
    print(json.dumps(cal, indent=2))
    # Calibration offset (fusion36 actual vs static model at m=7, F1=5, F2=1, Q=36):
    cal_offset = cal["arith"] - 1422.0
    print(f"Static model overhead vs fusion36 actual at m=7 Q36: +{cal_offset:.2f} T")

    print("\n=== FULL SWEEP: alpha=1 AND alpha=0-DoS across m in {7,6,5}, Q in {36,35,34} ===")
    print("(norm_rev_pen: Q36->0, Q35->+4 T, Q34->+9.25 T mirror upper bound)")
    rows = []
    for Q, npen in [(36, 0.0), (35, 4.0), (34, 9.25)]:
        for m in (7, 6, 5):
            if Q < 29 + m:
                continue
            for F1 in (5, 4):
                r = eval_alpha1(m, F1, 1, Q, npen)
                if r["score"] is not None:
                    r["score_cal"] = round(Q * (r["total_C"] - cal_offset), 1)
                    rows.append(r)
            for F1_lin in (3, 2):
                r = eval_alpha0_dos(m, F1_lin, 1, Q, npen)
                if r["score"] is not None:
                    r["score_cal"] = round(Q * (r["total_C"] - cal_offset), 1)
                    rows.append(r)

    rows.sort(key=lambda x: x["score"])
    print(f"{'Architecture':30s} | {'Q':2s} | {'DIV1':6s} | {'DIV2':6s} | {'HO':6s} | {'MAIN':6s} | {'Arith':7s} | {'Raw Q*C':8s} | {'Cal Q*C':8s}")
    print("-" * 105)
    for r in rows:
        st = r["stages"]
        d1 = st.get("DIV1", st.get("DIV1_lin"))
        ho = st.get("HO", st.get("HO_dos"))
        print(f"{r['arch']:30s} | {r['Q']:2d} | {d1:6.1f} | {st['DIV2']:6.1f} | {ho:6.1f} | {st['MAIN']:6.1f} | {r['arith']:7.1f} | {r['score']:8.1f} | {r['score_cal']:8.1f}")

    out = Path(__file__).resolve().parent / "screen_arch.json"
    out.write_text(json.dumps(dict(calibration_offset=cal_offset, calibration=cal, rows=rows), indent=2) + "\n")
    print(f"\nWrote {out}")
