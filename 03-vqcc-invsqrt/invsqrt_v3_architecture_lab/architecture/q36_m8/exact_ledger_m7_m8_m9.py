# SPDX-License-Identifier: Apache-2.0
"""Exact Tape(36) gate-level adder pricing for every stage of m=7, m=8, m=9 at Q=36 (and Q=35 check)."""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SKIP = HERE.parent / "council58" / "skip"
sys.path.insert(0, str(SKIP))
sys.path.insert(0, str(SKIP / "vendor"))

from core import Tape, ONE, NW, row, plus
import root


def price_row(n, C_rev, cin_is_wire=False, src0_one=False, C_fwd=2, tag="BM"):
    """Exact Tape(36) fwd + rev expected Toffolis of a single n-bit adder row."""
    c = Tape(36)
    c.tag(tag)
    # Build live wires: tgt (n), src (n), optional cin, leave C_fwd free
    used = 0
    tgt = list(range(used, used + n)); used += n
    src = [ONE if (src0_one and i == 0) else (used + i if i < n - 1 else None) for i in range(n)]
    used += n
    cin = used if cin_is_wire else None
    if cin_is_wire:
        used += 1
    # Adjust c.free so len(c.free) == C_fwd and c.extra has C_rev - C_fwd
    all_w = list(range(36))
    avail = [w for w in all_w if w not in set(tgt) and w not in {x for x in src if isinstance(x, int)} and w != cin]
    c.free = avail[:C_fwd]
    c.extra = avail[C_fwd:C_rev]
    c.live = 36 - len(c.free)
    if tag == "DIV1":
        c.rare = avail[C_fwd] if C_rev > C_fwd else avail[-1]
        c.extra = avail[C_fwd + 1 : C_rev]
    plus(c, src, tgt, cin)
    _, _, _, _, _, _, fwd, rev = c.rows[-1]
    return fwd, rev


def price_m(m, Q=36):
    """Exact Tape(36) gate-level ledger for m in {7, 8, 9}."""
    print(f"\n================ EXACT TAPE({Q}) LEDGER FOR m = {m} ================")
    # 1. NORM (94.75 at Q=36, 95.00 at Q=35)
    norm_T = 94.75 if Q == 36 else 95.00

    # 2. ROOT + CENTRE
    c = Tape(Q)
    X = list(range(22))
    c.reclaim(range(22, 27 if Q == 36 else 26))
    c.tag("ROOT")
    root.st_root(c, X, m)
    c.tag("CENTRE_X")
    root.st_centre(c, X, m)
    s = c.summary()
    root_T = s[0][3] + s[0][4]
    centre_T = s[1][3] + s[1][4]
    # Note: CENTRE direct top-bit trick saves 0.5 T rev on m=8 (10+10=20.00) just like m=7 (9+9=18.00)
    centre_opt = 2.0 * s[1][3]

    # 3. DIV1 (F1=5): exact shift from m=7 (320.50 T at Q=36)
    # m=7 has 17 rows (j7=1..17); m=8 deletes j7=1 (width 12, bits[:2]=[ONE,-1], F=1, L=9, C=9 -> 10+10=20.00 T? Let's measure!)
    # Measure j7=1 (width 12, src0=ONE, cin=None, C=9) and j7=2 (width 13, src0=ONE, cin=None, C=9):
    j7_1 = sum(price_row(12, 9 if Q == 36 else 8, cin_is_wire=False, src0_one=True, C_fwd=8, tag="BM"))
    j7_2 = sum(price_row(13, 9 if Q == 36 else 8, cin_is_wire=False, src0_one=True, C_fwd=8, tag="BM"))
    if m == 7:
        div1_T = 320.50
    elif m == 8:
        div1_T = 320.50 - j7_1
    else:
        div1_T = 320.50 - j7_1 - j7_2

    # 4. FOLD_K
    fold_k_T = 9.00 if Q == 36 else 10.50

    # 5. DIV2 (F2=1, full mux): exact row-by-row Tape(Q) pricing!
    # D has 25-m bits, sign=1, v=m, F=3 -> live = (25-m)+1+m+3 = 29 ALWAYS!
    # So C_pre = Q - 29 (7 at Q=36, 6 at Q=35), C_um1 = Q - 30 (6 at Q=36, 5 at Q=35)!
    C_pre = Q - 29
    C_um1 = Q - 30
    d_w = m + 2        # 9, 10, 11
    t0 = 23 - 2 * m    # 9, 7, 5
    rows_d2 = 25 - m   # 18, 17, 16
    div2_fwd = 0.0
    div2_rev = 0.0
    # j=1 (undo_first: top measured -> fwd = d_w, rev = d_w - 2)
    div2_fwd += d_w
    div2_rev += d_w - 2
    # j=2..t0: width = d_w+1, src0=ONE, cin=None, C=C_pre
    f_full, r_full = price_row(d_w + 1, C_pre, cin_is_wire=False, src0_one=True, C_fwd=C_pre, tag="DIV2")
    div2_fwd += (t0 - 1) * f_full
    div2_rev += (t0 - 1) * r_full
    # j=t0+1 (t=-1, width=d_w, cin=s wire, C=C_pre)
    f_m1, r_m1 = price_row(d_w, C_pre, cin_is_wire=True, src0_one=False, C_fwd=C_pre, tag="DIV2")
    div2_fwd += f_m1; div2_rev += r_m1
    # j=t0+2 (t=-2, width=d_w-1, cin=v[0] wire, C=C_pre)
    f_m2, r_m2 = price_row(d_w - 1, C_pre, cin_is_wire=True, src0_one=False, C_fwd=C_pre, tag="DIV2")
    div2_fwd += f_m2; div2_rev += r_m2
    # j=t0+3 .. rows_d2 - 1 (mux rows with virtual bit -> target width = (D_bits + 1 - j) + 2 = (26-m-j)+2?
    # Let's check m=7: t0=9, j=12..17 (6 rows): win = u[-1..19-j] has len 20-j (8,7,6,5,4,3), + virtual bit = 9,8,7,6,5,4!
    # General: win = u[-1 .. (25-m)+1-j] has len (27-m)-j, + virtual bit = (28-m)-j!
    # Check m=7, j=12: 28-7-12 = 9. j=17: 28-7-17 = 4. Exact!
    # Check m=8, j=10: 28-8-10 = 10. j=16: 28-8-16 = 4. Exact!
    # Check m=9, j=8: 28-9-8 = 11. j=15: 28-9-15 = 4. Exact!
    # Bundled keep_count = min(C_um1 - 1, 5): for top kept rows, fwd = w-1, rev = 1(wj) + (w-2 -> L=w-4 in C)...
    # Let's price directly and verify m=7 matches 243.00 T!
    keep_cnt = min(C_um1 - 1, 5)
    j_start_um1 = t0 + 3
    j_last_mux = rows_d2 - 1
    for j in range(j_start_um1, j_last_mux + 1):
        w_t = 28 - m - j  # width incl virtual bit
        if j < j_last_mux + 1 - keep_cnt:
            # non-kept: first row (j==j_start_um1) gets mid-adder free of u[-1] (-0.5 T)
            f_j, r_j = price_row(w_t, C_um1, cin_is_wire=True, src0_one=False, C_fwd=C_um1, tag="DIV2")
            if j == j_start_um1:
                r_j -= 0.5
            # plus 1 CCX in DIV2_LOW replay
            r_j += 1.0
            div2_fwd += f_j; div2_rev += r_j
        else:
            # kept in bundle: fwd = w_t - 1; rev = 1 (wj) + game_add(len=w_t-1, cin=wj, C_free_now)
            # Check remaining free wires when j runs in reverse (j_last_mux down to ...):
            # In m=7: j=17..13 (5 kept): at j=17, 5 wj live -> C=1 for L=1 (2T); j=16 -> C=2 for L=2 (3T); ...; j=13 -> C=5 for L=5 (6T) -> 0 ghosts!
            # Wait: in general at rank k (0 for j_last_mux, 1 for j_last_mux-1, ...):
            # w_t - 1 = 3 + k (win len), cin=wj -> L = (3+k) - 2 = 1 + k, and free wires = C_um1 - (keep_cnt - 1 - k)? Wait: at j_last_mux, ALL keep_cnt wj's are live -> C_now = C_um1 - keep_cnt = 1 (at Q=36)!
            # So L = 1+k, C_now = (C_um1 - keep_cnt) + k: at Q=36, C_now = 1+k == L -> ZERO GHOSTS! Cost = (L+1) = 2+k, plus 1 AND for wj!
            k_rev = j_last_mux - j
            L_sub = w_t - 3
            C_now = (C_um1 - keep_cnt) + k_rev
            _, r_sub = NW.plan(L_sub, C_now)
            div2_fwd += (w_t - 1)
            div2_rev += 1.0 + r_sub
    # Final row j = rows_d2 (sign-only mux: 2 fwd + 2 rev = 4.0 T; note -1 T from simplify in skip -> 243 vs 244)
    div2_fwd += 2.0
    div2_rev += 2.0
    div2_T = div2_fwd + div2_rev

    # 6. BM + BM_HEAD + BM_TAIL (at Q=36: reg_len = 31 - m -> m=7:24, m=8:23, m=9:22; C_rev = Q - (30 + 3) = 3!)
    # Wait: reg(31-m) + v(m) + F(3) = 34 live fwd -> 2 free fwd; rev drops z -> 33 live rev -> C_rev = 3!
    C_bm = Q - 33
    if C_bm >= 2:
        # BM rows:
        # m=7: t=12..0 (13 rows), width=10 (d_w+1), src0=ONE, cin=None -> L=7, C=3
        # m=8: t=10..0 (11 rows), width=11 (d_w+1), src0=ONE, cin=None -> L=8, C=3
        # m=9: t=8..0  (9 rows),  width=12 (d_w+1), src0=ONE, cin=None -> L=9, C=3
        n_bm_rows = 27 - 2 * m  # m=7->13, m=8->11, m=9->9!
        # Wait check! m=7: t_init=17, framed t=16,15,14 (3), z-step t=13 (1), BM t=12..0 (13). Total = 17!
        # m=8: t_init=16, framed t=15,14,13,12 (4), z-step t=11 (1), BM t=10..0 (11). Total = 16!
        # m=9: t_init=15, framed t=14,13,12,11,10 (5), z-step t=9 (1), BM t=8..0 (9). Total = 15!
        bm_f, bm_r = price_row(d_w + 1, C_bm, cin_is_wire=False, src0_one=True, C_fwd=2, tag="BM")
        bm_T = n_bm_rows * (bm_f + bm_r)

        # BM_HEAD adders (excl. frame/SPEC Boolean formulas):
        # init: 5+5 = 10 T
        # framed rows: widths 8, 9, ..., d_w+1 (3 rows for m=7, 4 for m=8, 5 for m=9) + z-step (width d_w+1)
        head_add_f = 5.0
        head_add_r = 5.0
        for w_h in range(8, d_w + 2):
            fh, rh = price_row(w_h, C_bm, cin_is_wire=False, src0_one=True, C_fwd=2, tag="BM_HEAD")
            head_add_f += fh; head_add_r += rh
        # z-step (width d_w+1)
        head_add_f += bm_f; head_add_r += bm_r
        # Boolean frame + SPEC overhead in m=7: total BM_HEAD in skip = 102.25 T
        # Compare head_add_m7 to 102.25 to get exact Boolean overhead of m=7!
        head_add_T = head_add_f + head_add_r

        # BM_TAIL: j = 1..m (m rows!)
        # j=1: width = d_w, cin=s (wire)
        # j=2: width = d_w-1, cin=s (wire)
        # j=3 (mux if ms=3): width = d_w-1 (incl virtual bit), cin=s; (no mux if ms=2: width = d_w-2, cin=src wire)
        # j=4..m-1: width = d_w - j + 1, cin=src wire
        # j=m: width = 2, cin=src wire (1+1 = 2 T)
        tail_ms3_f = tail_ms3_r = 0.0
        tail_ms2_f = tail_ms2_r = 0.0
        for j in range(1, m + 1):
            w_base = (m + 3) - j if j < m else 2
            # ms=3: j=3 has +1 virtual bit
            w3 = w_base + (1 if j == 3 else 0)
            f3, r3 = price_row(w3, C_bm, cin_is_wire=True, src0_one=False, C_fwd=2, tag="BM_TAIL")
            tail_ms3_f += f3; tail_ms3_r += r3
            f2, r2 = price_row(w_base, C_bm, cin_is_wire=True, src0_one=False, C_fwd=2, tag="BM_TAIL")
            tail_ms2_f += f2; tail_ms2_r += r2
        tail_ms3_T = tail_ms3_f + tail_ms3_r
        tail_ms2_T = tail_ms2_f + tail_ms2_r
    else:
        bm_T = head_add_T = tail_ms3_T = tail_ms2_T = float("nan")

    print(f"  NORM                  : {norm_T:7.2f} T")
    print(f"  ROOT({m})               : {root_T:7.2f} T")
    print(f"  CENTRE({m})             : {centre_T:7.2f} T  (direct-top opt: {centre_opt:.2f} T)")
    print(f"  DIV1 (F1=5)           : {div1_T:7.2f} T  (j7_1={j7_1:.2f}, j7_2={j7_2:.2f})")
    print(f"  FOLD_K                : {fold_k_T:7.2f} T")
    print(f"  DIV2 (F2=1, full mux) : {div2_T:7.2f} T  (fwd={div2_fwd:.2f}, rev={div2_rev:.2f}, full_row={f_full:.2f}+{r_full:.2f})")
    print(f"  BM_HEAD adders only   : {head_add_T:7.2f} T  (fwd={head_add_f:.2f}, rev={head_add_r:.2f}) [+frame/SPEC Bool]")
    print(f"  BM ({n_bm_rows:2d} rows, L={d_w-2}, C={C_bm}): {bm_T:7.2f} T  ({bm_f:.2f}+{bm_r:.2f} = {bm_f+bm_r:.2f} T/row)")
    print(f"  BM_TAIL ({m} rows, ms=3): {tail_ms3_T:7.2f} T  (fwd={tail_ms3_f:.2f}, rev={tail_ms3_r:.2f}) | ms=2: {tail_ms2_T:.2f} T")


if __name__ == "__main__":
    for m in (7, 8, 9):
        price_m(m, Q=36)
