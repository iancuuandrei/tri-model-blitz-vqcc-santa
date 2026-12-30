# SPDX-License-Identifier: Apache-2.0
"""Inspect exact gate schedules for BM, BM_TAIL, HEAD adders, and probe
HEAD Level 1/2/3/4 and r[22] restoration complexity."""
import json
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1] / "council58"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "engine"))
sys.path.insert(0, str(ROOT / "engine" / "vendor"))

from centre_odd import core
import invsqrt_fc_narrow as NW
from short_body import front, formula, batches
from prefix import anf, compact, solve
from logic import factors

def inspect_schedules():
    print("=== NW.plan(L, C) table ===")
    for L in range(0, 9):
        row = []
        for C in range(2, 7):
            mv, cst = NW.plan(L, C)
            row.append(f"C={C}:{cst:5.2f}" if mv is not None else f"C={C}:  inf")
        print(f"  L={L}: " + "  ".join(row))

    print("\n=== Detailed moves for L=6, C=3 and L=5, C=3 and L=4, C=3 ===")
    for L in (4, 5, 6):
        for C in (3, 4, 5):
            mv, cst = NW.plan(L, C)
            print(f"  (L={L}, C={C}) cost={cst}: {mv}")

def check_level2_and_3():
    db = front(0)
    t_arr, q_arr, c3_arr = formula(0)
    f = ((q_arr + np.minimum(c3_arr, 60) + 1) & ~1) + (t_arr & 1)
    seen = set()
    for sl in batches():
        d0 = db[sl]
        p = d0['p'].astype(np.int64)
        v = d0['q'].astype(np.int64) - 64
        u = 2 * p + f[(p >> 6) + 8192]
        seen.update(np.unique((v << 7) | ((u >> 14) & 127)).tolist())
    keys = np.array(sorted(seen), dtype=np.int64)
    v = keys >> 7
    X = keys & 127
    Xs = np.where(X >= 64, X - 128, X)
    Xhi = Xs >> 1
    d = 129 + 2 * v
    h = (4096 + Xhi) // d
    R14 = 8192 + Xs - (2 * h + 1) * d
    s13 = (R14 < 0).astype(np.int64)

    # Check linear h_lin(v) = 30 - (v >> 2)!!
    print("\n=== Check h_lin(v) = 30 - (v >> 2) (PURE LINEAR, 2 rows t=15,14!) ===")
    h_lin = 30 - (v >> 2)
    diff = h - h_lin
    print(f"  h - (30 - (v>>2)) range: [{diff.min()}, {diff.max()}]")
    R16_lin = 8192 + Xs - 2 * h_lin * d
    print(f"  R16_lin range: [{R16_lin.min()}, {R16_lin.max()}]")
    # Check 2 rows from R16_lin:
    s15_l = (R16_lin < 0).astype(np.int64)
    R15_l = R16_lin - (1 - 2 * s15_l) * 2 * d
    s14_l = (R15_l < 0).astype(np.int64)
    R14_l = R15_l - (1 - 2 * s14_l) * d
    print(f"  2 rows (t=15,14) from h_lin=30-(v>>2) match R14 exactly? {np.array_equal(R14_l, R14)}")
    print(f"  R15_l range: [{R15_l.min()}, {R15_l.max()}] (10-bit signed [-512,511] fits? {R15_l.min()>=-512 and R15_l.max()<512})")
    print(f"  s14_l == ~w22? {np.array_equal(s14_l, 1 - (h & 1))}")
    print(f"  s15_l == ~w23? {np.array_equal(s15_l, 1 - ((h >> 1) & 1))}")
    # Check how R16_lin fits in 10 bits!
    print(f"  R16_lin fits in 10-bit signed [-512,511]? {R16_lin.min()>=-512 and R16_lin.max()<512}")
    # Wait: what about shifting h_lin by +1 or using a tiny tweak so R16_lin fits in [-512, 511]?!
    for off in range(-2, 3):
        hl = (30 + off) - (v >> 2)
        R = 8192 + Xs - 2 * hl * d
        s1 = (R < 0).astype(np.int64)
        R1 = R - (1 - 2 * s1) * 2 * d
        s0 = (R1 < 0).astype(np.int64)
        R0 = R1 - (1 - 2 * s0) * d
        print(f"    h_lin={30+off}-(v>>2): diff=[{(h-hl).min()},{ (h-hl).max()}], R16=[{R.min():4d},{R.max():4d}], match={np.array_equal(R0, R14)}")

    # Check ALL octant choices for Level 2 so R16 fits in [-512, 511]!!
    print("\n=== Check Level 2 octant hc so R16 fits in [-512, 511] (z == s15 directly!) ===")
    oct_best = []
    for o in range(8):
        m = (v >> 3) == o
        hs = h[m]
        hmin, hmax = int(hs.min()), int(hs.max())
        cands = []
        for c in range(16, 33):
            if c - 2 <= hmin and hmax <= c + 1:
                R = 8192 + Xs[m] - 2 * c * d[m]
                fits10 = (R.min() >= -512 and R.max() < 512)
                cands.append((c, int(R.min()), int(R.max()), fits10))
        print(f"  oct {o}: {cands}")

    # Check nibbles (v >> 2) for Level 2 so R16 fits in [-512, 511]!!
    print("\n=== Check Level 2 nibble hc (v>>2) so R16 fits in [-512, 511]! ===")
    for nib in range(16):
        m = (v >> 2) == nib
        hs = h[m]
        hmin, hmax = int(hs.min()), int(hs.max())
        cands = []
        for c in range(16, 33):
            if c - 2 <= hmin and hmax <= c + 1:
                R = 8192 + Xs[m] - 2 * c * d[m]
                if R.min() >= -512 and R.max() < 512:
                    cands.append(c)
        print(f"  nib {nib:2d} (v={4*nib:2d}..{4*nib+3:2d}): h=[{hmin},{hmax}], fits10 hc={cands}")

    # Check 2-bit / 3-bit / 4-bit quadratic approximations h_approx(v) for Level 2 (2 rows) and Level 3 (1 row)!
    print("\n=== Check h_lin = 30 - (v>>2) - corr(v) for fits10! ===")
    # Look at where R16_lin for 30-(v>>2) violates [-512, 511]!
    bad = np.unique(v[(R16_lin < -512) | (R16_lin >= 512)])
    print(f"  For h_lin = 30-(v>>2): v violating [-512, 511]: {bad.tolist()}")
    for vv in bad:
        m = (v == vv)
        print(f"    v={vv:2d}: R16_lin=[{R16_lin[m].min():4d},{R16_lin[m].max():4d}], h={sorted(set(h[m].tolist()))}, h_lin={30-(vv>>2)}")

    # Check h_lin_sub = 30 - (v>>2) - ((v>>3) == 1 or ...) -> try simple Boolean corrections!
    # Wait: if we subtract 1 from h_lin (i.e. ADD 2*d to R16_lin), negative values become positive!
    # Check for EVERY v which hc values keep R16 in [-512, 511] AND cover h!
    print("\n=== Per-v valid hc for 10-bit R16 ([-512, 511]) ===")
    for vv in range(64):
        m = (v == vv)
        hl = 30 - (vv >> 2)
        ok_offs = []
        for off in (-2, -1, 0, 1, 2):
            c = hl + off
            if c - 2 <= h[m].min() and h[m].max() <= c + 1:
                R = 8192 + Xs[m] - 2 * c * d[m]
                if R.min() >= -512 and R.max() < 512:
                    ok_offs.append(off)
        if 0 not in ok_offs or vv < 16 or vv > 55:
            print(f"  v={vv:2d} (nib={vv>>2:2d}): h_lin={hl:2d}, h={sorted(set(h[m].tolist()))}, valid off from h_lin: {ok_offs}")

    # Check if there is a 1-bit or 2-bit correction to h_lin = 30 - (v>>2) so ALL 64 v have R16 in [-512, 511]!
    valid_off = []
    for vv in range(64):
        m = (v == vv)
        hl = 30 - (vv >> 2)
        s = set()
        for off in (-1, 0):
            c = hl + off
            if c - 2 <= h[m].min() and h[m].max() <= c + 1:
                R = 8192 + Xs[m] - 2 * c * d[m]
                if R.min() >= -512 and R.max() < 512:
                    s.add(off)
        valid_off.append(s)
    must_m1 = [vv for vv in range(64) if valid_off[vv] == {-1}]
    must_0 = [vv for vv in range(64) if valid_off[vv] == {0}]
    neither = [vv for vv in range(64) if not valid_off[vv]]
    print(f"\n  With off in {{-1, 0}} from h_lin=30-(v>>2):")
    print(f"    must be -1: {must_m1}")
    print(f"    must be  0: {must_0}")
    print(f"    neither:    {neither}")

if __name__ == "__main__":
    inspect_schedules()
    check_level2_and_3()
