# SPDX-License-Identifier: Apache-2.0
"""20-second surgical test:
  1. Does 7-AND `m5_7and_fix` (matches m5_ex on 31/32 bins, +1 on bin 28 ONLY!) pass 3.13M LP on L=7 & L=6?
  2. SAT-synthesize `L = 7` `q2(a6) mod 8` (6 inputs, 64 rows, 3 outputs -> +2 ANDs borrow!)
     AND check if a <= 5-wire-pebble `q3(a5) mod 16` exists!
  3. SAT-synthesize `L = 6` `LIFT.populate(C[2..4])` on (a4..a0, c1, c10) [73 care rows, k=6..8]!
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np

HERE = Path(__file__).resolve().parent
ARCH = HERE.parent
SKIP = ARCH / "council58" / "skip"
PAIRCOST = ARCH / "paircost"
for _p in (SKIP / "vendor", SKIP, PAIRCOST, HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import phase1_screen as ps
import phase1_deep as pd
import pairroute
from synth_l7_rec_and_m5 import solve_mc_multivalid, eval_sol, fmt_sol
from synth_l7_lift_recover import solve_mc_bounded


def main():
    t0 = time.time()
    # 1. Test 7-AND `m5_7and_fix` on L=7 and L=6!
    target, tol = ps.load_ref()
    x = np.arange(1, ps.MAX_X + 1, dtype=np.int64)
    off = ps.offset(x)
    k, n, q, d, delta = ps.norm_root_m7(x)
    code_k = np.array([0, 1, 2], dtype=np.int64)[np.maximum(0, k - 7)]
    D5, _ = pd.div1_lin_tuned(q, delta, 18, 5, "dm1", "1ms")
    P17_raw, _ = pd.div2_lin_tuned(q, D5, 19, 18, 1, "mux", "1ms", 17)
    P17 = P17_raw ^ code_k

    print("=== 1. 7-AND `m5_7and_fix` (31/32 bins EXACT!) ON L=7 AND L=6 (D2_m17 487 T) ===", flush=True)
    for L in (7, 6):
        B = 19 - L; half = 1 << (B - 1)
        t = np.arange(-half, half, dtype=np.int64)
        s = (t < 0).astype(np.int64); sgn = 1 - 2 * s
        mag = np.where(t < 0, ~t, t)
        def zb(i): return s if i == 1 else (~t >> (B - i)) & 1
        S_eq = {}
        for sv in range(3, 16):
            plist = [1 - (zb(i) ^ zb(sv - i)) for i in range(1, B + 1) if i < sv - i <= B]
            S_eq[sv] = sum(plist) if plist else np.zeros_like(t)
        S_int = np.zeros_like(t)
        for sv in range(3, 12): S_int += S_eq[sv] << (11 - sv)
        q16_s15 = 48 * S_int + 24 * S_eq[12] + 12 * S_eq[13] + 6 * S_eq[14] + 3 * S_eq[15]
        q16_s15 -= int(q16_s15[half])

        A = (mag >> (B - 2)) & 1; Bb = (mag >> (B - 3)) & 1
        D_b = (mag >> (B - 4)) & 1; E = (mag >> (B - 5)) & 1; F = (mag >> (B - 6)) & 1
        ab = A & Bb; u = A ^ Bb ^ ab; ud = u & D_b; ue = u & E; ad = A & D_b; abd = ab & D_b; w = ab ^ ad ^ abd
        m5_7fix = 3 * A + 6 * ab + ud + ue + ad + 3 * abd + (w & E) + (w & F)
        hp = (q16_s15 + 8 * sgn * m5_7fix + 6) >> 4
        idx_top = (260615 >> L) + half
        print(f"  L={L} m5_7fix: h[0]={hp[half]} h[top]={hp[idx_top]} min={hp.min()}", flush=True)
        T = P17 >> L; H = P17 + hp[T + half]
        U = (H << 1) | (T & 1)
        y0, _ = ps.skip_main(q, U); w0 = pairroute.observable(y0, k)
        y1, _ = ps.skip_main(q, U ^ 1); w1 = pairroute.observable(y1, k)
        e0 = ((w0.astype(np.uint64) << 28) + (off.astype(np.uint64) << 61) - target).view(np.int64)
        e1 = ((w1.astype(np.uint64) << 28) + (off.astype(np.uint64) << 61) - target).view(np.int64)
        med = int(np.median(e0))
        wb = np.where(np.abs(e1 - med) < np.abs(e0 - med), w1, w0)
        mr, ch, _ = ps.solve_lp_exact(wb, off, target, tol, 33)
        print(f"  L={L} s15 + m5_7fix [D2_m17 487.0T]: R33 = {mr/1e6:+6.1f}M ({ch:5.1f}T) | F+Ph = {487.0+ch:6.1f}T!", flush=True)

        if L == 7:
            hp7_win = hp

    # 2. Check L = 7 LIFT.populate & RECOVER(c1) specifically for our EXACT `hp7_win` (`s15 + m5_7fix`)!!
    print("\n=== 2. VERIFY L = 7 5-AND LIFT.populate & SAT RECOVER(c1) ON EXACT `s15 + m5_7fix` ===", flush=True)
    L = 7; half = 2048
    P = np.arange(-262144, 262144, dtype=np.int64)
    To = P >> L; Lin = P & 127; h = hp7_win[To + half]; H = P + h
    reach = (H >= -262144) & (H < 262144) & ((H ^ P) >= 0)
    S = Lin[reach] + h[reach]; C = S >> L; Lo = S & 127
    Tn = To[reach] + C
    mo = np.where(To[reach] < 0, ~To[reach], To[reach]); mn = np.where(Tn < 0, ~Tn, Tn)
    c0 = C & 1; c1 = (C >> 1) & 1; C2 = C >> 2
    l6 = (Lo >> 6) & 1; l5 = (Lo >> 5) & 1

    # Check if our 5-AND POP_GATES from verify_l7_lift_recover_tape works on hp7_win too!
    ao4 = mo >> 7; an4 = mn >> 7
    tab4 = np.full(64, -1, dtype=np.int64)
    ok4 = True
    for a4 in (ao4, an4):
        for kv, cv in zip((a4 << 2) | (c1 << 1) | c0, C2):
            if tab4[kv] == -1: tab4[kv] = cv
            elif tab4[kv] != cv: ok4 = False; break
    print(f"  L=7 (A4, c1, c0) -> (C3, C2) on s15+m5_7fix: EXACT={ok4} (care={int(np.sum(tab4>=0))}/64)", flush=True)

    # Synthesize 5-AND POP on hp7_win!
    ks = np.where(tab4 >= 0)[0]
    X4 = np.column_stack([((ks >> b) & 1) for b in (5, 4, 3, 2, 1, 0)]).astype(np.uint8)
    Y4 = np.column_stack([((tab4[ks] >> 1) & 1), (tab4[ks] & 1)]).astype(np.uint8)
    sol_p, sat_p, dt_p = solve_mc_bounded(X4, Y4, 5, conf_limit=200000)
    print(f"  L=7 LIFT.populate k=5 on s15+m5_7fix: sat={sat_p} ({dt_p:.2f}s)", flush=True)
    if sat_p is True:
        print(fmt_sol(sol_p, ["a3", "a2", "a1", "a0", "c1", "c0"], ["C3", "C2"]), flush=True)

    # Check L=7 RECOVER(c1) via q2(a6) mod 8 (6 inputs -> 3 outputs, +2 ANDs borrow!)
    a6 = mn >> 5; b2 = l6 + 2 * c0
    valid6 = np.ones((64, 8), dtype=bool)
    for r in range(8):
        ok = (((r - b2) >> 2) & 1) == c1
        valid6[a6[~ok], r] = False
    print(f"  L=7 q2(a6) mod 8 valid: {int(np.sum(np.any(valid6, axis=1)))}/64 (mean={valid6.sum(1).mean():.2f})", flush=True)
    X6 = np.column_stack([((np.arange(64) >> b) & 1) for b in (5, 4, 3, 2, 1, 0)]).astype(np.uint8)
    for k_and in (5, 6, 7):
        sol6, sat6, dt6 = solve_mc_multivalid(X6, valid6, k_and, conf_limit=150000)
        print(f"  L=7 RECOVER q2(a6) k={k_and}: sat={sat6} ({dt6:.2f}s)", flush=True)
        if sat6 is True:
            Yg = eval_sol(sol6, X6); qv = Yg[:, 0] + 2 * Yg[:, 1] + 4 * Yg[:, 2]
            e = int(np.sum((((qv[a6] - b2) >> 2) & 1) != c1))
            print(f"    VERIFIED errs={e}! (+2 ANDs borrow -> TOTAL {k_and+2} ANDs = {k_and+2}.00 T!!)", flush=True)
            print(fmt_sol(sol6, ["a5", "a4", "a3", "a2", "a1", "a0"], ["q0", "q1", "q2"]), flush=True)
            break

    # Also check L=7 RECOVER(c1) via q3(a5) mod 16 on exact hp7_win!
    a5 = mn >> 6; b3 = l5 + 2 * l6 + 4 * c0
    valid5 = np.ones((32, 16), dtype=bool)
    for r in range(16):
        ok = (((r - b3) >> 3) & 1) == c1
        valid5[a5[~ok], r] = False
    print(f"  L=7 q3(a5) mod 16 valid: {int(np.sum(np.any(valid5, axis=1)))}/32 (mean={valid5.sum(1).mean():.2f})", flush=True)

    print(f"\nDone in {time.time()-t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
