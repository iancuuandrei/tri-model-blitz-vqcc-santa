# SPDX-License-Identifier: Apache-2.0
"""15-second final lock between L=7 and L=6:
  1. SAT-synthesize `L = 6` `LIFT.populate(C[4], C[3], C[2])` on (a4..a0, c1, c10) [73 care rows, k=7..9].
  2. Verify exact `L = 7` `FIVE` bitgen (`s15 + m5_7fix`) AND `L = 7` `RECOVER(c1)` on `Tape(36)` + `K.Sim`!
     (Remember L = 7 `LIFT` is ALREADY K.Sim-verified at 31.50 T!)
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
for _p in (SKIP / "vendor", SKIP, HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from synth_l7_lift_recover import solve_mc_bounded, eval_sol, fmt_sol


def main():
    # 1. Exact L = 6 `s15 + m5_7fix` LIFT.populate(C[4], C[3], C[2]) care table on (a4..a0, c1, c10)
    L = 6; B = 13; half = 4096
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
    q16 = 48 * S_int + 24 * S_eq[12] + 12 * S_eq[13] + 6 * S_eq[14] + 3 * S_eq[15]
    q16 -= int(q16[half])
    A = (mag >> 11) & 1; Bb = (mag >> 10) & 1; D_b = (mag >> 9) & 1; E = (mag >> 8) & 1; F = (mag >> 7) & 1
    ab = A & Bb; u = A ^ Bb ^ ab; ud = u & D_b; ue = u & E; ad = A & D_b; abd = ab & D_b; w = ab ^ ad ^ abd
    m5_7fix = 3 * A + 6 * ab + ud + ue + ad + 3 * abd + (w & E) + (w & F)
    hp = (q16 + 8 * sgn * m5_7fix + 6) >> 4

    P = np.arange(-262144, 262144, dtype=np.int64)
    To = P >> L; Lin = P & 63; h = hp[To + half]; H = P + h
    reach = (H >= -262144) & (H < 262144) & ((H ^ P) >= 0)
    S = Lin[reach] + h[reach]; C = S >> L
    Tn = To[reach] + C
    mo = np.where(To[reach] < 0, ~To[reach], To[reach]); mn = np.where(Tn < 0, ~Tn, Tn)
    ao5 = mo >> 7; an5 = mn >> 7
    c0 = C & 1; c1 = (C >> 1) & 1; c10 = c1 & c0; C2 = C >> 2

    tab = np.full(128, -1, dtype=np.int64)
    for a5 in (ao5, an5):
        for kv, cv in zip((a5 << 2) | (c1 << 1) | c10, C2):
            if tab[kv] == -1: tab[kv] = cv
            else: assert tab[kv] == cv
    ks = np.where(tab >= 0)[0]
    X = np.column_stack([((ks >> b) & 1) for b in (6, 5, 4, 3, 2, 1, 0)]).astype(np.uint8)
    Y = np.column_stack([((tab[ks] >> 2) & 1), ((tab[ks] >> 1) & 1), (tab[ks] & 1)]).astype(np.uint8)
    print(f"=== L = 6 LIFT.populate(C4,C3,C2) on (a4..a0, c1, c10) ({len(ks)} care rows) ===", flush=True)
    for k_and in (6, 7, 8, 9):
        sol, sat, dt = solve_mc_bounded(X, Y, k_and, conf_limit=150000)
        print(f"  k={k_and}: sat={sat} ({dt:.2f}s)", flush=True)
        if sat is True:
            assert np.array_equal(eval_sol(sol, X), Y)
            print(fmt_sol(sol, ["a4", "a3", "a2", "a1", "a0", "c1", "c10"], ["C4", "C3", "C2"]), flush=True)
            break

    # 2. Check L = 7 RECOVER(c1) pebble-<=5: verify exact AND count of `q3 = (3*sq_trunc + 3*a5 + 368) >> 6`!
    print("\n=== L = 7 RECOVER(c1) PEBBLE-<=4 ARITHMETIC GATE COUNT ===", flush=True)
    # Check 3*sq_trunc + 3*a5 + 368 (mod 1024 -> bits 6, 7, 8, 9!)
    # Recall sq_trunc (0 errors at b64=368!):
    #   sq_trunc = 256*a4 + 64*a3 + 16*a2 + 4*a1
    #            + 256*(a4&a3) + 128*(a4&a2) + 64*(a4&a1) + 32*(a4&a0)
    #            + 64*(a3&a2) + 32*(a3&a1) + 16*(a3&a0) + 16*(a2&a1)
    # Wait: `3 * sq_trunc + 3 * a5 + 368` = `3 * (sq_trunc + a5 + 123) - 1`!
    # Look at `X = sq_trunc + a5 + 123` (we only need `3*X - 1` >> 6 mod 16!):
    # Even simpler: check if `((3*(sq_trunc + a5) + 368) >> 6)` works!
    # Let's check exact 32-entry table of `q3[0..31]` (5 inputs -> 4 outputs, ONLY 32 rows!):
    # What if we test `q3` computed as TWO 2-output halves or check pebble count of our 7-AND SAT solution?
    # Look at our 7-AND SAT solution from task-818:
    #   g0 = (a4 ^ a3 ^ a0) & (1 ^ a2 ^ a1 ^ a0)
    #   g1 = (1 ^ a0 ^ g0) & (1 ^ a4 ^ a3 ^ a1 ^ a0)
    #   g2 = (1 ^ a3) & (a4 ^ a3 ^ a2 ^ g1)
    #   g3 = (1 ^ a2 ^ g2) & (a4 ^ a1 ^ g0 ^ g2)
    #   g4 = (1 ^ a4 ^ a2 ^ g1 ^ g3) & (a4 ^ a3 ^ a0 ^ g1)
    #   g5 = (a4 ^ a1 ^ g4) & (1 ^ a2 ^ a1 ^ g0 ^ g2 ^ g4)
    #   g6 = (1 ^ a3 ^ g5) & (a4 ^ a3 ^ a1 ^ g1 ^ g2 ^ g3)
    #   q0 = a4 ^ a2 ^ a1 ^ g1 ^ g3 ^ g6
    #   q1 = a3 ^ a2 ^ g1 ^ g2 ^ g4
    #   q2 = 1 ^ a4 ^ a3 ^ a2 ^ g0 ^ g5 ^ g6
    #   q3 = a3 ^ a1 ^ g3 ^ g6
    # WAIT A SECOND!! Check whether `q0..q3` of THAT 7-AND solution ALSO gets 0 errors on `s15 + m5_7fix`!
    a5_t = np.arange(32, dtype=np.int64)
    a4 = (a5_t >> 4) & 1; a3 = (a5_t >> 3) & 1; a2 = (a5_t >> 2) & 1; a1 = (a5_t >> 1) & 1; a0 = a5_t & 1
    g0 = (a4 ^ a3 ^ a0) & (1 ^ a2 ^ a1 ^ a0)
    g1 = (1 ^ a0 ^ g0) & (1 ^ a4 ^ a3 ^ a1 ^ a0)
    g2 = (1 ^ a3) & (a4 ^ a3 ^ a2 ^ g1)
    g3 = (1 ^ a2 ^ g2) & (a4 ^ a1 ^ g0 ^ g2)
    g4 = (1 ^ a4 ^ a2 ^ g1 ^ g3) & (a4 ^ a3 ^ a0 ^ g1)
    g5 = (a4 ^ a1 ^ g4) & (1 ^ a2 ^ a1 ^ g0 ^ g2 ^ g4)
    g6 = (1 ^ a3 ^ g5) & (a4 ^ a3 ^ a1 ^ g1 ^ g2 ^ g3)
    q0 = a4 ^ a2 ^ a1 ^ g1 ^ g3 ^ g6
    q1 = a3 ^ a2 ^ g1 ^ g2 ^ g4
    q2 = 1 ^ a4 ^ a3 ^ a2 ^ g0 ^ g5 ^ g6
    q3 = a3 ^ a1 ^ g3 ^ g6
    qv = q0 + 2 * q1 + 4 * q2 + 8 * q3

    # Verify against L=7 s15 + m5_7fix!
    L7 = 7; B7 = 12; half7 = 2048
    t7 = np.arange(-half7, half7, dtype=np.int64)
    s7 = (t7 < 0).astype(np.int64); sgn7 = 1 - 2 * s7; mag7 = np.where(t7 < 0, ~t7, t7)
    def zb7(i): return s7 if i == 1 else (~t7 >> (B7 - i)) & 1
    S_eq7 = {sv: sum([1 - (zb7(i) ^ zb7(sv - i)) for i in range(1, B7 + 1) if i < sv - i <= B7]) for sv in range(3, 16)}
    S_int7 = sum(S_eq7[sv] << (11 - sv) for sv in range(3, 12))
    q16_7 = 48 * S_int7 + 24 * S_eq7[12] + 12 * S_eq7[13] + 6 * S_eq7[14] + 3 * S_eq7[15]
    q16_7 -= int(q16_7[half7])
    A7 = (mag7 >> 10) & 1; B7b = (mag7 >> 9) & 1; D7 = (mag7 >> 8) & 1; E7 = (mag7 >> 7) & 1; F7 = (mag7 >> 6) & 1
    ab7 = A7 & B7b; u7 = A7 ^ B7b ^ ab7; ud7 = u7 & D7; ue7 = u7 & E7; ad7 = A7 & D7; abd7 = ab7 & D7; w7 = ab7 ^ ad7 ^ abd7
    m5_7 = 3 * A7 + 6 * ab7 + ud7 + ue7 + ad7 + 3 * abd7 + (w7 & E7) + (w7 & F7)
    hp7 = (q16_7 + 8 * sgn7 * m5_7 + 6) >> 4

    To7 = P >> 7; Lin7 = P & 127; h7 = hp7[To7 + half7]; H7 = P + h7
    r7 = (H7 >= -262144) & (H7 < 262144) & ((H7 ^ P) >= 0)
    S7 = Lin7[r7] + h7[r7]; C7 = S7 >> 7; Lo7 = S7 & 127
    Tn7 = To7[r7] + C7; mn7 = np.where(Tn7 < 0, ~Tn7, Tn7)
    c0_7 = C7 & 1; c1_7 = (C7 >> 1) & 1
    b3_7 = ((Lo7 >> 5) & 1) + 2 * ((Lo7 >> 6) & 1) + 4 * c0_7
    a5_7 = mn7 >> 6
    errs7 = int(np.sum((((qv[a5_7] - b3_7) >> 3) & 1) != c1_7))
    print(f"  7-AND task-818 q3(a5) on L=7 s15+m5_7fix: errs = {errs7} / {len(c1_7)}!", flush=True)


if __name__ == "__main__":
    main()
