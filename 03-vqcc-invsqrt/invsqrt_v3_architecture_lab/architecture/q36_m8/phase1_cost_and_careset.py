# SPDX-License-Identifier: Apache-2.0
"""Phase 1 exact wire-count, adder-cost, and care-set analysis for m=8 and m=9 at Q=36."""
from __future__ import annotations

import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
SKIP = HERE.parent / "council58" / "skip"
sys.path.insert(0, str(SKIP))
sys.path.insert(0, str(SKIP / "vendor"))

import invsqrt_fc_narrow as NW
from core import Tape, ONE, row, plus
import root, norm_root


def cost_root_centre(m):
    c = Tape(36)
    X = list(range(22))
    c.reclaim(range(22, 27))  # 4 F + 1 rare live = 27 live, 9 free (same as after NORM!)
    c.tag("ROOT")
    root.st_root(c, X, m)
    c.tag("CENTRE")
    # Note: invsqrt_fc_arith.add_gidney asserts n==11 in CENTRE for m=7!
    # Check peak & cost using generic tag so add_gidney doesn't hit m=7 assert
    c.tag("CENTRE_GEN")
    root.st_centre(c, X, m)
    s = c.summary()
    return s


def adder_row_cost(L, C, fwd_n=None, has_cin=False):
    """Exact forward & reverse cost of an n-bit row with L game carries and C clean wires."""
    # In NW.fwd: n-1 carries -> (n-2) ANDs + 1 CCX = n-1 (minus free prefix)
    mv, rev_plan = NW.plan(L, C)
    return mv, rev_plan


def check_bm_and_end_caresets(m):
    """Check exact care sets for BM_HEAD (frame/SPEC) and END (recode/restore) for m=7, 8, 9!"""
    from phase1_oracle import norm_root_m, div1_m, div2_m, h_spec_m, main_m

    # Sample 400k + all boundaries + dense grid across [2^20, 2^22)
    # Actually let's just check all 3,133,452 inputs! Takes ~2s.
    x = np.arange(1, 3133452 + 1, dtype=np.int64)
    k, n, q, delta = norm_root_m(x, m)
    # Exact u_ex = round(2^27 * (c0 / sqrt(n) - 1))
    c0 = (q << (10 - m)) + (1 << (9 - m))
    u_ex = np.rint((1 << 27) * (c0 / np.sqrt(n.astype(np.float64)) - 1.0)).astype(np.int64)
    # Also perturb u by +/- 8 to be conservative for care sets!
    u_all = np.concatenate([u_ex, u_ex - 8, u_ex + 8])
    q_all = np.concatenate([q, q, q])
    v_all = q_all - (1 << m)
    d_all = 2 * q_all + 1

    # Check BM_HEAD exact steps!
    # For general m:
    #   m=7: rem0 = 2^27 + u - 3*d*2^17, steps t=16,15,14,13 (4 steps) then BM t=12..0 (13 rows), BM_TAIL j=1..7
    #        reg has 24 bits (0..23), z=reg[23]=w22.
    #        After BM_TAIL: reg[2..23] = w1..w22 (22 bits), v[0..6] = q15..q21 (7 bits).
    #   m=8: rem0 = 2^27 + u - 3*d*2^16, steps t=15,14,13,12 (4 steps) then BM t=11..0 (12 rows), BM_TAIL j=1..8
    #        reg has 23 bits (0..22), z=reg[22]=w21!
    #        After BM_TAIL: reg[2..22] = w1..w21 (21 bits), v[0..7] = q14..q21 (8 bits).
    #   m=9: rem0 = 2^27 + u - 3*d*2^15, steps t=14,13,12,11 (4 steps) then BM t=10..0 (11 rows), BM_TAIL j=1..9
    #        reg has 22 bits (0..21), z=reg[21]=w20!
    #        After BM_TAIL: reg[2..21] = w1..w20 (20 bits), v[0..8] = q13..q21 (9 bits).
    t_init = 24 - m  # m=7->17, m=8->16, m=9->15
    rem0 = (1 << 27) + u_all - 3 * d_all * (1 << t_init)
    y_all, _, w_bm = main_m(q_all, u_all, m, mux_stop=3)
    print(f"\n=== m={m} BM & END CARE SETS (with +/-8 u perturbation, w_bm={w_bm}) ===")
    print(f"  rem0 in [{rem0.min()}, {rem0.max()}], max |rem0|/(d<<{t_init}) = {np.max(np.abs(rem0) / (d_all << t_init)):.6f}")
    print(f"  y in [{y_all.min()}, {y_all.max()}] (bits: {int(y_all.max()).bit_length()})")

    # Helper to test if target bit is a deterministic function of input bit list
    def test_fn(name, inp_bits, tgt_bit):
        # Pack inputs into int
        code = np.zeros(len(tgt_bit), dtype=np.int64)
        for i, arr in enumerate(inp_bits):
            code |= (arr.astype(np.int64) & 1) << i
        pairs = np.unique((code << 1) | (tgt_bit.astype(np.int64) & 1))
        in_codes = pairs >> 1
        uniq_in, cnts = np.unique(in_codes, return_counts=True)
        conflicts = int(np.sum(cnts > 1))
        print(f"  {name:35s}: {len(inp_bits)} inputs -> {len(uniq_in):4d} care states, conflicts={conflicts}")
        return len(uniq_in), conflicts

    # Bits of v: q_{22-m} .. q_{21}, i.e., v[0] = q_{22-m}, ..., v[m-1] = q_{21}
    qbit = {22 - m + i: (v_all >> i) & 1 for i in range(m)}
    # Bits of y: w1 = bit 0 of y, ..., w25 = bit 24 of y
    wbit = {j: (y_all >> (j - 1)) & 1 for j in range(1, 26)}

    # Check BM_HEAD frame functions!
    # Trace rem after init, t = t_init-1, t_init-2, t_init-3, t_init-4
    rem = rem0.copy()
    z_pos = 30 - m  # m=7: reg[23] -> bit 23; m=8: reg[22] -> bit 22; m=9: reg[21] -> bit 21
    print(f"  BM_HEAD: reg_len={z_pos+1}, z=reg[{z_pos}], t_steps={t_init-1}..{t_init-4}")
    for step_idx, t in enumerate(range(t_init - 1, t_init - 5, -1)):
        s = (rem >= 0).astype(np.int64)
        # Note in m=7: frame16 uses v[6..3] + rem[23] -> s16 (w25?)
        # Check which bits of v + rem[z_pos] determine s!
        for n_v in (4, 5, 6):
            if n_v > m:
                continue
            inps = [qbit[21 - k] for k in range(n_v)] + [(rem >> z_pos) & 1]
            u_cnt, conf = test_fn(f"frame_t{t} (top {n_v} v + rem[{z_pos}])", inps, s)
            if conf == 0:
                break
        rem = rem - (2 * s - 1) * (d_all << t)

    # Check END recode (forward: produce high w's from v + top reg bit) and restore (inverse: restore erased v's from w's + kept v's)
    # In m=7: kept v = [q15,q16,q17] (v[0..2]), reg has w1..w22 -> need w23,w24,w25, restore q18,q19,q20,q21
    # In m=8: kept v = [q14,q15,q16] (v[0..2]), reg has w1..w21 -> need w22,w23,w24,w25, restore q17,q18,q19,q20,q21
    # In m=9: kept v = [q13,q14,q15] (v[0..2]), reg has w1..w20 -> need w21,w22,w23,w24,w25, restore q16,q17,q18,q19,q20,q21
    print("  --- END recode (forward) ---")
    if m == 8:
        test_fn("w22 from q21..q16 + w21", [qbit[21], qbit[20], qbit[19], qbit[18], qbit[17], qbit[16], wbit[21]], wbit[22])
        test_fn("w23 from q21..q17 + w22", [qbit[21], qbit[20], qbit[19], qbit[18], qbit[17], wbit[22]], wbit[23])
        test_fn("w24 from q21..q19 + w22,w23", [qbit[21], qbit[20], qbit[19], wbit[22], wbit[23]], wbit[24])
        test_fn("w25 from q21,q20,w24", [qbit[21], qbit[20], wbit[24]], wbit[25])
        print("  --- END restore (inverse) ---")
        test_fn("q17 from q16 + w19..w25", [qbit[16], wbit[19], wbit[20], wbit[21], wbit[22], wbit[23], wbit[24], wbit[25]], qbit[17])
        test_fn("q17 from q16 + w20..w25", [qbit[16], wbit[20], wbit[21], wbit[22], wbit[23], wbit[24], wbit[25]], qbit[17])
        test_fn("q18 from q17 + w20..w25", [qbit[17], wbit[20], wbit[21], wbit[22], wbit[23], wbit[24], wbit[25]], qbit[18])
        test_fn("q19 from q18 + w21..w25", [qbit[18], wbit[21], wbit[22], wbit[23], wbit[24], wbit[25]], qbit[19])
        test_fn("q20 from q18,q19 + w23..w25", [qbit[18], qbit[19], wbit[23], wbit[24], wbit[25]], qbit[20])
        test_fn("q21 from q20,w24,w25", [qbit[20], wbit[24], wbit[25]], qbit[21])
    elif m == 9:
        test_fn("w21 from q21..q15 + w20", [qbit[21], qbit[20], qbit[19], qbit[18], qbit[17], qbit[16], qbit[15], wbit[20]], wbit[21])
        test_fn("q16 from q15 + w18..w25", [qbit[15], wbit[18], wbit[19], wbit[20], wbit[21], wbit[22], wbit[23], wbit[24], wbit[25]], qbit[16])


def print_adder_table():
    print("\n=== NW.plan(L, C) EXACT ADDER REVERSE COSTS ===")
    for C in (2, 3, 4, 5, 6, 7, 8):
        parts = []
        for L in range(1, 12):
            mv, cst = NW.plan(L, C)
            if mv is not None:
                parts.append(f"L{L}:{cst:.2f}")
            else:
                parts.append(f"L{L}:---")
        print(f"  C={C}: " + "  ".join(parts))


if __name__ == "__main__":
    print_adder_table()
    for m in (7, 8, 9):
        s = cost_root_centre(m)
        print(f"\nROOT+CENTRE m={m}: {s}")
    for m in (8, 9):
        check_bm_and_end_caresets(m)
