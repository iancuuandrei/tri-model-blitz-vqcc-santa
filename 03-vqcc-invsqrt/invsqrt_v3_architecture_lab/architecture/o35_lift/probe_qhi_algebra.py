# SPDX-License-Identifier: Apache-2.0
"""Deep algebraic analysis of q_hi (LIFT) and H_approx (RECOVER) for m=6, Q35."""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[_v] = "1"

import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
COUNCIL = ROOT / "council58"
sys.path.insert(0, str(COUNCIL))
sys.path.insert(0, str(COUNCIL / "engine"))
sys.path.insert(0, str(ROOT / "neon58_short"))

from short_audit import formula

def main():
    t_all, sq, c3 = formula(0)
    c_cap = np.minimum(c3, 60)
    H = ((sq + c_cap + 1) & ~1) >> 1

    db = np.load(COUNCIL / "p0.npy", mmap_mode="r")
    p_u = np.unique(db["p"].astype(np.int64))
    T = p_u >> 6
    L = p_u & 63
    h = H[T + 8192]
    q = (L + h) >> 6
    L_out = (L + h) & 63
    T_new = T + q
    s = (T < 0).astype(np.int64)
    M = np.where(T < 0, ~T, T)
    M_new = np.where(T_new < 0, ~T_new, T_new)

    # 1. Inspect (s, A6) buckets for LIFT!
    A6 = M >> 7  # 6 bits: 0..63
    print("=== (s, A6) BUCKETS: min(q), max(q), span ===")
    lo_tbl = np.full((2, 64), 999, dtype=np.int64)
    hi_tbl = np.full((2, 64), -999, dtype=np.int64)
    for sv in (0, 1):
        for av in range(64):
            mask = (s == sv) & (A6 == av)
            if np.any(mask):
                lo_tbl[sv, av] = q[mask].min()
                hi_tbl[sv, av] = q[mask].max()
    # Print any bucket where span == 3 or lo/hi differ between s=0 and s=1
    print("  s=0 vs s=1 bucket [min_q, max_q] (showing buckets with span>=2 or s-diff):")
    for av in range(64):
        l0, h0 = lo_tbl[0, av], hi_tbl[0, av]
        l1, h1 = lo_tbl[1, av], hi_tbl[1, av]
        # Intersection of valid g values: g must satisfy hi - 3 <= g <= lo!
        g0_lo, g0_hi = h0 - 3, l0
        g1_lo, g1_hi = h1 - 3, l1
        both_lo, both_hi = max(g0_lo, g1_lo), min(g0_hi, g1_hi)
        if av >= 45 or both_lo > both_hi:
            print(f"    A6={av:2d}: s=0:[{l0:2d},{h0:2d}] g in [{g0_lo:2d},{g0_hi:2d}] | s=1:[{l1:2d},{h1:2d}] g in [{g1_lo:2d},{g1_hi:2d}] | common=[{both_lo:2d},{both_hi:2d}] {'!!' if both_lo>both_hi else ''}")

    # 2. Check simple algebraic formulas for g(A6, s) = sum of sparse terms!
    # Notice: (A6 + 0.5)^2 / 64 = (A6^2 + A6 + 0.25) / 64!
    # Check A6^2 >> 6 vs lo_tbl, hi_tbl!
    print("\n=== CHECKING SIMPLE SQUARER FORMULAS FOR g(A6, s) ===")
    a = np.arange(64, dtype=np.int64)
    for name, fn in [
        ("A6^2 >> 6", lambda a, sv: (a * a) >> 6),
        ("(A6^2 + A6) >> 6", lambda a, sv: (a * a + a) >> 6),
        ("(A6^2 - s*?) test", lambda a, sv: (a * a + (1 - 2 * sv) * (a >> 4)) >> 6),
        ("A6*(A6+1)>>6 - sv*(a>=48)", lambda a, sv: ((a * a + a) >> 6) - sv * (a >= 48)),
        ("A6^2>>6 - sv*(a>=48)", lambda a, sv: ((a * a) >> 6) - sv * (a >= 48)),
    ]:
        ok_cnt = 0; bad_list = []
        for sv in (0, 1):
            g = fn(a, sv)
            # Need lo_tbl >= g and hi_tbl <= g + 3 (i.e. 0 <= q - g <= 3)
            bad = np.flatnonzero((lo_tbl[sv] < g) | (hi_tbl[sv] > g + 3))
            for av in bad:
                bad_list.append((sv, int(av), int(g[av]), int(lo_tbl[sv, av]), int(hi_tbl[sv, av])))
        print(f"  {name:32s}: bad (s,A6) buckets = {len(bad_list)}: {bad_list[:8]}")

    # 3. Check EXACTLY which quadratic terms of A6 (plus s) are needed to make g(A6, s) valid on ALL 128 buckets!!
    # Write A6 = 32*b5 + 16*b4 + 8*b3 + 4*b2 + 2*b1 + b0.
    # Exact A6^2 / 64 =
    #   16*b5 + 4*b4 + 1*b3 + 0.25*b2 + ...
    #   + 16*(b5&b4) + 8*(b5&b3) + 4*(b5&b2) + 2*(b5&b1) + 1*(b5&b0)
    #   + 4*(b4&b3) + 2*(b4&b2) + 1*(b4&b1) + 0.5*(b4&b0)
    #   + 1*(b3&b2) + 0.5*(b3&b1)
    # Let's test DROPPING small-weight products!!
    print("\n=== DROPPING SMALL-WEIGHT PRODUCTS FROM A6^2 / 64 ===")
    b = [(a >> i) & 1 for i in range(6)]
    # Exact integer terms of A6^2 / 64:
    # Level 0 (0 ANDs): 16*b5 + 4*b4 + b3
    # Weight 16: b5&b4 (1 AND)
    # Weight 8:  b5&b3 (1 AND)
    # Weight 4:  b5&b2 (1 AND), b4&b3 (1 AND)
    # Weight 2:  b5&b1 (1 AND), b4&b2 (1 AND)
    # Weight 1:  b5&b0 (1 AND), b4&b1 (1 AND), b3&b2 (1 AND)
    base_lin = 16 * b[5] + 4 * b[4] + b[3]
    p54 = b[5] & b[4]
    p53 = b[5] & b[3]
    p52 = b[5] & b[2]
    p43 = b[4] & b[3]
    p51 = b[5] & b[1]
    p42 = b[4] & b[2]
    p50 = b[5] & b[0]
    p41 = b[4] & b[1]
    p32 = b[3] & b[2]

    for label, expr in [
        ("4 ANDs (wt>=4): 16*p54+8*p53+4*(p52+p43)", base_lin + 16*p54 + 8*p53 + 4*(p52 + p43)),
        ("5 ANDs (+2*p51)", base_lin + 16*p54 + 8*p53 + 4*(p52 + p43) + 2*p51),
        ("6 ANDs (+2*p51+2*p42)", base_lin + 16*p54 + 8*p53 + 4*(p52 + p43) + 2*(p51 + p42)),
        ("7 ANDs (+2*(p51+p42)+p50)", base_lin + 16*p54 + 8*p53 + 4*(p52 + p43) + 2*(p51 + p42) + p50),
        ("8 ANDs (+2*(p51+p42)+p50+p41)", base_lin + 16*p54 + 8*p53 + 4*(p52 + p43) + 2*(p51 + p42) + p50 + p41),
        ("9 ANDs (all wt>=1)", base_lin + 16*p54 + 8*p53 + 4*(p52 + p43) + 2*(p51 + p42) + p50 + p41 + p32),
        # What about WITH a -s*(b5&b4) cubic correction (0 extra ANDs since p54 already exists? Wait s&p54 is 1 AND!)
        ("6 ANDs + (-s&p54)", None),
    ]:
        if expr is None:
            # test with sign term -1*(s & p54) or -1*(s & b5)
            for sname, sfn in [
                ("6 ANDs - (s&b5)", lambda sv: base_lin + 16*p54 + 8*p53 + 4*(p52 + p43) + 2*(p51 + p42) - sv*b[5]),
                ("6 ANDs - (s&p54)", lambda sv: base_lin + 16*p54 + 8*p53 + 4*(p52 + p43) + 2*(p51 + p42) - sv*p54),
                ("6 ANDs + (1-2s)*p54? no, +p54*(1-s)-?", lambda sv: base_lin + 16*p54 + 8*p53 + 4*(p52 + p43) + 2*(p51 + p42) - sv*(b[5]&b[4])),
                ("5 ANDs (no p42) - (s&p54)", lambda sv: base_lin + 16*p54 + 8*p53 + 4*(p52 + p43) + 2*p51 - sv*p54),
            ]:
                for off in range(-2, 3):
                    bad = 0
                    for sv in (0, 1):
                        g = sfn(sv) + off
                        bad += int(np.sum((lo_tbl[sv] < g) | (hi_tbl[sv] > g + 3)))
                    if bad <= 6:
                        print(f"  {sname} off={off:+d}: bad={bad}")
            continue
        best = (999, None)
        for off in range(-2, 4):
            g = expr + off
            bad0 = int(np.sum((lo_tbl[0] < g) | (hi_tbl[0] > g + 3)))
            bad1 = int(np.sum((lo_tbl[1] < g) | (hi_tbl[1] > g + 3)))
            if bad0 + bad1 < best[0]:
                best = (bad0 + bad1, (off, bad0, bad1))
        print(f"  {label:46s}: best off={best[1][0]:+d} -> bad={best[0]} (s0:{best[1][1]}, s1:{best[1][2]})")

    # 4. WAIT A SECOND! Test BOTH T_old and T_new simultaneously with A7 = M >> 6 (7 bits, NO s!)
    print("\n=== CHECKING g(A7) WORKING ON BOTH T_old AND T_new SIMULTANEOUSLY! ===")
    A7_old = M >> 6
    A7_new = M_new >> 6
    lo7 = np.full(128, 999, dtype=np.int64)
    hi7 = np.full(128, -999, dtype=np.int64)
    for A7 in (A7_old, A7_new):
        for av in range(128):
            mask = (A7 == av)
            if np.any(mask):
                lo7[av] = min(lo7[av], int(q[mask].min()))
                hi7[av] = max(hi7[av], int(q[mask].max()))
    max_sp7 = int((hi7 - lo7).max())
    print(f"  A7 (BOTH T_old and T_new combined!): max_span(q | A7) = {max_sp7} (<=3 means ONE g(A7) works on BOTH sides!!)")
    if max_sp7 <= 3:
        # Check ((a-1)^2)>>8 on BOTH sides!
        a7 = np.arange(128, dtype=np.int64)
        for c1 in range(-4, 4):
            for c0 in range(-32, 33):
                g7 = (a7 * a7 + c1 * a7 + c0) >> 8
                bad = int(np.sum((lo7 < g7) | (hi7 > g7 + 3)))
                if bad == 0:
                    print(f"    EXACT BOTH-SIDES FORMULA: (A7^2 + {c1}*A7 + {c0}) >> 8 has 0 bad buckets!")
                    break
            else:
                continue
            break

    # 5. NOW CHECK THE TRUTH TABLE COMPLEXITY OF q_hi = (q[2], q[3], q[4], q[5], q[6])!
    # Wait: how many bits of q[2..6] are ALREADY simple functions of (s, A6, q_mod4)?!
    # Let's check for EACH bit q[k] (k=2..6) what its MINIMAL variable support is!
    print("\n=== PER-BIT SUPPORT & ANF ANALYSIS OF q[2..6] ON (s, A6[0..5], c0, c1) ===")
    # Build table over (s, A6, c0, c1): 512 entries, mark care set!
    q_tbl = np.full(512, -1, dtype=np.int64)
    key512 = (s << 8) | (A6 << 2) | (q & 3)
    for k_val in np.unique(key512):
        vals = np.unique(q[key512 == k_val])
        assert len(vals) == 1
        q_tbl[k_val] = vals[0]
    care = q_tbl >= 0
    print(f"  Care set size on (s, A6, c0, c1): {np.sum(care)} / 512")
    for bit in range(2, 7):
        yb = (q_tbl >> bit) & 1
        # Check which variables are actually needed (by seeing if dropping variable v creates conflict on care set!)
        names = ["c0", "c1", "a0", "a1", "a2", "a3", "a4", "a5", "s"]
        needed = []
        for v in range(9):
            # Pair indices differing only in bit v
            idx0 = np.arange(512) & ~(1 << v)
            idx1 = idx0 | (1 << v)
            c_both = care[idx0] & care[idx1]
            if np.any(yb[idx0[c_both]] != yb[idx1[c_both]]):
                needed.append(names[v])
        cnt1 = int(np.sum(yb[care]))
        print(f"  q[{bit}]: weight={cnt1:3d}/{int(np.sum(care))}, essential vars = {needed}")

    # 6. Check g_hi (when g is chosen as a nice function of (s, A6) with 0 <= q - g <= 3)!
    # Wait: for EACH (s, A6), valid g lies in [hi_tbl - 3, lo_tbl]!
    # That's a MASSIVE amount of freedom for choosing g(s, A6)!
    # Print the width of the valid g-interval [hi - 3, lo] for each (s, A6)!
    slack = lo_tbl - (hi_tbl - 3)
    print(f"\n=== VALID g(s, A6) INTERVAL SLACK (lo - (hi-3)): min={slack.min()}, max={slack.max()}, hist={dict(zip(*np.unique(slack, return_counts=True)))} ===")
    # Check if g can be EVEN MORE CONSTRAINED: what if g is ALWAYS EVEN (g[0] == 0!!)?!
    # Wait: if g is ALWAYS EVEN, then g_lo = g & 3 is in {0, 2} (ONLY 1 BIT g[1]!!)!
    # THEN carry_2 = (q_mod4 < g_lo) = (g[1] == 1) AND (q[1] == 0) = g[1] & (~q[1]) — ONLY **ONE** AND GATE (ZERO DEPENDENCE ON q[0]!!)!!
    even_ok = True
    bad_even = []
    for sv in (0, 1):
        for av in range(64):
            gl, gh = hi_tbl[sv, av] - 3, lo_tbl[sv, av]
            # Does [gl, gh] contain an even integer?
            evens = [x for x in range(gl, gh + 1) if (x & 1) == 0]
            if not evens:
                even_ok = False
                bad_even.append((sv, av, int(gl), int(gh), int(lo_tbl[sv, av]), int(hi_tbl[sv, av])))
    print(f"  CAN g(s, A6) ALWAYS BE EVEN (so carry_2 = g[1] & ~c1 is ONLY 1 AND, independent of c0!!)? {even_ok}! bad={len(bad_even)}: {bad_even[:10]}")

    # Check if g(s, A6) can ALWAYS BE A MULTIPLE OF 4? (No, we know some buckets have span 3)
    # Check for A7 = M >> 6 (NO s, BOTH sides!!): can g(A7) ALWAYS BE EVEN?!
    bad_even7 = []
    for av in range(128):
        gl, gh = hi7[av] - 3, lo7[av]
        evens = [x for x in range(gl, gh + 1) if (x & 1) == 0]
        if not evens:
            bad_even7.append((av, int(gl), int(gh)))
    print(f"  CAN g(A7) [BOTH SIDES, NO s!] ALWAYS BE EVEN?! {len(bad_even7)==0}! bad={len(bad_even7)}: {bad_even7[:10]}")

    # Check for (s, A7) [T_old only]: can g(s, A7) ALWAYS BE EVEN?!
    lo7s = np.full((2, 128), 999, dtype=np.int64)
    hi7s = np.full((2, 128), -999, dtype=np.int64)
    for sv in (0, 1):
        for av in range(128):
            mask = (s == sv) & (A7_old == av)
            if np.any(mask):
                lo7s[sv, av] = q[mask].min()
                hi7s[sv, av] = q[mask].max()
    bad_even7s = []
    for sv in (0, 1):
        for av in range(128):
            if lo7s[sv, av] == 999: continue
            gl, gh = hi7s[sv, av] - 3, lo7s[sv, av]
            if not any((x & 1) == 0 for x in range(gl, gh + 1)):
                bad_even7s.append((sv, av, int(gl), int(gh)))
    print(f"  CAN g(s, A7_old) ALWAYS BE EVEN?! {len(bad_even7s)==0}! bad={len(bad_even7s)}: {bad_even7s[:10]}")

    # Check if q_hi = (q >> 2) on (s, A6, c0, c1) EVER depends on c0!
    # Wait: above we checked essential vars of q[2..6]!

if __name__ == "__main__":
    main()
