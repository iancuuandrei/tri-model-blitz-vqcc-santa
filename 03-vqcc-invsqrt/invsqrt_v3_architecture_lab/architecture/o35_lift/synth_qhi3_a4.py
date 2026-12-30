# SPDX-License-Identifier: Apache-2.0
"""Exact synthesis search for:
  1. L=7 (j61_L7_h5_4q2and_Hge0_cap60): q_hi3 = (C >> 3) mod 4 [2 bits: h0, h1] on (A4[0..3], c1, c2) [6 vars, 39 care pts, BOTH-SIDES, NO s!]
     AND check exact bipolar / cofactor / XOR-AND DAG minimum AND count!
  2. L=7: q0 = C[2] ALONE on (s, A5_old, c0, c1) AND (A6, c0, c1) [BOTH-SIDES]!
  3. L=6 (j61_L6_h6_4q2and_Hge0_cap60 & p0.npy): q_hi3 = (q >> 3) mod 8 on (A5[0..4], c1, c2) [7 vars, 81 care pts, BOTH-SIDES, NO s!]
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[_v] = "1"

import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
COUNCIL = ROOT / "council58"
CURVE = ROOT / "o35_curve"
SHORT = ROOT / "neon58_short"
sys.path.insert(0, str(COUNCIL))
sys.path.insert(0, str(COUNCIL / "engine"))
sys.path.insert(0, str(SHORT))
sys.path.insert(0, str(CURVE))

from verify_full_domain_taps import load_front_db
from logic import factors


def pack_bits(arr):
    v = 0
    for i, b in enumerate(arr):
        if b: v |= (1 << i)
    return v


def gf2_solve(basis, target, mask):
    piv = {}
    for i, v in enumerate(basis):
        x = v & mask; cm = 1 << i
        while x:
            b = x.bit_length() - 1
            if b not in piv: piv[b] = (x, cm); break
            px, pm = piv[b]; x ^= px; cm ^= pm
    x = target & mask; am = 0
    while x:
        b = x.bit_length() - 1
        if b not in piv: return None
        px, pm = piv[b]; x ^= px; am ^= pm
    return am


def min_deg_anf(inps, target, mask):
    n = len(inps)
    cols = [mask]; names = [()]
    for deg in range(1, n + 1):
        from itertools import combinations
        for comb in combinations(range(n), deg):
            v = mask
            for i in comb: v &= inps[i]
            cols.append(v); names.append(comb)
        am = gf2_solve(cols, target, mask)
        if am is not None:
            terms = [names[i] for i in range(len(cols)) if (am >> i) & 1]
            return deg, terms
    return None, None


def exact_bipolar_qhi3_l7(H7, p7):
    T = p7 >> 7; L = p7 & 127
    h = H7[T + 4096]; C = (L + h) >> 7; T_new = T + C
    M = np.where(T < 0, ~T, T); Mn = np.where(T_new < 0, ~T_new, T_new)
    A4o, A4n = M >> 8, Mn >> 8
    c12 = (C >> 1) & 3
    q3 = C >> 3  # in 0..4!

    # Print exact truth table by A4 = 0..15!
    print("=== L=7 (j61_L7_h5_4q2and_Hge0_cap60) q_hi3 = C >> 3 by A4 (0..15) [BOTH SIDES, NO s!] ===")
    keys = np.r_[(A4o << 2) | c12, (A4n << 2) | c12]
    vals = np.r_[q3, q3]
    o = np.argsort(keys, kind="mergesort")
    assert not np.any((keys[o[1:]] == keys[o[:-1]]) & (vals[o[1:]] != vals[o[:-1]])), "CONFLICT!"
    uk, idx = np.unique(keys, return_index=True)
    qu = vals[idx]
    tbl = {}
    for k, v in zip(uk, qu):
        tbl[(int(k >> 2), int(k & 3))] = int(v)
    for av in range(16):
        row = [tbl.get((av, c), None) for c in range(4)]
        cmin = min(int(C[A4o == av].min()), int(C[A4n == av].min())) if np.any(A4o == av) else -1
        cmax = max(int(C[A4o == av].max()), int(C[A4n == av].max())) if np.any(A4o == av) else -1
        print(f"  A4={av:2d} ({av:04b}) C=[{cmin:2d},{cmax:2d}]  q3(c12=0,1,2,3) = {row}")

    # Check exact 2-output DAG for (h0 = q3&1, h1 = (q3>>1)&1) on (a0, a1, a2, a3, c1, c2)!
    # Notice: q3 == 4 ONLY at A4=15, c12=0 -> h2 = a3 & a2 & ~h1 (actually a3 & a2 & a1 & a0 & ~c2 & ~c1, or a3 & a2 & ~h1)!
    # Check if h2 == a3 & a2 & ~h1 holds on ALL 39 care points:
    h0_arr = qu & 1
    h1_arr = (qu >> 1) & 1
    h2_arr = (qu >> 2) & 1
    a3_u = (uk >> 5) & 1; a2_u = (uk >> 4) & 1; a1_u = (uk >> 3) & 1; a0_u = (uk >> 2) & 1
    c2_u = (uk >> 1) & 1; c1_u = uk & 1
    assert np.array_equal(h2_arr, a3_u & a2_u & (1 - h1_arr)), "h2 identity failed!"
    print("  VERIFIED: q_hi3[2] == a3 & a2 & ~q_hi3[1] on ALL 39 care points!")

    # Check min algebraic degree of h0 and h1 on (c1, c2, a0, a1, a2, a3)!
    care = (1 << len(uk)) - 1
    inps6 = [pack_bits(((uk >> b) & 1) != 0) for b in range(6)]  # 0:c1, 1:c2, 2:a0, 3:a1, 4:a2, 5:a3
    names6 = ["c1", "c2", "a0", "a1", "a2", "a3"]
    h0_p = pack_bits(h0_arr != 0)
    h1_p = pack_bits(h1_arr != 0)
    for nm, tp in [("h0", h0_p), ("h1", h1_p), ("h0^h1", h0_p ^ h1_p)]:
        d, terms = min_deg_anf(inps6, tp, care)
        t_str = " ^ ".join("1" if not t else "&".join(names6[i] for i in t) for t in terms)
        print(f"  {nm:5s} min_deg={d}: {t_str}")

    # CHECK COFACTOR BY a3 (top bit of A4!):
    # When a3 = 0 (A4 = 0..7): C in [0, 8]! Look at the table above!
    #   q3 = C >> 3 is ONLY {0, 1}! So h1 = 0 ALWAYS when a3 = 0!!
    #   WAIT A SECOND!! WHEN a3 = 0, h1 == 0 ALWAYS!!
    #   SO h1 = a3 & f1(a0, a1, a2, c1, c2)!!
    m_a3_0 = care & (~inps6[5])
    m_a3_1 = care & inps6[5]
    print("\n  --- COFACTOR BY a3 (T[11]^s) ---")
    for lbl, mm in [("a3=0", m_a3_0), ("a3=1", m_a3_1)]:
        for nm, tp in [("h0", h0_p), ("h1", h1_p)]:
            d, terms = min_deg_anf(inps6[:5], tp, mm)
            t_str = " ^ ".join("1" if not t else "&".join(names6[i] for i in t) for t in terms)
            print(f"    [{lbl}] {nm}: deg={d} -> {t_str}")

    # Check if h1 = a3 & (deg<=2 in a0,a1,a2,c1,c2)!!
    # And check EXACT 2-gate / 3-gate / 4-gate joint XOR-AND DAG search for (h0, h1)!!
    print("\n  --- EXACT SMALL-DAG SEARCH FOR (h0, h1) ON (c1, c2, a0, a1, a2, a3) ---")
    # Build all 128 affine masks over (1, c1, c2, a0, a1, a2, a3):
    base7 = [care] + inps6
    aff = []
    for m in range(1, 128):
        v = 0
        for i in range(7):
            if (m >> i) & 1: v ^= base7[i]
        aff.append((m, v))

    def fmt_aff(m, extras=None):
        ps = []
        if m & 1: ps.append("1")
        for i in range(6):
            if (m >> (i + 1)) & 1: ps.append(names6[i])
        if extras:
            for i, en in enumerate(extras):
                if (m >> (7 + i)) & 1: ps.append(en)
        return "(" + "^".join(ps) + ")" if len(ps) > 1 else (ps[0] if ps else "0")

    # Find ALL 2-AND solutions for h1 alone (or 1-AND for h1 if deg<=2 on a3=1!):
    # Wait: if h1 on a3=1 has deg=2, then h1 = a3 & (linear ^ (L1 & R1)) = (a3 & linear) ^ (a3 & L1 & R1) -> ONLY 2 ANDs!!
    # Let's check ALL 1-AND pairs g1 = L1 & R1 that make h1 solvable with 1 more AND (total 2 ANDs for h1!),
    # AND check how many MORE ANDs h0 needs once h1's ANDs exist!!
    # First: check 1-AND solvability of h1_a31 (on m_a3_1) and h0_a30 (on m_a3_0) and h0_a31 (on m_a3_1)!
    for lbl, mm, tp in [("h1|a3=1", m_a3_1, h1_p), ("h0|a3=0", m_a3_0, h0_p), ("h0|a3=1", m_a3_1, h0_p)]:
        base6 = [mm] + [v & mm for v in inps6[:5]]
        found = []
        for mL in range(1, 64):
            vL = 0
            for i in range(6):
                if (mL >> i) & 1: vL ^= base6[i]
            if vL == 0 or vL == mm: continue
            am = gf2_solve(base6, tp, mm ^ vL)
            if am is None: continue
            A = 0
            for i in range(6):
                if (am >> i) & 1: A ^= base6[i]
            bm = gf2_solve(base6, tp ^ A, vL)
            if bm is not None:
                found.append((mL, bm, am))
        print(f"    {lbl}: 1-AND solvable? {len(found) > 0} (count={len(found)})")
        for mL, bm, am in found[:3]:
            print(f"      {fmt_aff(am)} ^ ({fmt_aff(mL)} & {fmt_aff(bm)})")

    # Search 3-AND and 4-AND joint DAGs for (h0, h1) using beam/branch-and-bound on GF(2) rank!
    # First, collect ALL candidate 1st AND gates g1 = (L & R) over base7, deduplicated by value on `care`:
    seen_p = set()
    prods1 = []
    for i in range(len(aff)):
        m1, v1 = aff[i]
        if v1 == 0 or v1 == care: continue
        for j in range(i + 1, len(aff)):
            m2, v2 = aff[j]
            if v2 == 0 or v2 == care: continue
            p = v1 & v2
            if p not in seen_p and gf2_solve(base7, p, care) is None:
                seen_p.add(p)
                prods1.append((p, m1, m2))
    print(f"    Distinct nontrivial degree-2 products over 6 vars: {len(prods1)}")

    # Helper: check if target `tp` is 1-AND solvable given current basis `cur` (returns (mL, bm, am) or None)
    def one_and_solve(cur, tp, mask):
        k = len(cur)
        # Enumerate linear combos of cur: for k <= 10 (<= 1024) super fast!
        vals_lin = [0] * (1 << k)
        for i in range(k):
            bit = 1 << i
            vi = cur[i]
            for m in range(bit):
                vals_lin[m | bit] = vals_lin[m] ^ vi
        # Check if already linear:
        am0 = gf2_solve(cur, tp, mask)
        if am0 is not None:
            return (0, 0, am0)
        for mL in range(1, 1 << k):
            vL = vals_lin[mL]
            if vL == 0 or vL == mask: continue
            am = gf2_solve(cur, tp, mask ^ vL)
            if am is None: continue
            A = vals_lin[am]
            bm = gf2_solve(cur, tp ^ A, vL)
            if bm is not None:
                return (mL, bm, am)
        return None

    # Check if h1 is 2-AND solvable (1 gate from prods1 + 1 more AND)!
    h1_2and = []
    for p1, m1, m2 in prods1:
        res = one_and_solve(base7 + [p1], h1_p, care)
        if res is not None:
            h1_2and.append((p1, m1, m2, res))
    print(f"    h1 2-AND solutions: {len(h1_2and)}")
    for p1, m1, m2, (mL, bm, am) in h1_2and[:5]:
        print(f"      g1 = {fmt_aff(m1)} & {fmt_aff(m2)};  h1 = {fmt_aff(am, ['g1'])} ^ ({fmt_aff(mL, ['g1'])} & {fmt_aff(bm, ['g1'])})")

    # For each h1 2-AND solution (which gives basis base7 + [g1, g2] where h1 is linear in [base7, g1, g2]!),
    # check if h0 is 1-AND solvable (TOTAL 3 ANDs for BOTH h0 and h1!!) OR 2-AND solvable (TOTAL 4 ANDs!!)!
    hits3 = []
    for p1, m1, m2, (mL, bm, am) in h1_2and:
        cur = base7 + [p1]
        vL = 0; vR = 0
        for i in range(len(cur)):
            if (mL >> i) & 1: vL ^= cur[i]
            if (bm >> i) & 1: vR ^= cur[i]
        p2 = vL & vR
        res0 = one_and_solve(cur + [p2], h0_p, care)
        if res0 is not None:
            hits3.append((m1, m2, (mL, bm, am), res0))
    print(f"    JOINT (h0, h1) 3-AND solutions: {len(hits3)}")
    for m1, m2, r1, r0 in hits3[:5]:
        print(f"      3-AND HIT!! g1={fmt_aff(m1)}&{fmt_aff(m2)}, h1={r1}, h0={r0}")

    if not hits3 and h1_2and:
        # Check 4-AND solutions: pick top h1_2and, try adding a 3rd AND g3 (from prods1 or involving g1/g2) and check if h0 is 1-AND solvable!
        print("    Checking 4-AND joint (h0, h1) solutions...")
        hits4 = []
        # Also check h0 2-AND solutions directly!
        h0_2and = []
        for p1, m1, m2 in prods1:
            res = one_and_solve(base7 + [p1], h0_p, care)
            if res is not None:
                h0_2and.append((p1, m1, m2, res))
        print(f"    h0 2-AND solutions: {len(h0_2and)}")
        for p1, m1, m2, (mL, bm, am) in h0_2and[:5]:
            print(f"      g1 = {fmt_aff(m1)} & {fmt_aff(m2)};  h0 = {fmt_aff(am, ['g1'])} ^ ({fmt_aff(mL, ['g1'])} & {fmt_aff(bm, ['g1'])})")

        # If both h1 and h0 have 2-AND solutions, that's ALREADY <= 4 ANDs TOTAL!!
        # Check if they share g1 (would be 3 ANDs, already checked!) or if 4 ANDs works with ONLY 1 temp wire (h1 uses g1 -> h1, erase g1, h0 uses g2 -> h0, erase g2 = ONLY 3 WIRES TOTAL!!)!
        if h1_2and and h0_2and:
            print("    OMG!! BOTH h1 AND h0 ARE INDEPENDENTLY 2-AND SOLVABLE -> TOTAL 4 ANDs, PEAK ONLY 1 TEMP WIRE!!")
        else:
            # Check 4-AND joint from first 30 h1_2and + prods1:
            for p1, m1, m2, (mL, bm, am) in h1_2and[:30]:
                cur = base7 + [p1]
                vL = 0; vR = 0
                for i in range(len(cur)):
                    if (mL >> i) & 1: vL ^= cur[i]
                    if (bm >> i) & 1: vR ^= cur[i]
                p2 = vL & vR
                cur2 = cur + [p2]
                for p3, n1, n2 in prods1[:300]:
                    res0 = one_and_solve(cur2 + [p3], h0_p, care)
                    if res0 is not None:
                        hits4.append((m1, m2, (mL, bm, am), n1, n2, res0))
                        break
                if len(hits4) >= 3: break
            print(f"    4-AND joint hits found (sample): {len(hits4)}")
            for x in hits4[:3]:
                print("     ", x)


def main():
    db7 = load_front_db("j6_1")
    p7 = np.unique(db7["p"].astype(np.int64))
    H7 = np.load(CURVE / "H_j61_L7_h5_4q2and_Hge0_cap60.npy")
    exact_bipolar_qhi3_l7(H7, p7)

if __name__ == "__main__":
    main()
