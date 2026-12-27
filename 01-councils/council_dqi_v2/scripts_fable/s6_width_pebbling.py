# SPDX-License-Identifier: Apache-2.0
"""Q1/Q3: register lifecycle, dirty borrowing, blocked (half-GCD) pebbling and the (Q, T) frontier.

A. Register lifecycle of the row-oriented in-place chain: untouched ("borrowable dirty") qubits per step.
B. What a dirty qubit can and cannot replace (identities checked numerically) and the break-even law.
C. Blocked transfer matrices (half-GCD / Welch-Berlekamp style pebbling): T saved versus qubits spent.
D. Iso-score frontier: improvement required for 300/290/280/270B at each width, expressed against the
   measured lifting (195,344 T) and scaling-service (88,279 T) budgets of #47.

Prices are the measured #47 kernel prices; everything in C and D is a PROJECTION from those prices.
Run:  python -I -B s6_width_pebbling.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fable_common as fc
from fable_common import inv, mul

import json
import random

R0 = 1.191260464812
Q0, T0 = 889, 326578.200456
LIFT, SERVICE, SCAN = 195344, 88279, 44031          # interim ledger split from s2_ledger47.py
MUL12, MUL24, INV12 = 42, 99, 57
NODES = 35


def score(q, t):
    return R0 * q * q * t


def main():
    rng = random.Random(5)
    res = {}

    # ------------------------------------------------------------------ A. lifecycle
    print("== A. register lifecycle of the row-oriented chain (35 nodes of 24 bits, one node completed at a time)")
    print("   node i is pushed through levels 0..i-1; nodes > i still hold raw syndrome data and are not touched.")
    idle = []
    weighted = 0
    lifts = 0
    for i in range(NODES):
        untouched = 24 * (NODES - 1 - i)
        idle.append(untouched)
        weighted += untouched * i
        lifts += i
    print("   untouched qubits while node i is processed: " +
          ", ".join(f"i={i}: {idle[i]}" for i in (0, 1, 8, 17, 26, 33, 34)))
    print(f"   lift-weighted mean {weighted / lifts:.0f} qubits; minimum {min(idle)} (last node); the return mirrors this.")
    print("   Inside one primitive the supply is far larger: a GF(2^24) division touches < 100 of 889 wires.")
    print("   Supply of dirty wires is never the constraint; what a dirty wire can do is.")
    res["idle_profile"] = idle

    # ------------------------------------------------------------------ B. dirty borrowing
    print("\n== B. what a borrowed dirty word can replace")
    for _ in range(5000):
        a, b, c, g, t = (rng.randrange(4096) for _ in range(5))
        # clean: w = ab (1 product), t ^= w c (1 product), w measured (bilinear phase, 0 T)  -> 2 products
        want = t ^ mul(mul(a, b), c)
        # dirty word g: g ^= ab; t ^= g c; g ^= ab; t ^= g c  -> 4 products, g restored, no measurement allowed
        g1 = g ^ mul(a, b)
        t1 = t ^ mul(g1, c)
        g2 = g1 ^ mul(a, b)
        t2 = t1 ^ mul(g2, c)
        assert g2 == g and t2 == want
    print("   product into a dirty word used as a multiplier: 4 products instead of 2 (toggle twice, no MBUC): +84 T/use")
    print("   reciprocal into a dirty word used as a multiplier: 2 reciprocals + 2 products instead of 1 + 1: +99 T/use")
    print("   a word that must REPLACE data (in-place scaling) cannot live on a dirty wire at all;")
    print("   an HMR target cannot be dirty (measurement destroys the lender's data);")
    print("   an AND ladder on dirty wires costs 4(n-2) instead of n-1: 40 vs 11 for the 12-bit zero test.")
    per_q = T0 * (1 - ((Q0 - 1) / Q0) ** 2)
    rows = [("12-bit reciprocal output (about 230 reciprocal sites)", 12, 230, 99),
            ("10 zero-test ladder wires in the scan (4,026 cells)", 10, 4026, 29),
            ("12-bit norm word (about 150 norm sites, used twice)", 12, 150, 84)]
    print(f"   break-even: a clean qubit is worth {per_q:.1f} T; replacing c clean wires at n sites costing dT each pays")
    print("   only if n*dT < 734*c:")
    for label, c, n, dt in rows:
        print(f"     {label:55s} saves {c * per_q:8.0f} T, costs {n * dt:8d} T  -> {'loses' if n * dt > c * per_q else 'wins'}")
    res["per_qubit"] = per_q

    # ------------------------------------------------------------------ C. blocked pebbling
    print("\n== C. blocked transfer matrices (half-GCD pebbling): evaluation at fixed nodes is free, so a block of L")
    print("   levels held as an explicit 2x2 polynomial matrix acts on a later node with 2 products instead of L lifts.")
    p_lift = 47881 / 595                     # measured symmetric extract lifting per (node, level) pair
    print(f"   prices: {p_lift:.1f} T per (node, level) lift (47,881 / 595), {MUL24} T per transfer-matrix product,")
    print("   matrix = 2 columns of the backward recurrence, sum_{r<=L}(r+2) products of 42 T per column, built and")
    print("   removed once per direction; extra storage 2L words = 24L qubits on top of the heads it duplicates.")
    blocks = []
    print("     L   blocks   lift T saved   matrix T spent   net T (round trip)   extra qubits   net score change")
    for L in (2, 4, 6, 8, 12, 17):
        saved = 0.0
        spent = 0.0
        nb = 0
        k = 0
        while (k + 1) * L <= NODES - 1:
            later = NODES - (k + 1) * L
            saved += 2 * later * (L * p_lift - 2 * MUL24)          # both directions
            spent += 2 * 2 * 2 * sum(r + 2 for r in range(1, L + 1)) * MUL12   # 2 columns, build+remove, 2 directions
            nb += 1
            k += 1
        net_t = -saved + spent
        dq = 24 * L
        ds = score(Q0 + dq, T0 + net_t) - score(Q0, T0)
        blocks.append(dict(L=L, blocks=nb, saved=saved, spent=spent, net_T=net_t, extra_qubits=dq, dscore=ds))
        print(f"    {L:2d}   {nb:4d}    {saved:10,.0f}     {spent:10,.0f}      {net_t:+11,.0f}         {dq:4d}"
              f"         {ds / 1e9:+8.2f} B")
    print("   Every block size loses: the 2L duplicate words cost more in Q^2 than the lifts they remove.")
    res["blocked"] = blocks

    # ------------------------------------------------------------------ D. frontier
    print("\n== D. iso-score frontier relative to #47 (889, 326,578 T): required dT and what it means")
    print(f"   budgets: lifting {LIFT:,} T, scaling service {SERVICE:,} T, scan {SCAN:,} T")
    print("    target    Q     required T     dT        as % of lifting   as % of service")
    grid = []
    for target in (304.332e9, 300e9, 290e9, 280e9, 270e9):
        for q in (889, 888, 883, 877, 865, 853, 841):
            t = target / (R0 * q * q)
            dt = t - T0
            grid.append(dict(target=target, Q=q, T=t, dT=dt))
            print(f"   {target / 1e9:7.3f}B  {q}   {t:10,.0f}   {dt:+9,.0f}      {100 * dt / LIFT:+7.1f}%          {100 * dt / SERVICE:+7.1f}%")
        print()
    res["frontier"] = grid

    print("== prior-council narrowing prices (ROUND2_CONSENSUS_NEON.md section 2.3; quoted, not re-derived here)")
    prior = [(888, 3500), (884, 55000), (883, 56000), (877, 52772)]
    for q, extra in prior:
        print(f"   Q = {q}: +{extra:,} T  -> {score(q, T0 + extra) / 1e9:8.3f} B (vs {score(Q0, T0) / 1e9:.3f} B)")
    res["prior_narrowing"] = [dict(Q=q, extra_T=e, score=score(q, T0 + e)) for q, e in prior]

    print("\n== reference decoder register census (dqi_reference_circuit.py, read from source, no circuit built)")
    m = 70 + 3
    logm = m.bit_length() + 1
    n_iters = 3 * (70 + 1) + 9
    q_ref = 12 * m + 12 * m + 5 * logm + 1 + 2 + n_iters.bit_length() + 12
    print(f"   reg_a {12 * m} (840 are the syndromes) + reg_b {12 * m} + 5 degree counters x {logm} + flag + 2-bit counter"
          f" + halting counter {n_iters.bit_length()} + quotient 12 = {q_ref} qubits before division scaffolds;")
    print(f"   {n_iters} synchronised iterations, each sweeping all {m} positions with a controlled GF(2^12) product.")
    print(f"   Width alone costs (Q_ref/889)^2 >= {(q_ref / 889) ** 2:.2f}x: fully guarded 12-bit pivoting is not a contender.")
    res["reference_qubits_min"] = q_ref
    fc.finish(res, "s6_width_pebbling.json")


if __name__ == "__main__":
    main()
