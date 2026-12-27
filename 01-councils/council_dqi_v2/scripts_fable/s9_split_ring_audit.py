# SPDX-License-Identifier: Apache-2.0
"""Round 2, Question 3: audit of the guarded split-ring decoder (Neon f5) and of dirty-ancilla stream phases (f4).

An independent word-level implementation of the 35 split quadratic places with the four pivot cases
(regular / half-singular on either root / double-singular), run on the verifier's position distribution:

  * decoding stays exact when every half-singular pivot is routed through its case matrix (confirms f5);
  * how often a shot needs a non-default case, how many per shot, and how often a head component is zero for
    another reason (the encoding collision), i.e. how much coherent case state a circuit must carry;
  * the price of that state and of the case multiplexing against the price of the GF(2^24) guard
    (conjugate product + norm on every division, 12 extra scratch wires).

Run:  python -I -B s9_split_ring_audit.py [natural_shots] [planted_shots] [seed]
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fable_common as fc
from fable_common import EXP, LOG, ORDER, div, inv, mul, padd, pderiv, peval, pmul, pscale, trim

import collections
import math
import random

T_ERR, N_SYN = 35, 70
SHOTS_PER_DRAW = 102400
R0, Q0, T0 = 1.191260464812, 889, 326578.200456
FAIL_PRICE = 1499.9                      # T-equivalent of the first failure in a draw (s1_objective.py)
PER_QUBIT = 734.3


def decode(err, roots, U, stats):
    S = [0] * (N_SYN + 1)
    for X, e in err.items():
        lx, le = LOG[X], LOG[e]
        for r in range(1, N_SYN + 1):
            S[r] ^= EXP[(le + lx * r) % ORDER]
    G = [0] * N_SYN
    for r in range(1, N_SYN + 1):
        if S[r]:
            ls = LOG[S[r]]
            for j in range(N_SYN + 1 - r):
                if U[j + r]:
                    G[j] ^= EXP[ls + LOG[U[j + r]]]
    P, modes = [None] * T_ERR, [0] * T_ERR
    events = collisions = 0
    for s in range(T_ERR):
        rs = (roots[2 * s], roots[2 * s + 1])
        n = [peval(G, rs[0]), peval(G, rs[1])]
        d = [1, 1]
        for j in range(s):
            rj0, rj1 = roots[2 * j], roots[2 * j + 1]
            p0, p1 = P[j]
            md = modes[j]
            for side in (0, 1):
                x = rs[side]
                dx0, dx1 = x ^ rj0, x ^ rj1
                nc, dc = n[side], d[side]
                if md == 0:
                    idr = inv(rj0 ^ rj1)
                    px = mul(p0, mul(dx1, idr)) ^ mul(p1, mul(dx0, idr))
                    n[side], d[side] = div(dc ^ mul(px, nc), mul(dx0, dx1)), nc
                elif md == 1:
                    n[side], d[side] = div(nc, dx0), div(dc ^ mul(p1, nc), dx1)
                elif md == 2:
                    n[side], d[side] = div(nc, dx1), div(dc ^ mul(p0, nc), dx0)
                else:
                    n[side] = div(nc, mul(dx0, dx1))
        if (n[0] and not d[0]) or (n[1] and not d[1]):
            collisions += 1
        if n[0] and n[1]:
            modes[s], P[s] = 0, (div(d[0], n[0]), div(d[1], n[1]))
        elif not n[0] and n[1]:
            modes[s], P[s] = 1, (0, div(d[1], n[1]))
            events += 1
        elif n[0] and not n[1]:
            modes[s], P[s] = 2, (div(d[0], n[0]), 0)
            events += 1
        else:
            modes[s], P[s] = 3, (0, 0)
            events += 1
            stats["double"] += 1
    N, D = [0], [1]
    for s in range(T_ERR - 1, -1, -1):
        r0, r1 = roots[2 * s], roots[2 * s + 1]
        p0, p1 = P[s]
        md = modes[s]
        if md == 0:
            idr = inv(r0 ^ r1)
            c1 = mul(p0 ^ p1, idr)
            c0 = mul(mul(p0, r1) ^ mul(p1, r0), idr)
            N, D = D, padd(pmul(pmul([r0, 1], [r1, 1]), N), pmul([c0, c1], D))
        elif md == 1:
            t = pmul([r0, 1], N)
            N, D = t, padd(pmul([r1, 1], D), pscale(t, p1))
        elif md == 2:
            t = pmul([r1, 1], N)
            N, D = t, padd(pmul([r0, 1], D), pscale(t, p0))
        else:
            N = pmul(pmul([r0, 1], [r1, 1]), N)
        N, D = trim(N), trim(D)
    Dp = pderiv(D)
    good = len(D) == T_ERR + 1
    rootset = set(roots)
    for X, e in err.items():
        if not good:
            break
        if peval(D, X):
            good = False
        elif X in rootset:
            good = peval(N, X) == 0
        else:
            good = peval(N, X) == mul(mul(X, peval(U, X)), mul(e, peval(Dp, X)))
    return good, events, collisions


def main():
    natural = int(sys.argv[1]) if len(sys.argv) > 1 else 4000
    planted = int(sys.argv[2]) if len(sys.argv) > 2 else 400
    seed = int(sys.argv[3]) if len(sys.argv) > 3 else 20261228
    rng = random.Random(seed)
    node_pos = list(range(70))
    roots = [EXP[p] for p in node_pos]
    U = [1]
    for r in roots:
        U = pmul(U, [r, 1])
    res = {}
    for label, shots, plant in (("uniform positions", natural, 0), ("1..3 errors planted on nodes", planted, 1)):
        stats = collections.Counter()
        hist = collections.Counter()
        coll_shots = bad = any_state = 0
        for shot in range(shots):
            pos = rng.sample(range(ORDER), T_ERR)
            if plant:
                k = 1 + shot % 3
                pos[:k] = rng.sample(node_pos, k)
                pos = list(dict.fromkeys(pos))
                while len(pos) < T_ERR:
                    c = rng.randrange(ORDER)
                    if c not in pos:
                        pos.append(c)
            err = {EXP[p]: rng.randrange(1, 4096) for p in pos}
            good, events, collisions = decode(err, roots, U, stats)
            bad += not good
            hist[events] += 1
            coll_shots += collisions > 0
            any_state += (events > 0) or (collisions > 0)
        print(f"== {label}: {shots} shots")
        print(f"   exact decodes {shots - bad}/{shots}; double-singular pivots {stats['double']}")
        print("   non-default cases per shot: " + ", ".join(f"{k}: {hist[k]}" for k in sorted(hist)))
        print(f"   shots with a zero head component although the pivot is regular (encoding collision): {coll_shots}"
              f" ({coll_shots / shots:.4f})")
        res[label] = dict(shots=shots, wrong=bad, hist=dict(hist), collision_shots=coll_shots, ambiguous_shots=any_state)
        if not plant:
            p_event = sum(v for k, v in hist.items() if k) / shots
            mean_events = sum(k * v for k, v in hist.items()) / shots
            p_coll = coll_shots / shots
    assert all(v["wrong"] == 0 for v in res.values())

    print("\n== what a coherent circuit has to carry")
    print(f"   P(a shot needs a non-default case) = {p_event:.4f}; mean cases per shot = {mean_events:.4f};")
    print(f"   P(encoding collision) = {p_coll:.4f}.  The case of a node is quantum data: it must be held from the")
    print("   forward chain to the return chain, or recomputed from data that the step itself overwrites.")
    print(f"   Encoding the case as 'head component = 0' misreads every collision shot: "
          f"{SHOTS_PER_DRAW * p_coll:,.0f} failures per draw.")
    lam = mean_events
    print("   explicit case register sized for k non-default nodes (6-bit index + 2-bit case each); more than k fails:")
    budget = []
    for k in range(0, 5):
        tail = 1 - sum(math.exp(-lam) * lam ** i / math.factorial(i) for i in range(k + 1))
        mu = SHOTS_PER_DRAW * tail
        price = mu * FAIL_PRICE if mu < 3 else float("inf")
        qubits = 8 * k
        budget.append(dict(k=k, qubits=qubits, failures_per_draw=mu))
        print(f"     k = {k}: {qubits:2d} qubits = {qubits * PER_QUBIT:7.0f} T-eq; failures/draw {mu:10.3f}"
              f"  -> {'unaffordable' if price == float('inf') else f'+{price:6.0f} T-eq'}")
    print("   (Poisson tail with the measured mean; node hits make the true tail heavier.)")
    res["case_register"] = budget

    print("\n== price of the guard: split ring against GF(2^24)")
    interactions = 2 * sum(range(T_ERR))            # (F-node, earlier pair level)
    mux_low = interactions * 12 * 2                 # one controlled exchange of a 12-bit word pair, both directions
    k_guard_T = 191 * (99 + 42)
    print(f"   split ring: {interactions} (node, level) interactions; case 0 writes the update into the other word than")
    print(f"   cases 1 and 2, so each needs at least one controlled 12-bit exchange: >= {mux_low:,} T for the chain alone")
    print("   (Neon's own estimate for chain + synthesis: 27,312 T), plus the case register above.")
    print(f"   GF(2^24): conjugate product + norm on each of 191 reciprocal services = {k_guard_T:,} T and 12 wires"
          f" ({12 * PER_QUBIT:,.0f} T-eq).")
    best_q = 877 + 24
    gross = 16562                                    # Neon f5: honest gross T saving before muxing
    t_split = T0 - gross + 27312
    for q, note in ((877, "no case register; not a valid circuit"), (877 + 16, "k = 2 register"), (best_q, "k = 3 register")):
        print(f"   split ring at Q = {q} ({note}): T = {t_split:,.0f} -> {R0 * q * q * t_split / 1e9:.2f} B"
              f"   (#47: {R0 * Q0 * Q0 * T0 / 1e9:.2f} B)")
    res["mux_lower_bound_T"] = mux_low

    print("\n== dirty-ancilla stream phases (f4)")
    print("   The identity is correct (also s6 of Round 1): a bilinear phase can be routed through a borrowed word at")
    print("   twice the product cost, +42 T at each of 32 stream sites = +1,344 T.")
    print("   It frees 12 wires only inside the stream call.  #53 measured every one of the 185 reciprocal sites at")
    print("   888 or 889 live wires and Astra's cut argument fixes 24 clean wires at each of 185 consuming products,")
    print("   so the program width stays 889: the +1,344 T buys 0 qubits.")
    fc.finish(res, "s9_split_ring_audit.json")


if __name__ == "__main__":
    main()
