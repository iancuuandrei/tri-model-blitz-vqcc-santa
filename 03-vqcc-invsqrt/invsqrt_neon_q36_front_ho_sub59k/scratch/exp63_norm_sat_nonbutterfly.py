"""Solve the 14-swap NORM mystery!
Wait: WHY did 19ac00a3 have 14 CCX + 14 CSWAP = 28 fwd and 28 CSWAP rev for 22-bit x -> x*4^k?!
Let's test TWO hypotheses via PySAT (cadical195) AND constructive search:
  H1: Can L=7 (K=6) be done in 8 swaps (vs 9)? Can L=8 (K=7) be done in 10 or 11 swaps (vs 12)?
      (With ARBITRARY swap order and ARBITRARY k-controls, zero-supported!)
  H2: WAIT A SECOND!! What if 19ac00a3's 28 swaps is NOT 14 even + 14 odd on 22 wires with K=9 —
      what if k=9 ONLY shifts 2 bits (x=4..15) or what if X[0..21] is shifted with 1 EXTRA wire
      OR what if 14 swaps IS possible for L=10/11 when we check the exact shift permutation?!
Let's run exact SAT on L=7 M=8 and L=8 M=10,11 (with symmetry breaking!), AND simulated annealing on L=9,10,11!
"""
import sys, time, random
from pysat.solvers import Solver
from pysat.formula import IDPool

def solve_cswap_sat(L, K, M, timeout_conflicts=2000000):
    """Test if zero-supported shift by k in 0..K on L wires is realizable with M arbitrary CSWAPs."""
    pool = IDPool()
    cls = []
    pairs = [(a, b) for a in range(L) for b in range(a + 1, L)]
    P = len(pairs)
    # p_var[t, idx] = step t uses pair idx
    p_var = {(t, idx): pool.id(("p", t, idx)) for t in range(M) for idx in range(P)}
    # Exactly one pair per step t
    for t in range(M):
        lits = [p_var[(t, idx)] for idx in range(P)]
        cls.append(lits)
        # Sequential counter / pairwise at-most-one (P <= 55, pairwise is fine for L<=8: P<=28 -> 378 clauses)
        for i in range(P):
            for j in range(i + 1, P):
                cls.append([-lits[i], -lits[j]])
    # Symmetry break: consecutive steps can't use same pair; if disjoint pairs commute, order by pair idx
    for t in range(M - 1):
        for i in range(P):
            cls.append([-p_var[(t, i)], -p_var[(t + 1, i)]])
            a1, b1 = pairs[i]
            for j in range(i):
                a2, b2 = pairs[j]
                if a1 != a2 and a1 != b2 and b1 != a2 and b1 != b2:
                    # Disjoint: forbid (i then j) when i > j
                    cls.append([-p_var[(t, i)], -p_var[(t + 1, j)]])

    # For each k in 1..K (k=0 is trivial: never fire!):
    # Track position of each live wire w in 0..L-1-k: pos[k, t, w, loc]
    # fire[k, t] = step t swaps for class k
    for k in range(1, K + 1):
        n_w = L - k
        fire = [pool.id(("f", k, t)) for t in range(M)]
        pos = {}
        for t in range(M + 1):
            for w in range(n_w):
                for loc in range(L):
                    pos[(t, w, loc)] = pool.id(("pos", k, t, w, loc))
        # Init: w at w
        for w in range(n_w):
            for loc in range(L):
                cls.append([pos[(0, w, loc)]] if loc == w else [-pos[(0, w, loc)]])
        # Final: w at w + k
        for w in range(n_w):
            for loc in range(L):
                cls.append([pos[(M, w, loc)]] if loc == w + k else [-pos[(M, w, loc)]])
        # Transitions
        for t in range(M):
            f = fire[t]
            # If not fire: pos[t+1, w, loc] == pos[t, w, loc]
            for w in range(n_w):
                for loc in range(L):
                    cls.append([f, -pos[(t, w, loc)], pos[(t + 1, w, loc)]])
                    cls.append([f, pos[(t, w, loc)], -pos[(t + 1, w, loc)]])
            # If fire and pair (a, b): a<->b, else stay
            for idx, (a, b) in enumerate(pairs):
                pv = p_var[(t, idx)]
                for w in range(n_w):
                    # loc == a -> b
                    cls.append([-f, -pv, -pos[(t, w, a)], pos[(t + 1, w, b)]])
                    # loc == b -> a
                    cls.append([-f, -pv, -pos[(t, w, b)], pos[(t + 1, w, a)]])
                    for loc in range(L):
                        if loc != a and loc != b:
                            cls.append([-f, -pv, -pos[(t, w, loc)], pos[(t + 1, w, loc)]])
            # Each wire at most one loc at t+1 (helps propagation!)
            for w in range(n_w):
                for l1 in range(L):
                    for l2 in range(l1 + 1, L):
                        cls.append([-pos[(t + 1, w, l1)], -pos[(t + 1, w, l2)]])

    t0 = time.time()
    with Solver(name="cadical195", bootstrap_with=cls) as s:
        s.conf_budget(timeout_conflicts)
        res = s.solve_limited()
        dt = time.time() - t0
        if res is True:
            mdl = set(l for l in s.get_model() if l > 0)
            seq = []
            for t in range(M):
                for idx, pr in enumerate(pairs):
                    if p_var[(t, idx)] in mdl:
                        seq.append(pr); break
            print(f"  L={L} K={K} M={M}: SAT!! ({dt:.2f}s) seq={seq}", flush=True)
            return seq
        elif res is False:
            print(f"  L={L} K={K} M={M}: UNSAT ({dt:.2f}s)", flush=True)
            return None
        else:
            print(f"  L={L} K={K} M={M}: UNKNOWN/BUDGET ({dt:.2f}s)", flush=True)
            return "UNKNOWN"

# Test L=6 M=7 (sanity SAT), L=7 M=8 (beat butterfly 9?), L=8 M=11 (beat butterfly 12?)!
solve_cswap_sat(6, 5, 7, 500000)
solve_cswap_sat(7, 6, 8, 1500000)
solve_cswap_sat(8, 7, 11, 1500000)
solve_cswap_sat(8, 7, 10, 1500000)
