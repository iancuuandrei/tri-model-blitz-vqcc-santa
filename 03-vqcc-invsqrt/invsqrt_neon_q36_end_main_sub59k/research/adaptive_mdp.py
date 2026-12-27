# SPDX-License-Identifier: Apache-2.0
"""Exact adaptive pebbling MDP for narrow reverse adder carry schedules (L, C)."""
from functools import lru_cache
import math

def solve_mdp(L, C):
    """Exact minimum expected AND count (excluding top=1) for adaptive carry pebbling.
    State: (f, present_mask, debt_mask)
      f: highest carry ever placed (0..L)
      present_mask: bitmask of carries currently on clean wires (bits 1..L)
      debt_mask: bitmask of ghosted carries whose HMR outcome WAS 1 (still owed!)
    Transitions:
      - place k (if popcount(present) < C, k not in present, k <= min(f+1, L), k==1 or k-1 in present):
          cost +1, present |= 1<<k, f = max(f, k).
          If k in debt_mask: debt_mask ^= 1<<k (repaid for FREE because k is now on a wire?
          WAIT: to repay ghost k's debt (-1)^(b_k * c_k), you EITHER put c_k on a wire and apply Z(c_k)
          OR have c_{k-1} on a wire and apply CZ(form_s(k-1)) WITHOUT even placing c_k!!
          YES! Repaying ghost k only requires k-1 to be in present (or k==1)!!)
      - repay k (if k in debt_mask and (k == 1 or (k-1) in present)):
          cost 0, debt_mask ^= 1<<k!
      - remove k (if k in present and (k == 1 or (k-1) in present)):
          cost 0, present ^= 1<<k!
      - ghost k (if k in present):
          cost 0, HMR(k) -> with prob 1/2 outcome 0 (present^=1<<k, debt unchanged),
                            with prob 1/2 outcome 1 (present^=1<<k, debt |= 1<<k)!
    Note: placing k for the first time writes sum bit k and repays fwd debt k.
    Goal: f == L, present == 0, debt == 0!
    """
    # Use value iteration / Bellman over DAG? Wait: cycles exist (place+remove), so use Dijkstra / iterative Bellman!
    # Actually: (f, present, debt) has at most (L+1) * C(L, <=C) * 2^L states.
    # For L=7, C=3: 8 * (1+7+21+35) * 128 = 65,536 states — TINY!!
    from itertools import combinations
    pres_list = []
    for r in range(C + 1):
        for comb in combinations(range(1, L + 1), r):
            m = 0
            for x in comb: m |= 1 << x
            pres_list.append(m)
    # Solve bottom-up in f (since f is non-decreasing!)
    # Wait: for fixed f, debt can INCREASE (via ghost) or DECREASE (via repay).
    # Actually, once you ghost k, you can never ghost k again? You COULD place k and ghost k again, which is suboptimal.
    # Let's run Gauss-Seidel value iteration per f from f=L down to 0!
    INF = 1e9
    V = {}
    for f in range(L, -1, -1):
        # Only states where present and debt have bits <= f
        valid_p = [p for p in pres_list if p < (1 << (f + 1))]
        debts = list(range(0, 1 << (f + 1), 2)) # bit 0 unused
        # Restrict: cannot have bit k in both p and d (repay k if k-1 in p, or Z(k) if k in p -> free!)
        for p in valid_p:
            for d in debts:
                V[(f, p, d)] = 0.0 if (f == L and p == 0 and d == 0) else INF
        # First, transitions that increase f (place f+1)
        if f < L:
            for p in valid_p:
                if p.bit_count() < C and (f == 0 or (p >> f) & 1):
                    np_ = p | (1 << (f + 1))
                    for d in debts:
                        c_up = 1.0 + V[(f + 1, np_, d)]
                        if c_up < V[(f, p, d)]:
                            V[(f, p, d)] = c_up
        # Value iteration within level f until convergence
        for it in range(60):
            diff = 0.0
            for p in valid_p:
                pc = p.bit_count()
                for d in debts:
                    if f == L and p == 0 and d == 0: continue
                    best = V[(f, p, d)]
                    # 0-cost free repays: any k in d with k in p or k==1 or k-1 in p
                    d_red = d
                    for k in range(1, f + 1):
                        if (d_red >> k) & 1:
                            if ((p >> k) & 1) or k == 1 or ((p >> (k - 1)) & 1):
                                d_red ^= 1 << k
                    if d_red != d:
                        v = V[(f, p, d_red)]
                        if v < best: best = v
                    # 0-cost remove k
                    for k in range(1, f + 1):
                        if ((p >> k) & 1) and (k == 1 or ((p >> (k - 1)) & 1)):
                            v = V[(f, p ^ (1 << k), d)]
                            if v < best: best = v
                    # 0-cost ghost k (only useful if k-1 not in p, i.e., cannot remove free)
                    for k in range(2, f + 1):
                        if ((p >> k) & 1) and not ((p >> (k - 1)) & 1):
                            p2 = p ^ (1 << k)
                            v = 0.5 * V[(f, p2, d)] + 0.5 * V[(f, p2, d | (1 << k))]
                            if v < best: best = v
                    # 1-cost place k <= f
                    if pc < C:
                        for k in range(1, f + 1):
                            if not ((p >> k) & 1) and (k == 1 or ((p >> (k - 1)) & 1)):
                                v = 1.0 + V[(f, p | (1 << k), d)]
                                if v < best: best = v
                    if best < V[(f, p, d)] - 1e-12:
                        diff = max(diff, V[(f, p, d)] - best)
                        V[(f, p, d)] = best
            if diff < 1e-12:
                break
    return V[(0, 0, 0)] + 1.0 # +1 for top!

for C in (2, 3, 4):
    res = []
    for L in range(3, 8):
        v = solve_mdp(L, C)
        res.append(f'L={L}:{v:.4f}')
    print(f'Adaptive MDP C={C}:', '  '.join(res), flush=True)
