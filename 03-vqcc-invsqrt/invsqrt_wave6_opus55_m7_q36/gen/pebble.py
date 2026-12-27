# SPDX-License-Identifier: Apache-2.0
"""Optimal undo-row pebbling (own code).

Chain of carries 1..L (carry i depends on carry i-1; carry 0 is free/virtual). With s scratch wires:
  place i     : needs i-1 placed (or i == 1); cost 1 Toffoli; marks i visited (debt repaid, sum done)
  free-unplace: needs i-1 placed (or i == 1); cost 0
  meas-unplace: always allowed; cost 0 now; with probability 1/2 leaves a debt on i, which must later be cleared by
                placing i again (a placement repays) and unplacing it without new debt.
Goal: every node visited, nothing placed, no debt. Minimise the expected number of placements.
solve(L, s, allow_meas) -> (expected cost, policy) by value iteration on the finite MDP.
"""
from __future__ import annotations

import functools
import sys

sys.setrecursionlimit(100000)


def solve(L, s, allow_meas=True):
    full = (1 << L) - 1

    # state: (placed mask, visited mask, debt mask)
    # Bellman: V(state) = min over actions; terminal: placed == 0, visited == full, debt == 0 -> 0
    # Use Dijkstra-like value iteration (costs >= 0, stochastic transitions only via meas-unplace).
    import itertools
    states = []
    INF = float('inf')
    V = {}

    def actions(st):
        P, Vi, D = st
        out = []
        npl = bin(P).count('1')
        for i in range(L):
            bit = 1 << i
            pred_ok = (i == 0) or (P >> (i - 1)) & 1
            if not (P & bit):
                if pred_ok and npl < s:
                    nst = (P | bit, Vi | bit, D & ~bit)
                    out.append((1.0, [(1.0, nst)], ('place', i)))
            else:
                if pred_ok:
                    out.append((0.0, [(1.0, (P & ~bit, Vi, D))], ('free', i)))
                elif allow_meas:
                    out.append((0.0, [(0.5, (P & ~bit, Vi, D)), (0.5, (P & ~bit, Vi, D | bit))], ('meas', i)))
        return out

    # enumerate reachable states
    start = (0, 0, 0)
    seen = {start}
    stack = [start]
    while stack:
        st = stack.pop()
        for cost, trans, a in actions(st):
            for p, nst in trans:
                if nst not in seen:
                    seen.add(nst)
                    stack.append(nst)
    states = list(seen)
    V = {st: (0.0 if (st[0] == 0 and st[1] == full and st[2] == 0) else 1e9) for st in states}
    pol = {}
    for it in range(10000):
        delta = 0.0
        for st in states:
            if st[0] == 0 and st[1] == full and st[2] == 0:
                continue
            best = 1e9
            besta = None
            for cost, trans, a in actions(st):
                v = cost + sum(p * V[n] for p, n in trans)
                if v < best - 1e-12:
                    best, besta = v, a
            if abs(best - V[st]) > 1e-12:
                delta = max(delta, abs(best - V[st]))
                V[st] = best
                pol[st] = besta
        if delta < 1e-10:
            break
    return V[start], pol


if __name__ == '__main__':
    for L in (6, 7, 8):
        for s in (2, 3, 4, 5, 6):
            if s > L:
                continue
            vd, _ = solve(L, s, allow_meas=False)
            vm, _ = solve(L, s, allow_meas=True)
            print(f'chain {L} scratch {s}: deterministic {vd:.3f}, with measurement {vm:.3f}', flush=True)
