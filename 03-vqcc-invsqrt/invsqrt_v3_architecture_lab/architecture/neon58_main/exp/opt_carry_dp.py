# SPDX-License-Identifier: Apache-2.0
"""Exact DP over ALL adaptive measurement-branching carry schedules for L carries on C clean wires.

Allowed atomic actions from state (present, done_mask, pending_ghosts):
  - place(k): if k==1 or (k-1) in present, and len(present) < C -> cost 1.0
      Also marks k as visited (first time writes sum_k and repays forward debt_k).
      CREDIT: if k in pending_ghosts, pays and clears k from pending_ghosts for FREE!
  - remove(k): if k in present and (k==1 or (k-1) in present) -> cost 0.0
  - top(): if L in present and all 1..L visited and not top_done -> cost 1.0
  - ghost(k): if k in present -> HMR k, removes k from present!
      Branches with prob 1/2 into:
        m=0: pending unchanged
        m=1: pending | {k}
      (This captures FULL adaptive branching: the continuation after m=0 and m=1 can differ arbitrarily!)
  - repay1(g): if g in pending and (g==1 or (g-1) in present) -> cost 0.0 (Z + CZ Clifford!)
  - pay2(g): if g in pending and (g>=2 and (g==2 or (g-2) in present)) -> cost 1.0 (CCZ!)
      NOTE: pay2(g) can ONLY be used after sum_{g-1} has been written (i.e. g-1 already visited)!
      And g-1 cannot be in pending if we want to credit it — wait: pay2(g) does NOT place g-1, so it just clears g.
  - pay3_direct? Wait: quartic CCCZ is NOT a primitive gate in VQCC! Only CCX/CCZ/CSWAP exist.

Wait: can we also check if top() can be computed via ANDC into a free wire to pay extra debt? That's separate.
Here we find the EXACT minimum expected Toffoli count over ALL adaptive policies!
"""
import functools, sys, time

def solve_adaptive(L, C, allow_pay2=True, allow_adaptive_ghost=True):
    """Exact memoized DP for minimum expected product count for L carries on C clean wires.
    State: (present_mask, visited_top_done, pending_mask)
      present_mask: bitmask of carries 1..L currently on wires (bit i-1 for carry i)
      visited_mask: bitmask of carries 1..L already placed at least once (plus bit L for top_done)
      pending_mask: bitmask of unresolved ghosts (bit i-1 for carry i)
    To prevent cycles in 0-cost moves (remove, repay1), we do shortest-path / Dijkstra or
    enforce canonical zero-cost greedy reductions (repay1 immediately whenever free!).
    """
    full_vis = (1 << (L + 1)) - 1  # bits 0..L-1 = carries 1..L visited, bit L = top done

    def auto_repay(pres, vis, pend):
        # Free Z+CZ repayment of any pending g whose predecessor g-1 is present (or g==1)
        # Note: repay1(g) needs sum_{g-1} already written (which is true since g was already placed => g-1 visited).
        # Wait: g in pend implies g was placed, so g-1 was visited!
        # Also if g itself is present, it was credited immediately on place(g).
        if not pend:
            return 0
        # Can clear any g in pend where g==1 or (g-1) in pres or g in pres
        avail = 1 | (pres << 1) | pres
        return pend & ~avail

    # Build reachable state graph using value iteration / backward induction or BFS + Bellman-Ford?
    # Wait: in a finite MDP with non-negative costs, value iteration / Dijkstra on hypergraph works!
    # Even better: let's check state space size for L=7, C=4!
    # Number of present_mask with popcount <= C: sum_{k=0}^4 C(7,k) = 1+7+21+35+35 = 99!
    # Actually visited_mask is always a prefix 1..max_vis! Because carries must be placed sequentially 1,2,3,...!
    # So visited_mask has only L+2 values (max_vis = 0..L, plus top_done)!
    #Wait: max_vis in 0..L, top_done in {0,1} (only possible when max_vis==L) -> L+2 = 9 values!
    # Pending ghosts can only be a subset of {2..max_vis} (never 1, since 1 is auto-repaid!).
    # Wait: for max_vis <= 7, pending subset of {2..7} has <= 2^6 = 64 values!
    # Total states <= 99 * 9 * 64 ~ 57,000 states!! TINY!!
    # We can solve it EXACTLY by hypergraph Dijkstra (Knuth's algorithm for shortest hyperpath / MDP with nonnegative costs)!!

    import heapq

    # Enumerate all states and reverse edges, or run forward reachability first then value iteration / Knuth Dijkstra!
    # Wait: goal state is (pres=0, progress=L+1, pend=0) where progress = max_vis (0..L) or L+1 (top done).
    goal = (0, L + 1, 0)
    start = (0, 0, 0)

    # First collect all reachable states from start
    adj = {}  # state -> list of (cost, [(prob, next_state), ...], action_name)
    seen = {start}
    stack = [start]
    while stack:
        st = stack.pop()
        pres, prog, pend = st
        if st == goal:
            adj[st] = []
            continue
        edges = []
        pc = pres.bit_count()
        max_v = L if prog == L + 1 else prog

        # 1. place(k) for k in 1..L: requires k==1 or (k-1) in pres, k not in pres, pc < C, k <= max_v + 1
        if pc < C:
            for k in range(1, min(L, max_v + 1) + 1):
                bit = 1 << (k - 1)
                if pres & bit:
                    continue
                if k == 1 or (pres & (1 << (k - 2))):
                    npres = pres | bit
                    nprog = prog if prog == L + 1 else max(prog, k)
                    npend = auto_repay(npres, nprog, pend)
                    nst = (npres, nprog, npend)
                    edges.append((1.0, [(1.0, nst)], f"place({k})"))

        # 2. remove(k) for k in 1..L: requires k in pres, (k==1 or (k-1) in pres) -> cost 0.0
        for k in range(1, L + 1):
            bit = 1 << (k - 1)
            if not (pres & bit):
                continue
            if k == 1 or (pres & (1 << (k - 2))):
                npres = pres & ~bit
                nst = (npres, prog, pend)
                edges.append((0.0, [(1.0, nst)], f"remove({k})"))

        # 3. top(): requires prog == L and L in pres -> cost 1.0
        if prog == L and (pres & (1 << (L - 1))):
            nst = (pres, L + 1, pend)
            edges.append((1.0, [(1.0, nst)], "top"))

        # 4. ghost(k) for k in 1..L: requires k in pres (only useful if k > 1 and (k-1) not in pres, otherwise remove is strictly better!)
        for k in range(2, L + 1):
            bit = 1 << (k - 1)
            if not (pres & bit):
                continue
            if pres & (1 << (k - 2)):
                continue  # remove(k) is strictly better (0 cost, no ghost)
            npres = pres & ~bit
            st0 = (npres, prog, auto_repay(npres, prog, pend))
            st1 = (npres, prog, auto_repay(npres, prog, pend | bit))
            edges.append((0.0, [(0.5, st0), (0.5, st1)], f"ghost({k})"))

        # 5. pay2(g) for g in pend: requires g >= 2 and (g == 2 or (g-2) in pres) -> cost 1.0
        if allow_pay2 and pend:
            for g in range(2, L + 1):
                bit = 1 << (g - 1)
                if not (pend & bit):
                    continue
                if g == 2 or (pres & (1 << (g - 3))):
                    npend = pend & ~bit
                    nst = (pres, prog, npend)
                    edges.append((1.0, [(1.0, nst)], f"pay2({g})"))

        adj[st] = edges
        for _, outs, _ in edges:
            for _, nst in outs:
                if nst not in seen:
                    seen.add(nst)
                    stack.append(nst)

    # Value iteration (since costs >= 0 and optimal policy is acyclic with finite expected steps!)
    # Even better: topological / prioritized sweeping from goal!
    INF = 1e9
    V = {st: INF for st in seen}
    V[goal] = 0.0
    policy = {}

    # Build reverse adjacency for prioritized sweeping
    rev = {st: [] for st in seen}
    for st, edges in adj.items():
        for cost, outs, name in edges:
            for _, nst in outs:
                rev[nst].append(st)

    # Bellman-Ford / prioritized queue until convergence
    pq = [(0.0, goal)]
    in_q = {goal}
    iters = 0
    while pq:
        d, u = heapq.heappop(pq)
        in_q.discard(u)
        if d > V[u] + 1e-12:
            continue
        for p in rev[u]:
            best_v = V[p]
            best_a = policy.get(p)
            for cost, outs, name in adj[p]:
                val = cost + sum(pr * V[ns] for pr, ns in outs)
                if val < best_v - 1e-12:
                    best_v = val
                    best_a = (name, outs)
            if best_v < V[p] - 1e-12:
                V[p] = best_v
                policy[p] = best_a
                if p not in in_q:
                    heapq.heappush(pq, (best_v, p))
                    in_q.add(p)
        iters += 1
    return V[start], policy, V, len(seen)

def dump_policy(L, C, V, policy, st=(0,0,0), indent=0, max_depth=40):
    if st == (0, L+1, 0):
        print("  "*indent + "DONE")
        return
    if indent > max_depth or st not in policy:
        print("  "*indent + f"STOP {st}")
        return
    name, outs = policy[st]
    if len(outs) == 1:
        print("  "*indent + f"{name}  (rem={V[st]:.4f})")
        dump_policy(L, C, V, policy, outs[0][1], indent, max_depth)
    else:
        print("  "*indent + f"{name}  (rem={V[st]:.4f}):")
        for bi, (pr, nst) in enumerate(outs):
            print("  "*(indent+1) + f"[m={bi}] (rem={V[nst]:.4f}):")
            dump_policy(L, C, V, policy, nst, indent+2, max_depth)

if __name__ == "__main__":
    print("=== EXACT OPTIMAL ADAPTIVE CARRY SCHEDULES (with pay2 + CREDIT + arbitrary branching) ===")
    for L in range(3, 8):
        row = []
        for C in (2, 3, 4, 5):
            if C == 2 and L >= 6:
                continue
            v_p2, pol, Vmap, nst = solve_adaptive(L, C, allow_pay2=True)
            v_no, _, _, _ = solve_adaptive(L, C, allow_pay2=False)
            row.append(f"C={C}: {v_p2:.6f} (no_pay2={v_no:.6f}, states={nst})")
        print(f"L={L}: " + " | ".join(row))

    print("\n--- Optimal policy for L=7, C=3 ---")
    v73, pol73, V73, _ = solve_adaptive(7, 3, True)
    dump_policy(7, 3, V73, pol73)

    print("\n--- Optimal policy for L=7, C=4 ---")
    v74, pol74, V74, _ = solve_adaptive(7, 4, True)
    dump_policy(7, 4, V74, pol74)

    print("\n--- Optimal policy for L=6, C=3 ---")
    v63, pol63, V63, _ = solve_adaptive(6, 3, True)
    dump_policy(6, 3, V63, pol63)

    print("\n--- Optimal policy for L=6, C=4 ---")
    v64, pol64, V64, _ = solve_adaptive(6, 4, True)
    dump_policy(6, 4, V64, pol64)
