# SPDX-License-Identifier: Apache-2.0
"""Exact static and adaptive (MDP) carry-pebbling solver with pay2 + CREDIT vs fusion36 game_add."""
import sys
from pathlib import Path
from functools import lru_cache
from itertools import product
import heapq

F36 = Path(__file__).resolve().parent / "fusion36_src"
sys.path.insert(0, str(F36))
sys.path.insert(0, str(F36 / "vendor"))

from core import Tape, ONE
import invsqrt_fc_narrow as NW


def measure_fusion36_game_add(L, C):
    """Measure ACTUAL emitted expected Toffolis of fusion36 NW.game_add for L carries at C clean wires."""
    # Construct dummy src=[ONE, q0..q_{L}, ONE, None], tgt=[t0..t_{L+2}], cin=None -> F=1, n=L+3, L_eff = n-2-1 = L.
    n = L + 3
    width = 2 * n + C + 2
    c = Tape(width)
    c.tag("BM")
    src = [ONE] + list(range(n - 2)) + [ONE, None]
    tgt = list(range(n - 2, 2 * n - 2))
    # Set c.free to exactly C clean wires
    c.free = list(range(2 * n - 2, 2 * n - 2 + C))
    c.live = width - C
    debts = {i: c.bit() for i in range(2, n - 1)}
    mv, plan_cost = NW.plan(L, C)
    if mv is None:
        return None, None
    start = len(c.ops)
    NW.game_add(c, src, tgt, None, debts, C)
    emitted = c.toffolis_exp(c.ops[start:])
    return plan_cost, emitted


def solve_static(L, C, allow_pay2=True, allow_credit=True):
    """Exact optimal STATIC pebbling schedule with pay2 and CREDIT."""
    @lru_cache(None)
    def repair_opts(a, g, W):
        d = g - a
        out = []
        need = d - 1
        if need <= W:
            out.append((need, frozenset(range(a + 1, g))))
        else:
            pm = NW._peb(need, W)
            if pm is not None:
                out.append((pm[0], frozenset(range(a + 1, g))))
        if allow_pay2 and d >= 2:
            need2 = d - 2
            if need2 <= W:
                out.append((need2 + 1, frozenset(range(a + 1, g - 1))))
            else:
                pm = NW._peb(need2, W)
                if pm is not None:
                    out.append((pm[0] + 1, frozenset(range(a + 1, g - 1))))
        # Deduplicate dominated
        best_by_vis = {}
        for cost, vis in out:
            if vis not in best_by_vis or cost < best_by_vis[vis]:
                best_by_vis[vis] = cost
        return tuple((cost, vis) for vis, cost in best_by_vis.items())

    @lru_cache(None)
    def flush_cost(a, Gs, W):
        m = len(Gs)
        if m == 0:
            return 0.0
        opts = []
        for g in Gs:
            o = repair_opts(a, g, W)
            if not o:
                return None
            opts.append(o)
        best = float("inf")
        for choice in product(*opts):
            tot = 0.0
            for mask in range(1 << m):
                active = [bool((mask >> idx) & 1) for idx in range(m)]
                c_run = 0
                for idx in range(m):
                    if active[idx]:
                        cost_i, visited = choice[idx]
                        c_run += cost_i
                        if allow_credit:
                            for j in range(idx + 1, m):
                                if Gs[j] in visited:
                                    active[j] = False
                tot += c_run
            exp_c = tot / (1 << m)
            if exp_c < best:
                best = exp_c
        return best

    def anchor_of(g, S):
        below = [p for p in S if p < g]
        return max(below) if below else 0

    start = (0, frozenset(), frozenset(), False)
    goal = (L, frozenset(), frozenset(), True)
    dist = {start: 0.0}
    prev = {start: None}
    pq = [(0.0, 0, frozenset(), frozenset(), False)]
    while pq:
        d, nxt, S, P, td = heapq.heappop(pq)
        st = (nxt, S, P, td)
        if d > dist.get(st, float("inf")) + 1e-12:
            continue
        if st == goal:
            # reconstruct path
            path = []
            cur = st
            while prev[cur] is not None:
                cur, act = prev[cur]
                path.append(act)
            return d, list(reversed(path))
        # 1. top
        if not td and L in S:
            ns = (nxt, S, P, True)
            nd = d + 1.0
            if nd < dist.get(ns, float("inf")) - 1e-12:
                dist[ns] = nd; prev[ns] = (st, ("top",)); heapq.heappush(pq, (nd, *ns))
        # 2. place next
        if nxt < L and len(S) < C:
            k = nxt + 1
            if k == 1 or (k - 1) in S:
                ns = (k, S | {k}, P, td)
                nd = d + 1.0
                if nd < dist.get(ns, float("inf")) - 1e-12:
                    dist[ns] = nd; prev[ns] = (st, ("place", k)); heapq.heappush(pq, (nd, *ns))
        # 3. remove k in S
        for k in sorted(S):
            if k == 1 or (k - 1) in S:
                Gs = tuple(sorted([g for g in P if anchor_of(g, S) == k], reverse=True))
                fc = flush_cost(k, Gs, C - len(S))
                if fc is not None:
                    ns = (nxt, S - {k}, P - set(Gs), td)
                    nd = d + fc
                    if nd < dist.get(ns, float("inf")) - 1e-12:
                        dist[ns] = nd; prev[ns] = (st, ("remove", k, Gs)); heapq.heappush(pq, (nd, *ns))
        # 4. ghost k in S
        for k in sorted(S):
            if k == L and not td:
                continue
            Gs = tuple(sorted([g for g in P if anchor_of(g, S) == k], reverse=True))
            fc = flush_cost(k, Gs, C - len(S))
            if fc is not None:
                ns = (nxt, S - {k}, (P - set(Gs)) | {k}, td)
                nd = d + fc
                if nd < dist.get(ns, float("inf")) - 1e-12:
                    dist[ns] = nd; prev[ns] = (st, ("ghost", k, Gs)); heapq.heappush(pq, (nd, *ns))
        # 5. final flush at 0
        if td and not S and P:
            Gs = tuple(sorted(P, reverse=True))
            fc = flush_cost(0, Gs, C)
            if fc is not None:
                ns = (nxt, S, frozenset(), td)
                nd = d + fc
                if nd < dist.get(ns, float("inf")) - 1e-12:
                    dist[ns] = nd; prev[ns] = (st, ("flush0", Gs)); heapq.heappush(pq, (nd, *ns))
    return None, None


def solve_adaptive_mdp(L, C, allow_pay2=True):
    """Exact optimal ADAPTIVE (MDP) schedule!
    State: (done_mask_bits or nxt_unplaced, present_bitmask, active_debt_bitmask, top_done)
    Wait: in adaptive MDP, EVERY active debt in D is KNOWN to be 1 (HMR returned 1)!
    When we ghost(k), with prob 1/2 we transition to D (debt 0!), with prob 1/2 we transition to D | (1<<k) (debt 1!).
    When we place(k) at any time (even re-placing!), if k is in D, its debt is IMMEDIATELY paid (D &= ~(1<<k)) for FREE!
    And we can also pay(k) via repay(k) if k-1 in S (cost 0, removes k from D) or pay2(k) if k-2 in S (cost 1, removes k from D)!
    THIS MODELS EVERY POSSIBLE ADAPTIVE STRATEGY INCLUDING NESTED REPAIRS, RE-PLACING, EARLY REPAY, AND ARBITRARY BRANCHING!
    """
    # Note: to keep state space tiny for exact VI/memoization, let's track:
    # (done_upto, S_mask, D_mask, top_done) where carries 1..L are bits 0..L-1 (or 1..L).
    # Actually: can we do value iteration / Dijkstra-like topological? Notice there are cycles if you place+remove!
    # So use Value Iteration (monotone Bellman updates) or shortest-hyperpath (for acyclic + bounded re-places)!
    # Even better: use Bellman-Ford / Value Iteration on reachable states!
    # Wait: how many states for L=7, C=3?
    # done_upto in 0..7 (8), S_mask has <=3 bits of 7 (1+7+21+35=64), D_mask <= 2^7=128 (actually only bits <= done_upto and not in S!), top_done in {0,1}.
    # Total reachable states for L=7, C=3 is tiny (~15,000)! Let's check!
    full_mask = (1 << (L + 1)) - 2  # bits 1..L

    # Enumerate valid states
    from itertools import combinations
    S_list = []
    for r in range(C + 1):
        for comb in combinations(range(1, L + 1), r):
            m = 0
            for x in comb:
                m |= 1 << x
            S_list.append(m)

    # Actually let's use exact backward DP over `nxt`? No, after `nxt` increases, `nxt` NEVER decreases!
    # YES!! `nxt` (number of carries whose sum bit has been written, i.e., max carry ever placed so far) and `top_done` ONLY INCREASE!
    # Within a fixed `(nxt, top_done)`, the ONLY transitions are:
    #   - place(k) for k <= nxt (re-placing an already-summed carry, cost 1, clears k from D!)
    #   - remove(k) for k in S (cost 0)
    #   - ghost(k) for k in S (cost 0, 0.5*(D) + 0.5*(D | 1<<k))
    #   - repay1(k) for k in D with k-1 in S (or k==1) (cost 0, clears k from D! -> IMMEDIATELY FREE, so canonicalize D!)
    #   - pay2(k) for k in D with k-2 in S (or k==2) (cost 1, clears k from D!)
    # Wait: `repay1(k)` is ALWAYS free (cost 0), so whenever k-1 is in S (or k==1), k can IMMEDIATELY be cleared from D!
    # Let's check: for fixed (nxt, top_done), D can only contain bits in {2..nxt} \ S \ {s+1 : s in S}!
    # Wait: if k in S, k is already live so k isn't in D (paying Z on wire k is free!).
    # If k-1 in S (or k==1), repay(k) via CZ is free, so k isn't in D!
    # So we canonicalize D by stripping (1<<1) and S and (S<<1)!

    def canon_D(S, D):
        return D & ~((1 << 1) | S | (S << 1))

    # Solve backwards for top_done = 1 down to 0, and nxt = L down to 0!
    V = {}  # (nxt, top_done, S, D) -> min expected cost to reach (L, 1, 0, 0)

    for td in (1, 0):
        nxt_range = [L] if td == 1 else list(range(L, -1, -1))
        for nxt in nxt_range:
            # Valid S masks: bits only in 1..nxt, popcount <= C
            valid_S = [s for s in S_list if (s >> (nxt + 1)) == 0]
            # Collect states for this layer
            layer_states = []
            for s in valid_S:
                # Allowed D bits: in 2..nxt, not in s, not in s<<1
                allowed = ((1 << (nxt + 1)) - 1) & ~((1 << 2) - 1) & ~s & ~(s << 1)
                # Enumerate all submasks of allowed
                sub = allowed
                while True:
                    layer_states.append((s, sub))
                    if sub == 0:
                        break
                    sub = (sub - 1) & allowed

            # Initialize V for this layer from transitions to NEXT layer (nxt+1 or td=1)
            curV = {}
            for s, d in layer_states:
                if td == 1 and nxt == L and s == 0 and d == 0:
                    curV[(s, d)] = 0.0
                    continue
                best = float("inf")
                # Transition to td=1 (top)
                if td == 0 and nxt == L and ((s >> L) & 1):
                    nd = canon_D(s, d)
                    v_next = V.get((L, 1, s, nd), float("inf"))
                    if 1.0 + v_next < best:
                        best = 1.0 + v_next
                # Transition to nxt+1 (place nxt+1)
                if td == 0 and nxt < L and s.bit_count() < C:
                    k = nxt + 1
                    if k == 1 or ((s >> (k - 1)) & 1):
                        ns = s | (1 << k)
                        nd = canon_D(ns, d)
                        v_next = V.get((k, 0, ns, nd), float("inf"))
                        if 1.0 + v_next < best:
                            best = 1.0 + v_next
                curV[(s, d)] = best

            # Value iteration within the layer (until convergence)
            # Notice: remove/ghost/re-place/pay2 stay inside (nxt, td)!
            for _it in range(200):
                changed = False
                for s, d in layer_states:
                    best = curV[(s, d)]
                    sc = s.bit_count()
                    # Action A: remove k in S (if k==1 or k-1 in S) -> cost 0
                    tmp = s
                    while tmp:
                        lb = tmp & -tmp
                        k = lb.bit_length() - 1
                        tmp ^= lb
                        if k == 1 or ((s >> (k - 1)) & 1):
                            ns = s ^ lb
                            v = curV[(ns, canon_D(ns, d))]
                            if v < best - 1e-12:
                                best = v
                        # Action B: ghost k in S -> cost 0, 0.5*(no debt) + 0.5*(debt k)
                        ns = s ^ lb
                        v0 = curV[(ns, canon_D(ns, d))]
                        v1 = curV[(ns, canon_D(ns, d | lb))]
                        v = 0.5 * (v0 + v1)
                        if v < best - 1e-12:
                            best = v
                    # Action C: re-place k <= nxt (not in S, sc < C, k==1 or k-1 in S) -> cost 1
                    if sc < C:
                        cand = (((s << 1) | 2) & ((1 << (nxt + 1)) - 1)) & ~s
                        tmp = cand
                        while tmp:
                            lb = tmp & -tmp
                            tmp ^= lb
                            ns = s | lb
                            v = 1.0 + curV[(ns, canon_D(ns, d))]
                            if v < best - 1e-12:
                                best = v
                    # Action D: pay2(k) for k in d with (k==2 or k-2 in S) -> cost 1
                    if allow_pay2 and d:
                        cand = d & ((s << 2) | 4)
                        tmp = cand
                        while tmp:
                            lb = tmp & -tmp
                            tmp ^= lb
                            v = 1.0 + curV[(s, d ^ lb)]
                            if v < best - 1e-12:
                                best = v
                    if best < curV[(s, d)] - 1e-12:
                        curV[(s, d)] = best
                        changed = True
                if not changed:
                    break
            for (s, d), val in curV.items():
                V[(nxt, td, s, d)] = val

    return V[(0, 0, 0, 0)]


print("L  C | plan   emitted | static_opt | adaptive_MDP | delta(MDP-emit)")
print("-" * 68)
for C, Ls in [(2, [3, 4, 5, 6]), (3, [4, 5, 6, 7, 8]), (4, [5, 6, 7, 8, 9]), (5, [6, 7, 8, 9, 10, 11])]:
    for L in Ls:
        pc, em = measure_fusion36_game_add(L, C)
        st, _ = solve_static(L, C)
        mdp = solve_adaptive_mdp(L, C) if L <= 10 or C <= 4 else None
        em_s = f"{em:6.3f}" if em is not None else "   -- "
        pc_s = f"{pc:6.3f}" if pc is not None else "   -- "
        st_s = f"{st:6.3f}" if st is not None else "   -- "
        md_s = f"{mdp:6.3f}" if mdp is not None else "   -- "
        dl_s = f"{(mdp - em):+7.3f}" if (mdp is not None and em is not None) else "    -- "
        print(f"{L:2d} {C:2d} | {pc_s} {em_s} | {st_s:10s} | {md_s:12s} | {dl_s}")
