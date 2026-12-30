#!/usr/bin/env python3
"""
Exact solver for reverse-adder carry schedules with:
  - standard place / remove / ghost / repay
  - pay2 (0-extra-wire cubic CCZ phase repayment from carry g-2)
  - exact joint CREDIT / BIT_STORE0 probability tracking
  - recursive ghosting inside repairs (like _roll5_two_clean)
  - comparison against fusion36's current NW.plan(L, C) and actual game_add emitted costs!
"""
import functools
import sys
from pathlib import Path
import itertools

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "vendor"))

import invsqrt_fc_narrow as NW
from core import Tape, ONE


def actual_game_add_cost(L, C, *, use_pay2=True, top_phase=False):
    """Build an actual Tape running NW.fwd + NW.game_add for generic wire src and cin."""
    n = L + 2
    c = Tape(22 + n + n + 1 + C)
    # Allocate wires cleanly outside 0..21? No, just use Tape with enough width.
    width = 2 * n + 1 + C
    c = Tape(width)
    c.free = list(range(width - 1, 2 * n, -1))
    c.live = 2 * n + 1
    src = list(range(0, n))
    tgt = list(range(n, 2 * n))
    cin = 2 * n
    c.tag("BM" if use_pay2 else "DIV1")
    debts = {i: c.bit() for i in range(1, L + 1)}
    i0 = len(c.ops)
    tp = c.bit() if top_phase else None
    if top_phase:
        src[-1] = None
    NW.game_add(c, src, tgt, cin, debts, C, top_phase=tp)
    return c.toffolis_exp(c.ops[i0:])


@functools.lru_cache(maxsize=None)
def peb_pay2(ell, w):
    """Minimum expected Toffoli-count (in units of 1.0 when guard=1) to repay a single ghost
    at relative offset `ell` above anchor (so carry `ell-1` is needed for repay, or `ell-2` for pay2),
    using at most `w` clean wires and NO internal ghosting (all internal wires cleanly removed).
    Returns (cost_when_active, has_pay2, moves) or None.
    """
    import collections
    if ell == 1:
        # anchor is g-1: direct repay (CZ), 0 Tof!
        return 0, ()
    if ell == 2:
        # anchor is g-2: pay2 directly (1 CCZ, 0 wires)!
        return 1, (("pay2",),)
    # Need to put either (ell-1) on a wire (for 0-cost repay) OR (ell-2) on a wire (for 1-cost pay2)
    # and clean up all wires back to empty set!
    if w <= 0:
        return None
    start = (frozenset(), 0)
    goal = (frozenset(), 1)
    dist = {start: 0}
    prev = {start: None}
    dq = collections.deque([start])
    while dq:
        st = dq.popleft()
        S, ph = st
        dcur = dist[st]
        if st == goal:
            break
        nxt = []
        if ph == 0:
            if (ell - 1) in S:
                nxt.append(((S, 1), 0, ("repay",)))
            if (ell - 2) in S:
                nxt.append(((S, 1), 1, ("pay2",)))
        for i in range(1, ell):
            if i == 1 or (i - 1) in S:
                if i in S:
                    nxt.append(((S - {i}, ph), 0, ("remove", i)))
                elif len(S) < w:
                    nxt.append(((S | {i}, ph), 1, ("place", i)))
        for ns, wt, mv in nxt:
            nd = dcur + wt
            if ns not in dist or nd < dist[ns]:
                dist[ns] = nd
                prev[ns] = (st, mv)
                if wt == 0:
                    dq.appendleft(ns)
                else:
                    dq.append(ns)
    if goal not in dist:
        return None
    mv, st = [], goal
    while prev[st] is not None:
        st, m_ = prev[st]
        mv.append(m_)
    return dist[goal], tuple(reversed(mv))


@functools.lru_cache(maxsize=None)
def repair_set_cost(rel_ghosts, w):
    """Exact minimum expected repair cost for a frozenset of pending ghosts (relative to anchor 0)
    all flushed simultaneously at anchor 0 with `w` clean wires, using highest-active-ghost switch
    (BIT_STORE0 cascade) AND pay2 AND pay (0-cost repay of intermediate ghosts while passing through)
    AND recursive ghosting inside a repair if needed!
    rel_ghosts: sorted tuple of positive integers (e.g. (2, 4) means ghosts at anchor+2, anchor+4).
    """
    if not rel_ghosts:
        return 0.0, ()
    # Highest-active-ghost dispatch:
    # Let ghosts be g_1 < g_2 < ... < g_m (independent fair bits before this flush).
    # In the dispatch for g_k (guarded by g_k & ~g_{k+1} & ... & ~g_m, prob 2^{-(m-k+1)}):
    # Actually, we can choose ANY subset of ghosts to credit!
    # Standard optimal order: repair largest ghost g_m first (prob 1/2).
    # While repairing g_m, any lower ghost g_j whose node g_j is placed OR whose predecessor g_j-1
    # is placed (so repay(g_j) is 0 Tof!) can be credited for FREE (0 Tof) and BST0'd by g_m!
    # Wait: if we reach node g_m - 2 (for pay2(g_m)), every node 1..g_m-2 is visited, so:
    #   - Every ghost g_j <= g_m - 1 has g_j - 1 <= g_m - 2 visited -> CAN BE CREDITED FOR FREE (0 Tof)!!
    # Check that!!
    #   If g_j <= g_m - 2: node g_j is placed (Z(c_{g_j}, b_{g_j}) is 0 Tof -> BST0(b_{g_j}, b_{g_m}))!
    #   If g_j == g_m - 1: node g_m - 2 is placed -> repay(g_m - 1, b_{g_m - 1}) under b_{g_m} is CZ (0 Tof -> BST0(b_{g_m-1}, b_{g_m}))!
    # THEREFORE: EVERY SINGLE LOWER GHOST g_j < g_m IS CREDITED FOR FREE (0 Tof) BY REPAIRING g_m!!
    # So the event that g_k runs is (b_{g_k} == 1 and all b_{g_r} == 0 for r > k), prob = 2^{-(m - k + 1)}!
    m = len(rel_ghosts)
    total = 0.0
    detail = []
    for idx, g in enumerate(rel_ghosts):
        prob = 0.5 ** (m - idx)
        # Cost to repay single ghost g from anchor 0 using w clean wires:
        # Option A: no internal ghosting (peb_pay2)
        best_c = float("inf")
        best_d = None
        res = peb_pay2(g, w)
        if res is not None:
            best_c = float(res[0])
            best_d = ("peb", g, res[0])
        # Option B: internal ghosting inside the repair (only helps if g - 2 > w)
        # Wait: if we compute up to g-2 using ghosting inside this repair, that's exact DP
        # on (L_sub = g - 2, w) with no top, paying pay2(g) at the peak!
        if g - 2 > w:
            # Find cheapest way to visit g-2 and return to empty using w wires (with internal ghosts)
            sub_c, sub_d = visit_cost_with_ghosts(g - 2, w)
            if sub_c + 1.0 < best_c:
                best_c = sub_c + 1.0
                best_d = ("rec_pay2", g, sub_c + 1.0, sub_d)
            sub_c1, sub_d1 = visit_cost_with_ghosts(g - 1, w)
            if sub_c1 < best_c:
                best_c = sub_c1
                best_d = ("rec_repay", g, sub_c1, sub_d1)
        if best_c == float("inf"):
            return float("inf"), None
        total += prob * best_c
        detail.append((g, prob, best_d))
    return total, tuple(detail)


@functools.lru_cache(maxsize=None)
def visit_cost_with_ghosts(target, C):
    """Minimum expected cost to start from present={}, reach target in present, and return to present={},
    using at most C wires, with pay2 + exact CREDIT flushing! (Does NOT include top() or pay2 at target.)"""
    # Exact Dijkstra over state = (present_frozenset, pending_frozenset, visited_target_bool, max_placed_needed)
    # Since we only need to visit target (not write sums for intermediate nodes? Wait: we only need
    # monotonic reachability up to target). For exactness, track (present, pending, done_target).
    import heapq
    start = (frozenset(), frozenset(), target == 0)
    goal = (frozenset(), frozenset(), True)
    dist = {start: 0.0}
    pq = [(0.0, start)]
    parent = {start: None}
    while pq:
        d, st = heapq.heappop(pq)
        if d > dist[st] + 1e-12:
            continue
        if st == goal:
            # reconstruct
            path = []
            cur = st
            while parent[cur] is not None:
                cur, mv = parent[cur]
                path.append(mv)
            return d, tuple(reversed(path))
        pres, pend, done = st
        def anchor(g, pset):
            below = [p for p in pset if p < g]
            return max(below) if below else 0
        # Possible actions:
        # 1. place(k) for k in 1..target if (k-1==0 or k-1 in pres) and k not in pres and len(pres) < C
        #    (only place if not done, or wait: never need to place after done unless flushing, which repair_set_cost handles!)
        if not done:
            for k in range(1, target + 1):
                if k not in pres and (k == 1 or (k - 1) in pres) and len(pres) < C:
                    npres = pres | {k}
                    ndone = done or (k == target)
                    ns = (npres, pend, ndone)
                    nd = d + 1.0
                    if nd < dist.get(ns, float("inf")) - 1e-12:
                        dist[ns] = nd
                        parent[ns] = (st, ("place", k))
                        heapq.heappush(pq, (nd, ns))
        # 2. remove(k) or ghost(k) for k in pres:
        #    First flush any pending ghosts whose anchor is k!
        for k in sorted(pres):
            to_flush = tuple(sorted(g - k for g in pend if anchor(g, pres) == k))
            if to_flush:
                # available wires for flush: C - len(pres)
                fc, fd = repair_set_cost(to_flush, C - len(pres))
                if fc == float("inf"):
                    continue
                npend = frozenset(g for g in pend if anchor(g, pres) != k)
            else:
                fc = 0.0
                npend = pend
            # 2a. remove(k) if k==1 or k-1 in pres
            if k == 1 or (k - 1) in pres:
                ns = (pres - {k}, npend, done)
                nd = d + fc
                if nd < dist.get(ns, float("inf")) - 1e-12:
                    dist[ns] = nd
                    parent[ns] = (st, ("remove", k, to_flush))
                    heapq.heappush(pq, (nd, ns))
            # 2b. ghost(k) (only useful if k > 1 and (k-1) not in pres, OR to free wire when k-1 not present;
            #     Wait: even if k-1 IS present, remove(k) strictly dominates ghost(k)!)
            else:
                ns = (pres - {k}, npend | {k}, done)
                nd = d + fc
                if nd < dist.get(ns, float("inf")) - 1e-12:
                    dist[ns] = nd
                    parent[ns] = (st, ("ghost", k, to_flush))
                    heapq.heappush(pq, (nd, ns))
        # 3. If done and pres is empty and pend is non-empty: flush at anchor 0!
        if done and not pres and pend:
            to_flush = tuple(sorted(pend))
            fc, fd = repair_set_cost(to_flush, C)
            if fc < float("inf"):
                ns = (frozenset(), frozenset(), True)
                nd = d + fc
                if nd < dist.get(ns, float("inf")) - 1e-12:
                    dist[ns] = nd
                    parent[ns] = (st, ("flush0", to_flush, fd))
                    heapq.heappush(pq, (nd, ns))
    return float("inf"), None


def solve_game_exact(L, C):
    """Exact optimal carry-game schedule for L carries (every 1..L must be placed at least once
    in order 1..L, top() executed with L present, and all wires cleaned up) in C clean wires!
    Uses Dijkstra over (highest_placed, present, pending, top_done).
    Note: carries 1..L are placed in order (each k placed for first time requires k-1 present).
    """
    import heapq
    start = (0, frozenset(), frozenset(), False)
    goal = (L, frozenset(), frozenset(), True)
    dist = {start: 0.0}
    pq = [(0.0, start)]
    parent = {start: None}
    while pq:
        d, st = heapq.heappop(pq)
        if d > dist[st] + 1e-12:
            continue
        if st == goal:
            path = []
            cur = st
            while parent[cur] is not None:
                cur, mv = parent[cur]
                path.append(mv)
            return d, tuple(reversed(path))
        hi, pres, pend, top_done = st

        def anchor(g, pset):
            below = [p for p in pset if p < g]
            return max(below) if below else 0

        # 1. Advance hi -> hi + 1 (place(hi+1))
        if hi < L and len(pres) < C and (hi == 0 or hi in pres):
            k = hi + 1
            ns = (k, pres | {k}, pend, top_done)
            nd = d + 1.0
            if nd < dist.get(ns, float("inf")) - 1e-12:
                dist[ns] = nd
                parent[ns] = (st, ("place", k))
                heapq.heappush(pq, (nd, ns))

        # 2. Also allow re-placing an already-placed carry k <= hi unconditionally (cost 1.0)
        #    (in case unconditional re-place ever beats ghosting! Usually doesn't, check!)
        for k in range(1, hi + 1):
            if k not in pres and len(pres) < C and (k == 1 or (k - 1) in pres):
                # Re-placing k when k is in pend also pays pend[k] for 0 Tof!
                npend = pend - {k}
                ns = (hi, pres | {k}, npend, top_done)
                nd = d + 1.0
                if nd < dist.get(ns, float("inf")) - 1e-12:
                    dist[ns] = nd
                    parent[ns] = (st, ("replace", k))
                    heapq.heappush(pq, (nd, ns))

        # 3. Execute top() if hi == L and L in pres and not top_done
        if hi == L and (L == 0 or L in pres) and not top_done:
            ns = (hi, pres, pend, True)
            nd = d + 1.0
            if nd < dist.get(ns, float("inf")) - 1e-12:
                dist[ns] = nd
                parent[ns] = (st, ("top",))
                heapq.heappush(pq, (nd, ns))

        # 4. Remove or ghost any k in pres
        for k in sorted(pres):
            to_flush = tuple(sorted(g - k for g in pend if anchor(g, pres) == k))
            if to_flush:
                fc, fd = repair_set_cost(to_flush, C - len(pres))
                if fc == float("inf"):
                    continue
                npend = frozenset(g for g in pend if anchor(g, pres) != k)
            else:
                fc = 0.0
                npend = pend
            if k == 1 or (k - 1) in pres:
                ns = (hi, pres - {k}, npend, top_done)
                nd = d + fc
                if nd < dist.get(ns, float("inf")) - 1e-12:
                    dist[ns] = nd
                    parent[ns] = (st, ("remove", k, to_flush))
                    heapq.heappush(pq, (nd, ns))
            else:
                # Can ghost k!
                # Option 4b1: defer ghost k into pend
                ns = (hi, pres - {k}, npend | {k}, top_done)
                nd = d + fc
                if nd < dist.get(ns, float("inf")) - 1e-12:
                    dist[ns] = nd
                    parent[ns] = (st, ("ghost", k, to_flush))
                    heapq.heappush(pq, (nd, ns))
                # Option 4b2: immediately flush ghost k at its anchor a (inline pay2!)
                a = anchor(k, pres)
                # Note: flushing k immediately also flushes any other ghosts at a? Not necessarily, just k!
                # Available wires after freeing k: C - len(pres) + 1
                ic, idet = repair_set_cost((k - a,), C - len(pres) + 1)
                if ic < float("inf"):
                    ns2 = (hi, pres - {k}, npend, top_done)
                    nd2 = d + fc + ic
                    if nd2 < dist.get(ns2, float("inf")) - 1e-12:
                        dist[ns2] = nd2
                        parent[ns2] = (st, ("inline_ghost", k, a, ic, to_flush))
                        heapq.heappush(pq, (nd2, ns2))

        # 5. If top_done and pres is empty and pend non-empty: flush at anchor 0!
        if top_done and not pres and pend:
            to_flush = tuple(sorted(pend))
            fc, fd = repair_set_cost(to_flush, C)
            if fc < float("inf"):
                ns = (hi, frozenset(), frozenset(), True)
                nd = d + fc
                if nd < dist.get(ns, float("inf")) - 1e-12:
                    dist[ns] = nd
                    parent[ns] = (st, ("flush0", to_flush, fd))
                    heapq.heappush(pq, (nd, ns))

    return float("inf"), None


if __name__ == "__main__":
    print(f"{'L':>2s} {'C':>2s} | {'L+1':>4s} {'0.5(L-C)':>8s} | {'fusion36':>8s} {'exact_opt':>9s} {'delta':>7s} | best schedule summary")
    print("-" * 105)
    pairs = [
        (4, 2), (5, 2), (6, 2), (7, 2),
        (4, 3), (5, 3), (6, 3), (7, 3), (8, 3), (9, 3),
        (5, 4), (6, 4), (7, 4), (8, 4), (9, 4), (10, 4),
        (6, 5), (7, 5), (8, 5), (9, 5), (10, 5), (11, 5),
        (8, 6), (9, 6), (10, 6),
        (9, 7),
    ]
    for L, C in pairs:
        lb = L + 1 + 0.5 * max(0, L - C)
        mv, p_cost = NW.plan(L, C)
        if mv is not None:
            f36 = actual_game_add_cost(L, C, use_pay2=True)
        else:
            f36 = float("inf")
        opt_c, opt_path = solve_game_exact(L, C)
        delta = opt_c - f36 if f36 < float("inf") else float("nan")
        # summarize ghosts/flushes
        summary = [x for x in opt_path if x[0] not in ("place", "top") and not (x[0] == "remove" and not x[2])] if opt_path else []
        print(f"{L:2d} {C:2d} | {L+1:4d} {lb:8.3f} | {f36:8.3f} {opt_c:9.3f} {delta:+7.3f} | {summary[:5]}")
