#!/usr/bin/env python3
"""Deep verification & optimization check:
1. Check exact NW.plan(L, C) costs at actual fusion36 widths (C=2,3,4,5,6,7) for radix-2 vs wider radix-4 adders.
2. Exact search over ALL reverse carry-pebbling schedules for (L=7, C=3) (14 rows in BM+BM_TAIL!)
   with pay2 (cubic CCZ) and CREDIT / BST0 highest-active-ghost switch — checking if any schedule beats 10.25 T!
3. Test exact 2-row cross-debt coupling & streaming low-C costs of SRT, Svoboda-Tung, and Collapsed NR.
4. Compute exact realistic whole-circuit Q36/Q44/Q54 score projections and the exact theoretical crossover
   where radix-4 would ever beat radix-2 in quantum Toffoli-count arithmetic.
"""

import json
import sys
from pathlib import Path
from functools import lru_cache
import numpy as np

REPO = Path(__file__).resolve().parents[2]
FUSION = REPO / "architecture" / "chair" / "fusion36"
sys.path.insert(0, str(FUSION))
sys.path.insert(0, str(FUSION / "vendor"))

import invsqrt_fc_kit as K
import invsqrt_fc_narrow as NW
from core import Tape, ONE, row, plus


def audit_nw_plan_matrix():
    """Exact NW.plan(L, C) costs and fusion36 actual emitted reverse costs (including pay2 & CREDIT)."""
    res = {}
    for L in range(5, 13):
        row_d = {}
        for C in (2, 3, 4, 5, 6, 7):
            mv, cst = NW.plan(L, C)
            if mv is None:
                row_d[str(C)] = None
            else:
                # Actually emit on Tape with tag="BM" to measure exact expected cost WITH pay2 & CREDIT!
                n = L + 3  # src[0]=ONE, cin=None => free_prefix=1 => L = n - 2 - 1 = n - 3
                width = 2 * n + C + 4
                c = Tape(width)
                tgt = list(range(n))
                src = [ONE] + list(range(n, n + n - 2)) + [ONE, None]
                src = src[:n]
                c.free = list(range(width - 1, 2 * n - 1, -1))
                c.live = 2 * n
                c.tag("BM")
                debts = NW.fwd(c, src, tgt, None)
                start = len(c.ops)
                c.flip(tgt)
                # limit free wires to C
                saved_free = c.free[:]
                c.free = c.free[:C]
                NW.game_add(c, src, tgt, None, debts, C)
                c.free = saved_free
                c.flip(tgt)
                rev_actual = c.toffolis_exp(c.ops[start:])
                row_d[str(C)] = {"plan_static": cst, "actual_with_pay2_credit": rev_actual}
        res[f"L={L}"] = row_d
    return res


def exact_search_L7_C3():
    """Exact shortest-path / DP search over ALL valid main-line carry schedules for L=7, C=3
    with pay2 (cubic CCZ saves 0.5 T per single-step repair? Wait: let's price pay2 EXACTLY!).

    Recall what pay2 does in invsqrt_fc_narrow.py:
      Normally, repairing a ghost g from anchor a (gap d = g - a - 1 carries between a and g):
        place a+1 .. g-1  (d CANDCs -> 0.5 * d T)
        repay g           (CZ -> 0 T)
        remove g-1 .. a+1 (d CANDEs -> 0 T)
      With pay2 (when g-1 is NOT itself a pending ghost):
        place a+1 .. g-2  (d-1 CANDCs -> 0.5 * (d-1) T)
        pay2(g)           (1 conditioned CCZ -> 0.5 * 1 T)
        remove g-2 .. a+1 (0 T)
      Wait: 0.5*(d-1) + 0.5*1 = 0.5*d — SAME Toffoli count, EXCEPT it needs 1 FEWER clean wire (only d-1 instead of d)!
      Wait: why did _roll5_two_clean save 0.125 T on L=5, C=2?!
      Let's check! With a highest-active-ghost switch (BST0) on ghosts G = {g_1 < g_2 < ... < g_k} at the SAME anchor a:
        Instead of independent prob 1/2 repairs:
          - If g_k = 1 (prob 1/2): repair g_k, AND along the way you visit g_{k-1}, ..., g_1 and pay them for FREE (0 T extra!), then BST0 clears g_1..g_{k-1}!
          - Wait: CREDIT in NW.run_moves ALREADY does that exact thing!
        Let's check what happens for L=7, C=3:
        Suppose ghosts at anchor 0 are G = {g1, g2, ...} (with max g_k - 1 <= C+1? No, with pay2, max g_k - 2 <= C! So at C=3, a repair from anchor 0 can reach up to g = 5 using 3 wires: place 1, 2, 3, pay2(5)?? Wait: pay2(5) needs carry 3 on a wire and pays c5 directly with CCZ! So with 3 wires and NO pebbling, you can place 1, 2, 3 and pay2(5), or even place 1, place 2, drop 1, place 3, place 4, pay2(6)!!).
      Let's enumerate ALL valid sequences of (place, remove, ghost, top) for L=7, C=3 and compute exact expected Toffolis
      under the exact BST0/CREDIT + pay2 cost model!
    """
    L, C = 7, 3

    def flush_cost(present, pending, leaving):
        """Compute exact expected repair cost when `leaving` is removed/ghosted, using optimal
        highest-active-ghost BST0 switch for all ghosts anchored at `leaving`."""
        def anchor(g):
            below = [p for p in present if p < g]
            return max(below) if below else 0

        at_a = sorted([g for g in pending if anchor(g) == leaving])
        if not at_a:
            return 0.0
        # Available wires during flush (while `leaving` is still on a wire if leaving > 0, plus other present)
        w_avail = C - len(present)
        # Highest-active-ghost switch: for each g in reversed(at_a), it fires iff g=1 and all higher in at_a are 0!
        # Probability of branch i (0 = highest, 1 = second highest, ...): 2^(-(i+1)).
        # To repair g from anchor `leaving` (gap = g - leaving):
        #   - If gap == 1: 0 T (CZ directly from anchor!)
        #   - If gap == 2: pay2 directly from anchor (1 CCZ = 1 T on that branch, needs 0 wires!)
        #     Wait: if g-1 is ALSO in at_a (a lower ghost), pay2 doesn't visit g-1, so you either pay g-1 separately
        #     (actually g-1 has gap 1 -> 0 T via CZ from anchor anyway!!)!
        #   - In general, to reach node `target = g - 2` (for pay2) or `g - 1` (for repay) from anchor `leaving`
        #     with `w_avail` wires:
        #     Using pay2: need to reach `ell = g - leaving - 2` with `w_avail` wires (cost = peb(ell, w_avail) + 1 for CCZ!),
        #     AND check if g-1 is in at_a: if g-1 is in at_a and wasn't visited, we can either visit g-1 (reach ell=g-leaving-1, cost peb(ell, w_avail))
        #     or let g-1 be handled (Wait: in BST0 switch, if we visit g-1 we pay it for free; if we DON'T visit g-1,
        #     we MUST NOT BST0 g-1! Actually simpler: with `peb(g - leaving - 1, w_avail)`, we visit EVERY node
        #     `leaving+1 .. g-1` on the way, so ALL lower ghosts in at_a are automatically credited for FREE!).
        #   Let's check BOTH options for the highest ghost!
        # Exact cost of reaching `g` from `leaving` while crediting all lower ghosts `sub`:
        tot = 0.0
        # Sort descending: g_0 > g_1 > ... > g_{m-1}
        gs = list(reversed(at_a))
        for idx, g in enumerate(gs):
            prob = 0.5 ** (idx + 1)
            gap = g - leaving
            if gap == 1:
                branch_cost = 0.0
            else:
                # Option 1: reach g-1 (credits all lower ghosts in gs[idx+1:] for free!)
                p1 = NW._peb(gap - 1, w_avail)
                c1 = p1[0] if p1 is not None else float("inf")
                # Option 2: reach g-2 and use pay2(g) (+1 CCZ). Only credits lower ghosts <= g-2!
                # If g-1 is NOT in gs[idx+1:], this credits ALL lower ghosts too!
                if (g - 1) not in gs[idx + 1:]:
                    p2 = NW._peb(gap - 2, w_avail)
                    c2 = (p2[0] + 1) if p2 is not None else float("inf")
                else:
                    # g-1 IS in gs[idx+1:]! If we use pay2(g) without visiting g-1, we can pay g-1 via repay(g-1)
                    # directly from g-2 (0 T!! Because g-2 IS on a wire when we do pay2(g)!! Wait:
                    # pay(g-1) from carry[g-2] is JUST Z(c_{g-2}) + CZ(src[g-2], tgt[g-2]) = 0 Toffolis!!
                    # YES!! That's LITERALLY what _roll5_two_clean lines 281-282 do:
                    #   if (j - 1) in G: pay(j - 1, rc[L_sub], G[j - 1], guard=g)
                    #   pay2(j, rc[L_sub], g)
                    p2 = NW._peb(gap - 2, w_avail)
                    c2 = (p2[0] + 1) if p2 is not None else float("inf")
                branch_cost = min(c1, c2)
                if branch_cost == float("inf"):
                    return None
            tot += prob * branch_cost
        return tot

    # Dijkstra over states (present_frozenset, pending_frozenset, max_placed_bitmask_or_next_new, top_done)
    # Wait: carries must be placed for the first time in increasing order 1..L (because write_sum happens in order,
    # and we only ever need each carry placed once on the main line, except never re-placing on main line?
    # Allow general re-placing on main line too just in case!).
    import heapq
    start = (frozenset(), frozenset(), 0, False)  # (present, pending, placed_mask, top_done)
    goal = (frozenset(), frozenset(), (1 << L) - 1, True)
    dist = {start: 0.0}
    parent = {}
    pq = [(0.0, 0, start)]
    ctr = 0

    def anchor_of(present, g):
        below = [p for p in present if p < g]
        return max(below) if below else 0

    while pq:
        d, _, st = heapq.heappop(pq)
        if d > dist.get(st, float("inf")) + 1e-12:
            continue
        if st == goal:
            break
        present, pending, pmask, top_done = st
        # Action 1: top (if L in present and not top_done and all 1..L placed)
        if not top_done and L in present and pmask == (1 << L) - 1:
            ns = (present, pending, pmask, True)
            nd = d + 1.0
            if nd < dist.get(ns, float("inf")) - 1e-12:
                dist[ns] = nd
                parent[ns] = (st, ("top",))
                ctr += 1
                heapq.heappush(pq, (nd, ctr, ns))
        # Action 2: place k (1..L) if k not in present, (k==1 or k-1 in present), len(present) < C
        if len(present) < C:
            for k in range(1, L + 1):
                if k in present:
                    continue
                if k > 1 and (k - 1) not in present:
                    continue
                # Enforce first-time placement order (optional speedup: if k not in pmask, require k-1 in pmask)
                if not ((pmask >> (k - 1)) & 1) and k > 1 and not ((pmask >> (k - 2)) & 1):
                    continue
                # If k was already pending ghost and we re-place it on main line, we could pay it for free!
                npend = pending - {k}
                ns = (present | {k}, npend, pmask | (1 << (k - 1)), top_done)
                nd = d + 1.0
                if nd < dist.get(ns, float("inf")) - 1e-12:
                    dist[ns] = nd
                    parent[ns] = (st, ("place", k))
                    ctr += 1
                    heapq.heappush(pq, (nd, ctr, ns))
        # Action 3: remove k (free) if k in present and (k==1 or k-1 in present)
        for k in present:
            if k == 1 or (k - 1) in present:
                fc = flush_cost(present, pending, k)
                if fc is not None:
                    npend = frozenset(g for g in pending if anchor_of(present, g) != k)
                    ns = (present - {k}, npend, pmask, top_done)
                    nd = d + fc
                    if nd < dist.get(ns, float("inf")) - 1e-12:
                        dist[ns] = nd
                        parent[ns] = (st, ("remove", k, fc))
                        ctr += 1
                        heapq.heappush(pq, (nd, ctr, ns))
        # Action 4: ghost k if k in present (adds k to pending!)
        for k in present:
            # Don't ghost if k-1 is in present (removing is strictly cheaper!)
            if k == 1 or (k - 1) in present:
                continue
            fc = flush_cost(present, pending, k)
            if fc is not None:
                npend = frozenset(g for g in pending if anchor_of(present, g) != k) | {k}
                ns = (present - {k}, npend, pmask, top_done)
                nd = d + fc
                if nd < dist.get(ns, float("inf")) - 1e-12:
                    dist[ns] = nd
                    parent[ns] = (st, ("ghost", k, fc))
                    ctr += 1
                    heapq.heappush(pq, (nd, ctr, ns))
        # Action 5: final flush at anchor 0 when present is empty and top_done and pending non-empty
        if not present and top_done and pending:
            fc = flush_cost(present, pending, 0)
            if fc is not None:
                ns = (present, frozenset(), pmask, top_done)
                nd = d + fc
                if nd < dist.get(ns, float("inf")) - 1e-12:
                    dist[ns] = nd
                    parent[ns] = (st, ("flush0", fc))
                    ctr += 1
                    heapq.heappush(pq, (nd, ctr, ns))

    # Reconstruct optimal path
    path = []
    cur = goal
    while cur in parent:
        cur, act = parent[cur]
        path.append(act)
    path.reverse()
    return {"L": L, "C": C, "optimal_expected_T": dist.get(goal), "fusion36_current_T": 10.25, "optimal_path": path}


def compute_whole_circuit_implications():
    """Compare realistic whole-circuit Q * (Toffolis + rot_eq + T/4) for all radix-4 architectures
    vs fusion36 Q36 control (59,791.84)."""
    stages = json.loads((REPO / "architecture" / "chair" / "fusion_replay" / "output" / "stages.json").read_text())
    rot_plus_t = stages["rotation_equivalents"] + stages["direct_t"] * 0.25  # 238.884443
    base_T = stages["expected_toffolis"]  # 1422.0
    base_score = stages["expected_score"]  # 59791.83993

    srt = json.loads(Path(__file__).with_name("srt_results.json").read_text())
    st = json.loads(Path(__file__).with_name("svoboda_results.json").read_text())
    cnr = json.loads(Path(__file__).with_name("collapsed_nr_results.json").read_text())

    # Apply each radix-4 replacement to the 4 full-width pairs of DIV2 (8 rows = 128 T)
    # and the 6 full-width pairs of BM (12 rows = 219 T), total 10 pairs = 347 T in control:
    # (Using optimistic ample-ancilla step costs AND realistic qubit counts!)
    cases = []

    # 1. Control fusion36
    cases.append({
        "name": "Control fusion36 (radix-2 non-restoring)",
        "Q": 36,
        "10_pairs_T": 4 * 32.0 + 6 * 36.5,
        "overhead_T": 0.0,
        "total_T": base_T,
        "score": base_score,
        "delta_vs_58k": base_score - 58000.0,
    })

    # 2. Radix-4 SRT (actual gate-level HMR-opt = 62.5 T/step; +11 Karatsuba + 6 digit bits = Q47 min if sharing)
    # Even optimistically ignoring BM low-C penalty and using ample-ancilla 62.5 T/step + 11+11 conversion:
    srt_step = srt["srt_step_ideal"]["step_total_hmr_opt_T"]  # 62.5
    srt_conv = 2 * (7 + 11)  # Q_pos - Q_neg fwd+rev for DIV2 (8b) and BM (12b)
    srt_T = base_T - 347.0 + 10 * srt_step + srt_conv
    # Peak qubits: BM has 34 live + 11 Karatsuba + 6 extra 3-bit digit wires -> >= 47 (or 42 with streaming +20 T/step!)
    cases.append({
        "name": "Radix-4 SRT (Karatsuba 2x7, ample ancillas, 10 pairs)",
        "Q": 47,
        "10_pairs_T": 10 * srt_step,
        "overhead_T": float(srt_conv),
        "total_T": srt_T,
        "score": 47 * (srt_T + rot_plus_t),
        "score_if_Q36_impossible": 36 * (srt_T + rot_plus_t),
    })

    # 2b. Radix-4 SRT with MAGIC 0-T selection oracle & 0-T conversion & impossible Q36!
    srt_oracle_step = 2 * (11.0 + 11.0)  # 44.0 T
    srt_oracle_T = base_T - 347.0 + 10 * srt_oracle_step
    cases.append({
        "name": "Radix-4 SRT LOWER BOUND (0-T magic selection, 0-T conv, impossible Q36)",
        "Q": 36,
        "10_pairs_T": 10 * srt_oracle_step,
        "overhead_T": 0.0,
        "total_T": srt_oracle_T,
        "score": 36 * (srt_oracle_T + rot_plus_t),
    })

    # 3. Biased-Residual Svoboda-Tung K=12 (56.0 T/step + 224 T prescale + Q54)
    st_step = st["gate_level_k12_step"]["step_total_T"]  # 56.0
    st_ov = 224.0 + srt_conv
    st_T = base_T - 347.0 + 10 * st_step + st_ov
    cases.append({
        "name": "Svoboda-Tung K=12 biased residual (10 pairs + prescale)",
        "Q": 54,
        "10_pairs_T": 10 * st_step,
        "overhead_T": st_ov,
        "total_T": st_T,
        "score": 54 * (st_T + rot_plus_t),
        "score_if_Q36_impossible": 36 * (st_T + rot_plus_t),
    })

    # 4. Collapsed 2-Digit Non-Restoring (47.5 T/step + 16 T precompute 3d, +9 wires -> Q45)
    cnr_step = cnr["collapsed_nr_step"]["step_total_T"]  # 47.5
    cnr_T = base_T - 347.0 + 10 * cnr_step + 16.0
    cases.append({
        "name": "Collapsed 2-Digit Non-Restoring (precomputed 3d, 10 pairs)",
        "Q": 45,
        "10_pairs_T": 10 * cnr_step,
        "overhead_T": 16.0,
        "total_T": cnr_T,
        "score": 45 * (cnr_T + rot_plus_t),
        "score_if_Q36_impossible": 36 * (cnr_T + rot_plus_t),
    })

    return cases


def main():
    nw_mat = audit_nw_plan_matrix()
    print("=== 1. ACTUAL NW.game_add REVERSE COSTS (L=5..12, C=2..7) ===")
    for k, v in nw_mat.items():
        parts = []
        for c, d in v.items():
            val = " None" if d is None else f"{d['actual_with_pay2_credit']:5.2f}"
            parts.append(f"C={c}:{val}")
        print(f"  {k:4s} | " + "  ".join(parts))

    peb = exact_search_L7_C3()
    print("\n=== 2. EXACT OPTIMAL REVERSE PEBBLING SEARCH FOR (L=7, C=3) ===")
    print(json.dumps(peb, indent=2))

    whole = compute_whole_circuit_implications()
    print("\n=== 3. WHOLE-CIRCUIT SCORE COMPARISON (benchmark Q36 = 59,791.84, target < 58,000) ===")
    for c in whole:
        print(f"  {c['name']}")
        print(f"    Q={c['Q']:2d}  10_pairs={c['10_pairs_T']:6.2f}  ov={c['overhead_T']:5.1f}  tot_T={c['total_T']:7.2f}  score={c['score']:10.2f}"
              + (f"  (if Q36: {c['score_if_Q36_impossible']:.2f})" if "score_if_Q36_impossible" in c else ""))

    out = {"nw_plan_matrix": nw_mat, "exact_pebbling_L7_C3": peb, "whole_circuit_comparison": whole}
    Path(__file__).with_name("bounds_and_pebbling.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
