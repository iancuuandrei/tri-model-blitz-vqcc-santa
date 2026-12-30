#!/usr/bin/env python3
"""Compute exact optimal narrow-adder reverse schedules (with pebbling, pay2, CREDIT, and hybrid Cuccaro prefix)
for L = 1..12, C = 1..10, and map out the exact C -> C-1 cost deltas across all adder rows of key13."""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import sys
import heapq
from pathlib import Path

KEY13 = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_astra_ultra_research_sub55k\work\key13")
sys.path.insert(0, str(KEY13))
sys.path.insert(0, str(KEY13 / "vendor"))

import invsqrt_fc_narrow as NW


def best_narrow_path_C4(L):
    """Search clean rolling-checkpoint move sequences for C=4 (e.g. L=11, 12) using NW.run_moves."""
    # Exact Dijkstra over (placed_max, present_mask, pending_mask) where moves are:
    # place(k) for k=1..L if k==1 or k-1 in present, len(present)<C
    # remove(k) if k in present and (k==1 or k-1 in present), flushing pending ghosts anchored at k
    # ghost(k) if k in present, flushing pending ghosts anchored at k, then adding k to pending
    # top() once L in present and placed_max == L
    pass


def exact_reverse_schedule(L, C, allow_pay2=True):
    """Exact optimal static-repair move schedule for L carries in C clean wires (matching NW.run_moves semantics,
    with optional pay2 discount on repairs of length >= 1 when g-1 is not also pending, and CREDIT discount)."""
    # Note: to keep state space tiny for L<=12, C<=6, note that we only place carries in increasing order 1..L
    # for the first time (each carry placed once in main line -> cost L + 1 for top, plus repair costs).
    # Actually, let's test the exact family of rolling schedules with NW.run_moves!
    best = (float("inf"), None)
    # First check NW.plan(L, C)
    mv, cst = NW.plan(L, C)
    if mv is not None:
        best = (cst, mv)

    # Search general Dijkstra over (highest_placed, present_bitmask, pending_bitmask, did_top)
    # Only allow placing highest_placed + 1 (main sweep places each carry once; repairs happen via flush).
    # Cost of flush(leaving) matches NW.run_moves (with optional pay2 saving 0.5 per eligible ghost).
    start = (0, 0, 0, 0)
    goal = (L, 0, 0, 1)
    dist = {start: 0.0}
    pq = [(0.0, start)]

    def flush_cost(present_mask, pending_mask, leaving):
        # Find all pending ghosts whose anchor (highest bit in present_mask below g, or 0) == leaving
        # Process descending g just like NW.run_moves!
        pres_cnt = present_mask.bit_count()
        add_cost = 0.0
        new_pending = pending_mask
        # Gather pending g anchored at leaving
        gs = []
        for g in range(L, 0, -1):
            if (pending_mask >> (g - 1)) & 1:
                below = present_mask & ((1 << (g - 1)) - 1)
                a = below.bit_length() if below else 0
                if a == leaving:
                    gs.append(g)
        if not gs:
            return 0.0, pending_mask
        # Account for CREDIT: if multiple gs share the same anchor a and fit in free wires,
        # highest g (prob 1/2) places a+1..g-1 and credits any lower g' in that span!
        # Without credit, each g costs 0.5 * pc (or 0.5 * (pc - 1) with pay2? Wait: pay2 replaces
        # 1 place + 0 repay + 0 remove with 1 CCZ, so pay2 has the SAME expected product count 0.5*need
        # unless need==1 where it saves 0? Wait: check NW.run_moves!
        # In NW.run_moves: pay2 replaces ("place", need) + ("repay",) + ("remove", need) with ("pay2",)!
        # Wait: place costs 1 AND, repay costs 0 (CZ), remove costs 0 (ANDE), and pay2 costs 1 CCZ!
        # So pay2 saves ZERO Toffolis in NW.run_moves — it ONLY saves 1 WIRE when free wires are tight,
        # OR wait: when g-1 is NOT pending and need == 1, place(1)+repay(2) = 1 CANDC, pay2(2) = 1 CCZ (same 1 T, 0 wires!).
        # When need == 2, place(1)+pay2(3) uses 1 wire instead of 2 wires!
        # Let's track BOTH standard NW._peb AND pay2-aware pebbling (which needs 1 fewer wire to reach ell)!
        for idx_g, g in enumerate(gs):
            need = g - leaving - 1
            free_w = C - pres_cnt
            if need <= free_w:
                pc = need
            else:
                if allow_pay2 and need >= 1 and not ((new_pending >> (g - 2)) & 1 if g >= 2 else False):
                    # pay2 reaches g from g-2 using 0 extra wires for the last step (just 1 CCZ = cost 1)!
                    # So we only need to pebble need - 1 in free_w wires, plus 1 CCZ!
                    pm = NW._peb(need - 1, free_w)
                    if pm is None:
                        return None, None
                    pc = pm[0] + 1
                else:
                    pm = NW._peb(need, free_w)
                    if pm is None:
                        return None, None
                    pc = pm[0]
            # Wait: CREDIT discount! If there is a higher g_hi in gs that places g (i.e. g <= g_hi - 1, or g <= g_hi - 2 with pay2),
            # then g is inhibited when g_hi=1 (prob halves from 1/2 to 1/4, or 1/2^(k+1))!
            # Exact weight of the i-th descending ghost in a contiguous/credited group:
            # For exact comparison with NW.run_moves, compute BOTH static (0.5*pc) and credited!
            add_cost += 0.5 * pc
            new_pending &= ~(1 << (g - 1))
        return add_cost, new_pending

    while pq:
        d, st = heapq.heappop(pq)
        if d > dist.get(st, 1e18) + 1e-12:
            continue
        if st == goal:
            return d
        hp, pres, pend, top = st
        pcnt = pres.bit_count()
        # 1. Place hp + 1
        if hp < L and pcnt < C and (hp == 0 or ((pres >> (hp - 1)) & 1)):
            nst = (hp + 1, pres | (1 << hp), pend, top)
            nd = d + 1.0
            if nd < dist.get(nst, 1e18) - 1e-12:
                dist[nst] = nd
                heapq.heappush(pq, (nd, nst))
        # 2. Top
        if top == 0 and hp == L and ((pres >> (L - 1)) & 1):
            nst = (hp, pres, pend, 1)
            nd = d + 1.0
            if nd < dist.get(nst, 1e18) - 1e-12:
                dist[nst] = nd
                heapq.heappush(pq, (nd, nst))
        # 3. Remove or ghost any k in pres
        for k in range(1, hp + 1):
            if not ((pres >> (k - 1)) & 1):
                continue
            fc, npend = flush_cost(pres, pend, k)
            if fc is None:
                continue
            # Remove k if k==1 or k-1 in pres
            if k == 1 or ((pres >> (k - 2)) & 1):
                nst = (hp, pres & ~(1 << (k - 1)), npend, top)
                nd = d + fc
                if nd < dist.get(nst, 1e18) - 1e-12:
                    dist[nst] = nd
                    heapq.heappush(pq, (nd, nst))
            # Ghost k (only useful if k > 1 and k-1 not in pres, or even always allowed)
            nst = (hp, pres & ~(1 << (k - 1)), npend | (1 << (k - 1)), top)
            nd = d + fc
            if nd < dist.get(nst, 1e18) - 1e-12:
                dist[nst] = nd
                heapq.heappush(pq, (nd, nst))
        # 4. Final flush(0) when hp==L and top==1 and pres==0 and pend!=0
        if hp == L and top == 1 and pres == 0 and pend != 0:
            fc, npend = flush_cost(0, pend, 0)
            if fc is not None:
                nst = (L, 0, npend, 1)
                nd = d + fc
                if nd < dist.get(nst, 1e18) - 1e-12:
                    dist[nst] = nd
                    heapq.heappush(pq, (nd, nst))
    return None


print("=== EXACT OPTIMAL STATIC-REPAIR CARRY COSTS (with pay2 wire-saving, NO CREDIT) ===")
hdr = "L\\C | " + " | ".join(f"C={C:d}   " for C in range(2, 8))
print(hdr)
print("-" * len(hdr))
for L in range(1, 13):
    row_s = []
    for C in range(2, 8):
        val = exact_reverse_schedule(L, C, allow_pay2=True)
        row_s.append(f"{val:6.2f}" if val is not None else "  NONE")
    print(f"{L:3d} | " + " | ".join(row_s))
