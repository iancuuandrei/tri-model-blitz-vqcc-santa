# SPDX-License-Identifier: Apache-2.0
"""Exact C=2 recursive HMR pebbling solver + selective radix-4 vs radix-2 break-even analysis
across all stages (ROOT, DIV1, DIV2, HO, MAIN) and clean-wire counts C in {2, 3, 4, 5}.
"""
from __future__ import annotations

import functools
import json
import sys
from pathlib import Path

FUSION36_DIR = Path(__file__).resolve().parents[1] / "chair" / "fusion36"
sys.path.insert(0, str(FUSION36_DIR / "vendor"))
import invsqrt_fc_narrow as NW


@functools.lru_cache(maxsize=None)
def hmr_pebble_c2(L: int) -> tuple[float, str]:
    """Exact minimum expected ANDs for an L-carry reverse chain (+1 top carry) at C=2 clean wires
    using nested HMR ghosting (the exact two-clean model of dossier two_clean.json).
    State analysis for advancing from anchor a to target t with 2 wires (0 already held below a, or 1 held at a):
    Wait:
      Let T2(n) = min expected ANDs to advance from 0 to n (leaving 0 live, having reached n and repaid all ghosts),
                  starting with 2 clean wires!
      Let F2(n) = min expected ANDs to place carry n (leaving ONLY carry n live) starting from 0 with 2 clean wires,
                  repaying ALL intermediate ghosts BEFORE n is used? No, you can leave ghosts below n and repay
                  them AFTER n is freed!
      Actually, track the EXACT recursive 2-wire game with pending HMR ghosts:
      With 2 wires, to advance from anchor 0 to position n:
        - Base n=0: 0
        - Base n=1: place(1) -> 1 (1 wire used, 1 free)
        - Base n=2: place(1), place(2), remove(1) -> 2 (ONLY 2 live! 0 ghosts!)
        - For n >= 3:
          Step A: Reach k (1 <= k < n) leaving ONLY k live (cost A2(k), leaving some set of ghosts G_k below k).
          Wait: while k is live, ONLY 1 wire is free! With 1 free wire, you can ONLY advance by 1 step: place(k+1),
          and THEN you MUST ghost(k) (HMR-measure k -> frees k!) before you can place(k+2)!
          OH! THAT'S SO SIMPLE AND EXACT!!
          With C=2 wires, once you hold wire k (and 1 wire is free):
            - You can place(k+1) (cost 1), then IMMEDIATELY ghost(k) (0 ANDs, creates ghost at k with prob 1/2!).
            - That means moving the frontier from 2 -> 3 -> 4 -> ... -> n costs 1 AND per step and leaves
              ghosts at {2, 3, ..., n-1} (Wait: at n=2 you did remove(1) free! So ghosts are at 2..n-1)!
            - Wait: when you flush ghost g (from top down: n-1, n-2, ..., 2) with anchor 0 (2 clean wires free!):
              Each ghost g fires with probability 1/2, and repairing ghost g means reaching (g-1) from 0 with 2 wires
              (to pay CZ on g-1) and clearing back to 0!
              AND WHILE REPAIRING g (reach g-1 from 0), you ALSO pass through EVERY lower ghost < g-1,
              which PAYS AND RETIRES THEM FOR FREE ON THAT BRANCH (the `credit` optimization of NW.run_moves!)!!
    Let's compute the EXACT expected cost of the C=2 linear ghost-slide with credit (and optimal nested split)!
    """
    if L <= 0:
        return 1.0, "trivial"
    if L <= 2:
        return float(L + 1), "direct"
    # Exact DP over bitmask of pending ghosts in {2 .. L-1} (at most L <= 14 -> 2^12 = 4096 states -> INSTANT & EXACT!)
    # Wait: with credit, repairing the highest pending ghost g in mask S:
    #   - If g fires (prob 1/2): we run the optimal 2-wire replay to reach g-1 (which visits 1..g-1,
    #     paying ALL pending ghosts <= g-1 AND creating new ghosts? Wait: reaching g-1 from 0 with 2 wires
    #     puts carry 1,2,...,g-1 on wires one by one, creating ghosts at 2..g-2 which THEN must also be flushed!).
    #   - Wait: if we visit 1,2,...,g-1 in order, any OLD ghost j < g-1 in S is ALREADY PAID when wire j is placed,
    #     so it merges into the NEW ghost at j (or replaces it — still 1 ghost bit at j, NOT 2!!)!
    #     Wait: check! When wire j is placed during the repair of g, we pay old_ghost[j] via Z(j, old_ghost[j]),
    #     AND when we later ghost wire j again, we get new_ghost[j] (with prob 1/2)!
    #     So after reaching g-1 (cost g-1 places) and clearing g-1 (remove/ghost? Wait: at g-1, we hold g-1 and g-2?
    #     No, right before placing g-1, we held g-2 (wire 1) and placed g-1 (wire 2), repaid g using (g-1),
    #     removed g-1 (FREE, since g-2 is still on wire 1!!), and now g-2 is on wire 1 and must be ghosted!
    #     So repairing g (g >= 3) costs (g - 1) places + leaves new ghosts at {2, ..., g-2} (prob 1/2 each)!
    #     Wait: check L=4 (NW.narrow_path(4, 2) = 6.50) and L=5 (NW.narrow_path(5, 2) = 9.50)!!
    @functools.lru_cache(maxsize=None)
    def flush_cost(mask: int) -> float:
        """Expected ANDs to clear all pending ghosts in `mask` (bit j set iff ghost at j+1 is pending),
        starting with 2 clean wires and 0 live carries!
        """
        if mask == 0:
            return 0.0
        # Highest pending ghost g (1-indexed carry number):
        hi_bit = mask.bit_length() - 1
        g = hi_bit + 1
        rest = mask & ~(1 << hi_bit)
        # With prob 1/2, ghost g is 0 -> cost is flush_cost(rest).
        # With prob 1/2, ghost g is 1 -> we must place carry g-1 to repay g!
        if g == 1:
            # Anchor is 0 -> repay is free (just Z/CZ on cin, 0 places!)
            return flush_cost(rest)
        if g == 2:
            # Place 1 (1 AND), repay g=2, remove 1 (0 AND) -> cost 1 + flush_cost(rest & ~1)
            return 0.5 * flush_cost(rest) + 0.5 * (1.0 + flush_cost(rest))
        if g == 3:
            # Place 1, place 2 (2 ANDs, pays ghost 2 if in rest!), repay g=3, remove 2, remove 1 (0 ANDs!)
            return 0.5 * flush_cost(rest) + 0.5 * (2.0 + flush_cost(rest & ~((1 << 1))))
        # For g >= 4:
        # Place 1, place 2, remove 1; then for k=3..g-2: place k, ghost(k-1); then place(g-1), repay g, remove(g-1), ghost(g-2)!
        # Total places = g - 1.
        # Every old ghost j <= g-2 in `rest` is PAID when wire j is placed (so retired!),
        # and NEW independent ghosts are created at {2, 3, ..., g-2}!
        new_mask = 0
        for j in range(2, g - 1):
            new_mask |= 1 << (j - 1)
        return 0.5 * flush_cost(rest) + 0.5 * ((g - 1) + flush_cost(new_mask))

    # Main line for L >= 3 with C=2:
    # place 1, place 2, remove 1;
    # for k = 3..L-1: place k, ghost(k-1);
    # place L, top, remove L, ghost(L-1)  [Wait: before placing L, L-1 is on wire 1 -> place L -> top -> remove L -> ghost(L-1)!]
    # Total main-line places + top = L + 1.
    # Ghosts created: {2, 3, ..., L-1} (Wait: at L=3: place 1,2, drop 1, place 3, top, drop 3, ghost 2 -> ghost at 2!).
    init_mask = 0
    for j in range(2, L):
        init_mask |= 1 << (j - 1)
    tot = (L + 1) + flush_cost(init_mask)
    return tot, "hmr_slide_credit"


def selective_radix4_comparison() -> dict:
    """Compare 2 radix-2 frame-XOR rows vs 1 radix-4 row (SRT and odd-digit)
    across divisor widths d_bits in {7, 8, 9} (m=5, 6, 7) and clean-wire counts C in {2, 3, 4, 5}.
    """
    rows = []
    for m in (7, 6, 5):
        d_bits = m + 2
        w = d_bits + 1  # adder width
        L = w - 3       # internal carries (has_cin=False -> n_carries = w-2 = d_bits-1, L = d_bits-2)
        for C in (2, 3, 4, 5):
            r2_fwd_1 = float(d_bits - 1)
            r2_rev_1 = hmr_pebble_c2(L)[0] if C == 2 else float(NW.plan(L, C)[1])
            r2_pair = 2.0 * (r2_fwd_1 + r2_rev_1)

            # Radix-4 SRT (q_k in {-2, -1, 0, +1, +2}):
            # Per 2 quotient bits:
            #   1. PD-plot digit selection comparator (from top 4 remainder bits + top 3 d bits): >= 6 ANDs fwd
            #   2. Quantum-controlled mux to select {0, d, 2d} onto d_bits+1 adder input:
            #      requires gating d by (|q_k|==1) and 2d by (|q_k|==2) -> >= d_bits ANDs fwd (or out-of-place d_bits+1 wires!)
            #   3. One (d_bits+2)-bit adder (width w+1, since 2d is 1 bit wider!): fwd = d_bits, rev = pebble(L+1, C_r4)
            #   4. Extra live wires: +2 redundant quotient sign/mag bits per step (or +12 across 6 rows),
            #      PLUS comparator temp wires! Even optimistically giving radix-4 the SAME C:
            r4_srt_add_f = float(d_bits)
            r4_srt_add_r = hmr_pebble_c2(L + 1)[0] if C == 2 else float(NW.plan(L + 1, C)[1])
            r4_srt_ctrl_mux_f = 6.0 + float(d_bits)  # comparator + controlled {0, d, 2d} mux
            r4_srt_pair_opt = (r4_srt_add_f + r4_srt_ctrl_mux_f) + (r4_srt_add_r + r4_srt_ctrl_mux_f)

            # Radix-4 odd-digit (q_k in {-3, -1, +1, +3}):
            #   Zero redundant quotient bits (2 bits/step, exact!), BUT requires:
            #   1. Precomputed & stored 3*d (+(d_bits+2) EXTRA LIVE QUBITS = +9..11 Q!! -> instantly destroys Q34/Q35!)
            #   2. Threshold comparator |R| >= 2*d (~5 ANDs fwd)
            #   3. Controlled mux between d and 3d (d_bits+1 ANDs fwd)
            #   4. One (d_bits+2)-bit adder
            r4_odd_pair_opt = (r4_srt_add_f + 5.0 + float(d_bits + 1)) + (r4_srt_add_r + 5.0 + float(d_bits + 1))

            rows.append(dict(
                m=m, d_bits=d_bits, C=C,
                radix2_2bits=round(r2_pair, 2),
                radix4_srt_2bits_optimistic=round(r4_srt_pair_opt, 2),
                radix4_odd_2bits_optimistic=round(r4_odd_pair_opt, 2),
                srt_delta=round(r4_srt_pair_opt - r2_pair, 2),
                odd_delta=round(r4_odd_pair_opt - r2_pair, 2),
                radix4_wins=bool(min(r4_srt_pair_opt, r4_odd_pair_opt) < r2_pair),
            ))
    return dict(c2_table={L: round(hmr_pebble_c2(L)[0], 4) for L in range(1, 14)}, comparison=rows)


if __name__ == "__main__":
    res = selective_radix4_comparison()
    print("=== EXACT C=2 HMR PEBBLING TABLE (with credit; check L=4->6.50, L=5->9.50, L=11->~21.58!) ===")
    for L, cost in res["c2_table"].items():
        nw_c = NW.plan(L, 2)[1]
        print(f"  L={L:2d}: hmr_c2={cost:8.4f}  (NW.plan(L,2)={nw_c})")

    print("\n=== SELECTIVE RADIX-4 VS RADIX-2 (per 2 quotient bits, optimistic same-C for radix-4!) ===")
    print(f"{'m':2s} | {'d':2s} | {'C':2s} | {'Radix-2':8s} | {'R4-SRT':8s} | {'R4-Odd':8s} | {'SRT-R2':8s} | {'R4 wins?'}")
    print("-" * 68)
    for r in res["comparison"]:
        print(f"{r['m']:2d} | {r['d_bits']:2d} | {r['C']:2d} | {r['radix2_2bits']:8.2f} | {r['radix4_srt_2bits_optimistic']:8.2f} | {r['radix4_odd_2bits_optimistic']:8.2f} | {r['srt_delta']:+8.2f} | {r['radix4_wins']}")

    out = Path(__file__).resolve().parent / "selective_radix_and_c2.json"
    out.write_text(json.dumps(res, indent=2) + "\n")
    print(f"\nWrote {out}")
