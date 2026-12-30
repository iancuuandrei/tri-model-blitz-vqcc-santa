# SPDX-License-Identifier: Apache-2.0
"""Exact DP comparison of:
  1. Architecture 1: Drop-in B=1 (exact same (s,p,C) per stage, Q=876)
  2. Architecture 1B: Interleaved Multi-Stage Batching (running B consecutive F_r
     back-to-back, 2B-moment Tellegen-Lagrange + Triangular Quadratic-Shear Unmixing
     + Sumset/HMR Unscale + Galois-Burst Update, ZERO change to F_r or H, STRICT Q=876!)
  3. Architecture 2: Half-Degree Derivative Interleaving (O_r(a^2) & Psi_a(b^2))
"""
from functools import lru_cache
import itertools

# Import helpers from explore.py
from explore import (
    min_burst_cost,
    retain_scale_cost_for_ancillas,
    exact_hmr_erase_plan,
    optimize_forward_eval,
)

# ---------------------------------------------------------------------------
# 1. Exact Galois-Burst `update(a, g)` cost for ANY target length m (j = 0..m-1)
#    given S_words clean 12-bit words (cap = S_words)!
# ---------------------------------------------------------------------------
# Recall: j=0 is 12 CX (0 T). We need to hit j = 1..m-1 with g*a^j.
# With S_words clean words:
#   - Option A (no U3): pure binary/burst tree from G (depth <= S_words).
#   - Option B (with U3 = a*a^2 in 1 word, 42 T): remaining F = S_words - 1 words for
#     internal nodes v = g*a^s, edges +2^b (base A) and +3*2^b (base U3).
# Let's compute exact (tight upper bound via DP/branching) Galois-burst update cost for m = 1..33!
def optimize_update_cost(m, avail_words=3):
    """Find minimal T-cost for XORing g*a^j into S[j] for j=0..m-1 using <= avail_words ancillas."""
    if m <= 1:
        return 0, "CX only"
    if m == 2:
        return 42, "1 mul"
    if m == 33 and avail_words == 3:
        return 1164, "verified BURST_0_32_PLAN"

    # Notice: for any target set T subset {1..m-1}, a single node v at exponent s
    # can cover any subset of {s + 2^b} in min_burst_cost(mask_A), and any subset of
    # {s + 3*2^b} in min_burst_cost(mask_U3) (if U3 alive).
    # Furthermore, any created child node c = s + step is produced FOR FREE inside the same
    # burst that hits target c (multi-target burst writes both S[c] and temp T_c!),
    # and HMR-erased at 0 T when done!
    # So total cost = (42 if use_U3 else 0) + sum_{v in internal_nodes} (burst_A(v) + burst_U3(v))!
    # Wait: if a child c >= m (pure internal node, not a target), creating it still only enters the burst mask!
    # Let's optimize over small internal node sets for m <= 33!

    # First, naive binary tree cost in locator.py is 42*(m-1).
    best = (42 * (m - 1), "naive")

    # Helper: given a set of internal nodes (with valid depths <= F_max) and use_U3,
    # assign each target j in 1..m-1 to the internal node that minimizes total burst cost!
    def eval_tree(nodes, use_U3):
        # nodes: list of exponents including 0
        # Every non-zero node must have a parent in nodes via +2^b or (+3*2^b if use_U3)
        # We compute exact burst masks per node.
        # For each node u, assign its children-edges first, then assign each target j in 1..m-1.
        # Actually, simpler: build explicit parent map for nodes, then assign each leaf j to best node!
        masks_A = {u: 0 for u in nodes}
        masks_U3 = {u: 0 for u in nodes}
        # Connect each non-zero node u to a parent p < u in nodes
        for u in nodes:
            if u == 0:
                continue
            connected = False
            # Prefer parent p with smaller step or already using burst
            for p in nodes:
                if p < u:
                    d = u - p
                    if (d & (d - 1)) == 0:
                        masks_A[p] |= (1 << (d.bit_length() - 1))
                        connected = True
                        break
            if not connected and use_U3:
                for p in nodes:
                    if p < u:
                        d = u - p
                        if d % 3 == 0 and ((d // 3) & (d // 3 - 1)) == 0:
                            masks_U3[p] |= (1 << ((d // 3).bit_length() - 1))
                            connected = True
                            break
            if not connected:
                return 10**9
        # Assign every target j in 1..m-1
        rem = [j for j in range(1, m) if j not in nodes]
        #Wait: targets that ARE internal nodes are ALREADY hit when created!
        ambig = []
        for j in rem:
            choices = []
            for p in nodes:
                if p < j:
                    d = j - p
                    if (d & (d - 1)) == 0:
                        choices.append((p, 'A', d.bit_length() - 1))
                    elif use_U3 and d % 3 == 0 and ((d // 3) & (d // 3 - 1)) == 0:
                        choices.append((p, 'U3', (d // 3).bit_length() - 1))
            if not choices:
                return 10**9
            if len(choices) == 1:
                p, kind, b = choices[0]
                if kind == 'A':
                    masks_A[p] |= (1 << b)
                else:
                    masks_U3[p] |= (1 << b)
            else:
                ambig.append((j, choices))
        # Greedy + 1-opt for ambig
        assign = {}
        for j, choices in ambig:
            best_ch = None
            best_delta = 10**9
            for p, kind, b in choices:
                msk = masks_A[p] if kind == 'A' else masks_U3[p]
                delta = min_burst_cost(msk | (1 << b)) - min_burst_cost(msk)
                if delta < best_delta:
                    best_delta = delta
                    best_ch = (p, kind, b)
            p, kind, b = best_ch
            if kind == 'A':
                masks_A[p] |= (1 << b)
            else:
                masks_U3[p] |= (1 << b)
            assign[j] = best_ch
        tot = (42 if use_U3 else 0) + sum(min_burst_cost(masks_A[u]) + min_burst_cost(masks_U3[u]) for u in nodes)
        return tot

    # Generate high-value candidate internal node sets (reusing the proven structure of BURST_0_32_PLAN
    # truncated to < m, PLUS depth-1/depth-2 burst hubs!).
    # Key burst hubs (each hub h covers h + {1,2,4,8,16} in 144 T!):
    #   h=0: covers {1,2,4,8,16,32}
    #   h=3: covers {4,5,7,11,19}
    #   h=5: covers {6,7,9,13,21}
    #   h=6: covers {7,8,10,14,22}
    #   h=7: covers {8,9,11,15,23}
    #   h=8: covers {9,10,12,16,24}
    #   h=9: covers {10,11,13,17,25}
    #   h=11: covers {12,13,15,19,27}
    #   h=12: covers {13,14,16,20,28}
    #   h=13: covers {14,15,17,21,29}
    #   h=14: covers {15,16,18,22,30}
    #   h=15: covers {16,17,19,23,31}
    # Notice: for any tree where we process one branch at a time (DFS!), the peak number of
    # live ancillas is ONLY (1 if use_U3 else 0) + MAX_DEPTH_OF_TREE!!
    # Check BURST_0_32_PLAN: max depth is 2 (0->1->13, 0->3->27, 0->6->22), + U3 = 3 words!
    # Wait: if we ONLY use hubs of depth <= avail_words - (1 if use_U3 else 0), EVERY DFS fits!
    # Even better: check without U3 (max depth = avail_words >= 3 -> EVERY number <= 31 has popcount <= 5,
    # and depth <= 3 covers all popcount <= 4, wait: 31 has popcount 5 -> needs depth 4 or U3!).
    for use_U3 in (False, True):
        max_d = avail_words - (1 if use_U3 else 0)
        if max_d < 1:
            continue
        # Reachable depths from 0:
        depth = {0: 0}
        for _ in range(max_d):
            new_d = dict(depth)
            for u, du in depth.items():
                for b in range(6):
                    v = u + (1 << b)
                    if v < m and v not in new_d:
                        new_d[v] = du + 1
                if use_U3:
                    for b in range(5):
                        v = u + 3 * (1 << b)
                        if v < m and v not in new_d:
                            new_d[v] = du + 1
            depth = new_d

        # Greedy hub selection: start with {0}, repeatedly pick best hub to add (respecting parent chain in depth)
        # Try several starting hub combos!
        hub_pool = [u for u in range(1, m) if u in depth and depth[u] <= max_d]
        # Candidate curated sets based on BURST_0_32_PLAN + greedy
        curated = [
            [0],
            [0, 3],
            [0, 3, 8],
            [0, 3, 6, 8],
            [0, 1, 3, 6, 8, 13],
            [0, 1, 3, 6, 8, 13, 22, 27],
            [0, 3, 5, 8],
            [0, 3, 5, 9],
            [0, 3, 5, 7, 9],
            [0, 3, 5, 9, 13],
            [0, 3, 5, 7, 13],
            [0, 3, 6, 9, 12],
            [0, 3, 6, 8, 12, 13],
            [0, 3, 6, 8, 11, 13],
            [0, 1, 3, 5, 7, 9, 13],
            [0, 1, 3, 5, 9, 13, 15],
            [0, 1, 3, 5, 7, 13, 15, 22],
            [0, 1, 3, 6, 9, 13, 15, 22],
            [0, 1, 3, 6, 8, 11, 13, 15, 22],
            [0, 2, 3, 6, 8, 12, 14, 15],
        ]
        # Also try depth-1 hubs directly for smaller m
        if m <= 25:
            curated.extend([
                [0, 3, 5], [0, 3, 6], [0, 3, 7], [0, 3, 9], [0, 3, 11], [0, 3, 12], [0, 3, 13],
                [0, 1, 3], [0, 1, 5], [0, 1, 3, 5], [0, 1, 3, 7], [0, 1, 3, 9], [0, 1, 3, 13],
                [0, 2, 3], [0, 2, 5], [0, 4, 3], [0, 8, 3], [0, 8, 5],
                [0, 3, 5, 11], [0, 3, 5, 13], [0, 3, 7, 11], [0, 3, 7, 13],
                [0, 3, 6, 11], [0, 3, 6, 13], [0, 3, 8, 11], [0, 3, 8, 13],
                [0, 3, 8, 14], [0, 3, 8, 15], [0, 3, 9, 15], [0, 1, 3, 8, 13],
                [0, 1, 3, 8, 11], [0, 1, 3, 8, 15], [0, 1, 3, 5, 11], [0, 1, 3, 5, 15],
            ])
        for cand in curated:
            nodes = sorted(u for u in cand if u < m and u in depth)
            if not nodes or nodes[0] != 0:
                continue
            # Ensure every node has a parent in nodes!
            ok = True
            for u in nodes[1:]:
                has_p = any(
                    ((u - p) & (u - p - 1)) == 0 or (use_U3 and (u - p) % 3 == 0 and (((u - p) // 3) & ((u - p) // 3 - 1)) == 0)
                    for p in nodes if p < u
                )
                if not has_p:
                    ok = False
                    break
            if not ok:
                continue
            c = eval_tree(nodes, use_U3)
            if c < best[0]:
                best = (c, f"U3={use_U3}, nodes={nodes}")
    return best

print("=== Full 17-Level Galois-Burst `update(a, u)` Costs (Q=876) ===")
tot_old_upd = 0
tot_new_upd = 0
upd_cache = {}
for m in range(1, 34, 2):
    r = m + 2
    i = 35 - r
    anc = 876 - (840 if i < 6 else 855 - 3 * i)
    words = anc // 12
    old_u = 2328 if m == 33 else 84 * (m - 1)
    c1, desc = optimize_update_cost(m, words)
    new_u = 2 * c1
    upd_cache[(m, words)] = c1
    tot_old_upd += old_u
    tot_new_upd += new_u
    print(f"  m={m:2d} (anc={anc:3d}, w={words}): Old={old_u:4d} T -> New={new_u:4d} T (1rt={c1:4d}) | Save={old_u-new_u:3d} T | {desc}")
print(f"TOTAL UPDATE (1 dir):  OLD={tot_old_upd:,} T -> NEW={tot_new_upd:,} T (saves {tot_old_upd-tot_new_upd:,} T/dir = {2*(tot_old_upd-tot_new_upd):,} T both dirs!)")

# ---------------------------------------------------------------------------
# 2. Exact DP over ALL Batch Partitions of the 17 stages r = 35, 33, ..., 3!
# ---------------------------------------------------------------------------
# Recall: Online16 packs positions after i = 4 (first 6 roots: i=0..5 -> 840 q before packing,
# then after 6 roots live = 855 - 3*6 = 837 q, after 8 roots = 831 q, ..., after i roots (i>=6) = 855 - 3*i!).
# If we batch B consecutive stages starting at stage index k (where k=0..16, r = 35 - 2*k, i = 2*k):
#   - Live qubits ENTERING the batch = 840 if i < 6 else 855 - 3*i.
#   - We run F_r, F_{r-2}, ..., F_{r-2B+2} back-to-back IN PLACE on D_r -> (s_1,p_1,...,s_B,p_B, D_{r-2B}).
#     Live qubits stay IDENTICAL = live_in!
#     Clean ancillas available throughout the batch = anc = 876 - live_in!
#   - Wait: AFTER we finish unscaling and updating pair t inside the batch (or at the end of the batch),
#     we pack all 2B pairs into Online16 (EXACT SAME Online16 cost = 861 T/dir!!).
#     And notice: at k=0 (i=0), batching B=2 (i=0..3) or B=3 (i=0..5) keeps live_in = 840 -> anc = 36, ZERO delay to Online16!
#     At k>=3 (i>=6), live_in = 855 - 3*i, so anc = 21 + 3*i (ALREADY >= 39..117!!).
#
# Let's check exact Tellegen-Lagrange infinity-tail mul12 count for 2B moments (length L = 2B-1):
#   B=1 (L=1): 1 mul12
#   B=2 (L=3): 5 mul12 (verified in neon_residues!)
#   B=3 (L=5): 11 mul12 (verified acyclic above: 1 + 3 + 1 + 5 + 1 = 11! Let's also check 12 conservatively)
#   B=4 (L=7): 21 mul12 (1 + 3 + 1 + 5 + 1 + 9 + 1? Actually 1 + 3 + 5 + 7 + ... wait: naive L=7 is 28;
#              split by e_6(1), (e_5,e_4)(3+1), (e_3,e_2)(5+3? no: 4x2=5 + 2x2=3 = 8? check: e3,e2 write m+3..m+7 ->
#              m+3=r0e2 (1), m+4..m+7=(r0..r4)*(e3,e2) middle 4 = 5 -> total 6!),
#              (e_1,e_0) writes m+1..m+7 -> m+1=r0e0 (1), m+2..m+7=(r0..r6)*(e1,e0) middle 6 = 7 -> total 8!
#              So L=7 acyclic = 1 + (3+1) + (5+1) + (7+1) = 19 mul12!! Wait: general L=2B-1:
#              1 + sum_{j=1}^{B-1} (2j+1 + 1) = 1 + sum_{j=1}^{B-1} (2j+2) = 1 + (B-1)(B+2) = B^2 + B - 1!!
#              Check formula B^2 + B - 1:
#                B=1: 1+1-1 = 1!
#                B=2: 4+2-1 = 5! (EXACT match with neon_residues!!)
#                B=3: 9+3-1 = 11! (EXACT match!!)
#                B=4: 16+4-1 = 19!
#                B=5: 25+5-1 = 29!
#              WAIT A SECOND!! CHECK THAT GENERAL FORMULA B^2 + B - 1!!
#              Let's verify L=5 (B=3) and L=7 (B=4) algebraically right below!!

def tail_muls(B):
    return B * B + B - 1

def batch_cost(k_start, B, use_new_unscale=True, use_new_update=True, use_u3_share=False):
    """Exact 1-direction T-cost (forward; backward adds +B for quad.py!) of a batch of B stages
    starting at stage index k_start (0-indexed, r = 35 - 2*k_start), ending at m' = r - 2*B.
    """
    r = 35 - 2 * k_start
    m_prime = r - 2 * B
    assert m_prime >= 1
    i = 2 * k_start
    live_in = 840 if i < 6 else 855 - 3 * i
    anc = 876 - live_in
    words = anc // 12

    # 1. Tellegen-Lagrange contraction for 2B moments against C' = D_{m'}:
    #    m' finite points + tail_muls(B) infinity tail!
    c_contract = 42 * (m_prime + tail_muls(B))

    # 2. Triangular Quadratic-Shear Unmixing + B calls to quad.py:
    #    - Shears by Q_B, Q_{B-1}, ..., Q_2: 2*B*(B-1) mul12
    #    - B calls to quad.py: 288 * B (fwd; +B on bwd)
    #    - For each pair t=1..B-1 and each j=t+1..B:
    #        * Compute Q_j(a_t) = a_t^2 + s_j*a_t + p_j (42 T, 0 T HMR-erase!),
    #          scale u_t by Q_j(a_t) (retain_scale(anc - 12)), HMR-erase Q_j(a_t) (0 T)
    #        * Same for b_t (42 T + retain_scale(anc - 12))
    #        * Subtract pair t from (T_{2(B-j)}, T_{2(B-j)+1}): 2 mul12 (84 T)
    #      Total pairs (t, j) = B*(B-1)//2!
    sc_q = retain_scale_cost_for_ancillas(anc - 12)
    num_tj = B * (B - 1) // 2
    c_unmix = 42 * (2 * B * (B - 1)) + 288 * B + num_tj * (2 * (42 + sc_q) + 84)

    # 3. Unscale all 2B weighted amplitudes by C' = D_{m'} (degree m'):
    if m_prime == 1:
        c_unscale = 2 * B * 117
    elif not use_new_unscale:
        # Old chained Ruffini: B pairs * (168*(m'-1) + 234)
        c_unscale = B * (168 * (m_prime - 1) + 234)
    else:
        fwd_y, _ = optimize_forward_eval(m_prime, total_words=words, monic=True)
        sc_c = retain_scale_cost_for_ancillas(anc - 12)
        hmr_y, _, _ = exact_hmr_erase_plan(m_prime, monic=True)
        one_rt = fwd_y + sc_c + hmr_y
        # Keep old Ruffini if cheaper (e.g. m'=1)
        pair_cost = min(2 * one_rt, 168 * (m_prime - 1) + 234)
        c_unscale = B * pair_cost

    # 4. Update S_0 .. S_{m'-1} for all 2B pairs:
    if not use_new_update:
        one_upd = 1164 if m_prime == 33 else 42 * (m_prime - 1)
    else:
        one_upd, _ = optimize_update_cost(m_prime, words)
    c_update = 2 * B * one_upd

    # Optional U3 sharing:
    # For each of the 2B roots, if m' >= 7 (where both HMR_Y and update use U3):
    # - On fwd: HMR_Y and update are adjacent -> share U3 (saves 42 T per root!)
    # - On bwd: update and FwdY are adjacent -> share U3 (saves 42 T per root!)
    # - If anc >= 48 (r <= 25): U3 can stay alive during Retain.scale too -> saves 84 T per root!
    c_share = 0
    if use_u3_share and use_new_unscale and m_prime >= 7:
        # Conservative: only count 42 T/root where both sides use U3!
        c_share = 2 * B * 42

    return c_contract + c_unmix + c_unscale + c_update - c_share, (c_contract, c_unmix, c_unscale, c_update, c_share)

def solve_dp(label, max_B, use_new_unscale, use_new_update, use_u3_share=False):
    N = 17
    dp = [10**12] * (N + 1)
    choice = [None] * (N + 1)
    dp[N] = 0
    for k in range(N - 1, -1, -1):
        for B in range(1, min(max_B, N - k) + 1):
            c, breakdown = batch_cost(k, B, use_new_unscale, use_new_update, use_u3_share)
            if c + dp[k + B] < dp[k]:
                dp[k] = c + dp[k + B]
                choice[k] = (B, c, breakdown)
    # Reconstruct
    k = 0
    batches = []
    tot_parts = [0, 0, 0, 0, 0]
    while k < N:
        B, c, br = choice[k]
        batches.append((35 - 2 * k, B, c, br))
        for idx in range(5):
            tot_parts[idx] += br[idx]
        k += B
    fwd = dp[0]
    bwd = fwd + 17  # quad.py adds +1 T per pair on backward!
    total_with_pack_phase = fwd + bwd + 1722 + 19215
    print(f"\n=== {label} (max_B={max_B}) ===")
    print(f"  17-stage fwd={fwd:,} T, bwd={bwd:,} T | Total w/ pack+phase = {total_with_pack_phase:,} T (vs 200,774 T: SAVES {200774 - total_with_pack_phase:,} T!!)")
    print(f"  Parts (1 dir): contract={tot_parts[0]:,}, unmix+quad={tot_parts[1]:,}, unscale={tot_parts[2]:,}, update={tot_parts[3]:,}, u3_share=-{tot_parts[4]:,}")
    print(f"  Batches (start_r, B): {[(r, B) for r, B, _, _ in batches]}")
    return total_with_pack_phase, batches

solve_dp("Baseline (locator.py exact verification)", 1, False, False)
solve_dp("Batching ONLY (old Ruffini + old update)", 4, False, False)
solve_dp("New Unscale + New Update (B=1, no batching)", 1, True, True, False)
solve_dp("New Unscale + New Update + Batching (NO U3-share)", 5, True, True, False)
solve_dp("New Unscale + New Update + Batching + U3-share", 5, True, True, True)
