# SPDX-License-Identifier: Apache-2.0
"""Exact T-count optimization and algebraic verification for Council 4 neon_fusion."""
from functools import lru_cache
import itertools

# Galois burst costs for a single base x on Frobenius exponents E subset {0..11}:
BURST_FAMILIES = []
for d, cost in [(12, 42), (6, 60), (4, 81), (3, 96), (2, 108), (1, 144)]:
    for r in range(d):
        mask = 0
        for e in range(r, 12, d):
            mask |= (1 << e)
        BURST_FAMILIES.append((cost, mask, d, r))

@lru_cache(maxsize=None)
def min_burst_cost(mask):
    if mask == 0:
        return 0
    best = 42 * mask.bit_count()
    lsb = mask & -mask
    for cost, fmask, d, r in BURST_FAMILIES:
        if fmask & lsb:
            c = cost + min_burst_cost(mask & ~fmask)
            if c < best:
                best = c
    return best

def avail_bits_at_r(r):
    """Exact clean ancilla qubits available at Q=876 before/during stage r (r=35,33,...,3)."""
    i = 35 - r
    live = 840 if i < 6 else 855 - 3 * i
    return 876 - live

def retain_scale_cost_for_ancillas(free_bits):
    """Minimum T-cost of in-place Retain.scale(d, [v]) fitting in `free_bits` clean ancillas."""
    if free_bits >= 36:
        return 117  # standard Retain.scale (n:6, w:6, h:12, temp:12)
    elif free_bits >= 30:
        return 132  # 30-q Retain.scale (HMR-erase n:6 before temp, recompute n: +15 CCX)
    elif free_bits >= 24:
        return 147  # 24-q Retain.scale (HMR-erase n:6 and w=h^65:6 before temp, recompute both: +30 CCX)
    else:
        return None

# ---------------------------------------------------------------------------
# 1. Exact Odd-Coset HMR Erase cost for Y = P(a) (monic degree d)
# ---------------------------------------------------------------------------
def exact_hmr_erase_plan(deg, monic=True):
    """Exact min CCX to repay HMR phase of Y = P(a) (degree deg) given >= 3 free words."""
    if deg <= 1:
        return 0, [], []
    odds = list(range(3, deg + (0 if monic else 1), 2))
    if not odds:
        # Check monic term a^deg if deg is even (deg=2 -> linear!) or odd=1
        return 0, [], []
    odd_idx = {q: i for i, q in enumerate(odds)}
    cands = [e for e in [1] + odds if e + 16 <= odds[-1]]

    def parents_of(q):
        ps = []
        for b in range(1, 6):
            p = q - (1 << b)
            if p >= 1 and (p == 1 or p in odd_idx):
                ps.append((p, None))
        for b in range(1, 5):
            p = q - 3 * (1 << b)
            if p >= 1 and (p == 1 or p in odd_idx):
                ps.append((p, 3))
        return ps

    def is_monic_ok(Mset):
        if not monic:
            return True
        # a^deg: if deg is power of 2 -> linear (0 T)
        if (deg & (deg - 1)) == 0:
            return True
        # if deg = 2^b1 + 2^b2 -> quadratic in a (0 T!)
        if deg.bit_count() == 2:
            return True
        # Otherwise need some materialized e in Mset with deg - e = 2^b or (3 in Mset and deg - e = 3*2^b)
        for e in Mset:
            d = deg - e
            if d > 0 and (d & (d - 1)) == 0:
                return True
            if 3 in Mset and d > 0 and d % 3 == 0 and ((d // 3) & (d // 3 - 1)) == 0:
                return True
        return False

    def reachable(Mset):
        reach = {1}
        changed = True
        while changed:
            changed = False
            for q in Mset:
                if q in reach:
                    continue
                for p, req in parents_of(q):
                    if p in reach and (req is None or req in reach):
                        reach.add(q)
                        changed = True
                        break
        return reach

    best = (42 * len(odds) + 42, [], [])
    for r in range(len(cands) + 1):
        for B in itertools.combinations(cands, r):
            covered_by_B = set()
            for e in B:
                for b in (1, 2, 3, 4):
                    covered_by_B.add(e + (1 << b))
            M = (set(odds) - covered_by_B) | {e for e in B if e > 1}
            extra_pool = sorted(covered_by_B)
            found = False
            for k_extra in range(4):
                if found:
                    break
                for ext in itertools.combinations(extra_pool, k_extra):
                    M2 = M | set(ext)
                    if M2.issubset(reachable(M2)) and is_monic_ok(M2):
                        cost = 42 * len(M2) + 144 * len(B)
                        if cost < best[0]:
                            best = (cost, list(B), sorted(M2))
                        found = True
                        break
    return best

# ---------------------------------------------------------------------------
# 2. Forward evaluation of Y = P(a) (monic deg d) into clean ancilla Y,
#    leaving P unmodified, using S_total clean words (including Y).
# ---------------------------------------------------------------------------
def optimize_forward_eval(deg, total_words=3, monic=True):
    """Find a tight upper bound (near-exact DP/greedy+exact) for computing Y = P(a)
    into clean ancilla Y using `total_words` clean 12-bit words (so `total_words - 1`
    scratch words while Y is live).
    """
    if deg == 0:
        return 0, "const"
    if deg == 1:
        return 0, "c0 + a (0 T)"
    if deg == 2:
        # c0 + c1*a + a^2 -> 42 T (1 mul12)
        return 42, "c0 + c1*a + a^2"

    # Available kept bases: with total_words >= 3, keep U3 = a^3 (1 word) and 1 word T for height-1 bursts.
    # With total_words >= 4, can ALSO keep U5 = a^5 or U7 = a^7!
    # Let's test both:
    # Strategy A: kept = {} (no U3, 0 overhead) -> free F = {0, 1, 2, 4, 8, 16, 32}
    # Strategy B: kept = {3} (U3, 42 T) -> free F = {0, 1, 2, 4, 8, 16, 32, 3, 6, 12, 24}
    # Strategy C (if total_words >= 4): kept = {3, 5} (84 T) -> F adds {5, 10, 20}
    # Strategy D (if total_words >= 4): kept = {3, 7} (84 T) -> F adds {7, 14, 28}
    # Strategy E (if total_words >= 5): kept = {3, 5, 7} (126 T)
    #
    # For a given kept set K (cost 42*|K|):
    #   Free exponents from base b in {1} union K are {b * 2^e <= deg}.
    #   Exponents in F_0 = {0} union all free exponents can go DIRECTLY into Y (no outer mul!).
    #   For any outer multiplier e in F_0 \ {0}:
    #     We can form T = sum_{f in S} c_{e+f} * a^f (where each f in F_0),
    #     then Y ^= a^e * T (cost 42 T), then HMR-erase T at 0 T!!
    #     Note: if e+f == deg (monic term!), c_deg = 1, so a^f is added to T at 0 T (just CX)!!
    #     Cost of forming T for a given set of f's:
    #       f == 0: 0 T (just CX of c_e)
    #       f = b * 2^k (for each base b in {1} union K): min_burst_cost(mask of k's with e+f != deg)!
    #       PLUS 42 T for the outer Y ^= a^e * T!
    #   Any exponents NOT in F_0 + F_0 are "hard" (for K={3}, deg<=33, ONLY {21, 23, 29, 31}!).
    #   For K={3}, {21, 23, 29, 31} = 16 + {5, 7, 13, 15} are computed FIRST into W1 before Y is allocated:
    #     Cost of pre-stage for subset H of {21,23,29,31}:
    #       Write H' = {h - 16 : h in H} subset {5, 7, 13, 15}.
    #       Every h' in H' is either 1 + {4, 6, 12} (for 5, 7, 13) or 3 + 12 (for 15).
    #       Form W1 = sum_{h' in H'} c_{16+h'} a^{h'}:
    #         - terms in {5, 7, 13}: if nonempty, 42*(count) + 42 (outer a)
    #         - term 15: if present, 42 + 42 (outer U3)
    #       Then Y = W2 = a^{16} * W1 (42 T).
    #       Then HMR-erase W1: cost 42 * |H'| (Wait: each of 5,7,13,15 is 1 mul with U3 alive!).
    #       Actually check! For {5,7,13,15}:
    #         5 = 1 + 4 -> W1_tmp = c21'*a^4, CZ(a, W1_tmp)
    #         13 = 1 + 12 -> combine with 5 in same W1_tmp! Still 42 + 42 = 84 T!
    #         7 = 3 + 4, 15 = 3 + 12 -> 42 + 42 = 84 T!
    #         Total HMR-erase of W1 = 42 * |H'|.
    #       Wait: what if H = {21} only (e.g. deg=21)?
    #         21 = 1 + 20 = 1 + 5*4! Even simpler: U5 = a*a^4 (42 T), T = c21*U5^4 (42 T), Y ^= a*T (42 T) = 126 T!
    #         (Vs pre-stage: 42 + 42 + 42 + 42 = 168 T!)
    #       Check! For deg=21 (monic a^21!): a^21 = a * U5^4! Only U5 (42 T) + Y ^= a * U5^4 (42 T) = 84 T!!

    def burst_cost_for_group(e, members, bases):
        """Cost to compute T = sum_{j in members} c_j * a^{j-e} and Y ^= a^e * T (if e > 0)."""
        if not members:
            return 0
        # For each member j, f = j - e.
        # Map each f > 0 (and j != deg if monic) to its (base, k) where f = base * 2^k.
        masks = {b: 0 for b in bases}
        for j in members:
            if monic and j == deg:
                continue  # c_deg = 1 -> linear CX (0 T!) into T (or into Y if e==0 and f is power of 2/base!)
            f = j - e
            if f == 0:
                continue  # c_e -> 0 T CX!
            # Find base b in bases such that f = b * 2^k
            found_b = None
            for b in bases:
                if f % b == 0:
                    q = f // b
                    if q > 0 and (q & (q - 1)) == 0:
                        found_b = (b, q.bit_length() - 1)
                        break
            assert found_b is not None, f"cannot represent f={f} with bases={bases}"
            masks[found_b[0]] |= (1 << found_b[1])
        # Wait: if e == 0 and monic and deg is in members, can c_deg * a^deg = a^deg be computed at 0 T?
        # ONLY if deg is in F_0 (power of 2 or base*2^k)! Otherwise deg must be in some e > 0!
        c = sum(min_burst_cost(msk) for msk in masks.values())
        if e > 0:
            c += 42  # outer Y ^= a^e * T
        return c

    best_total = 10**9
    best_desc = ""

    kept_options = [[]]
    if total_words >= 3:
        kept_options.append([3])
    if total_words >= 4:
        kept_options.extend([[3, 5], [3, 7]])
    if total_words >= 5:
        kept_options.append([3, 5, 7])

    for K in kept_options:
        bases = [1] + K
        F0 = {0}
        for b in bases:
            v = b
            while v <= deg:
                F0.add(v)
                v <<= 1
        all_exps = set(range(deg + 1))
        # Determine which exponents are coverable by F0 + F0
        coverable = set()
        for e in F0:
            for f in F0:
                if e + f <= deg:
                    coverable.add(e + f)
        hard = sorted(all_exps - coverable)
        # Compute cost of hard terms (only if K=[3] and hard subset {21,23,29,31}, or if K=[] skip if too many)
        hard_cost = 0
        if hard:
            if K == [3] and set(hard).issubset({21, 23, 29, 31}):
                # Option 1: pre-stage via a^16 * W1
                h_sub = [h - 16 for h in hard]
                g1 = [x for x in h_sub if x in (5, 7, 13)]
                g3 = [x for x in h_sub if x == 15]
                c_pre = 0
                if g1:
                    # Wait: if 16+x == deg (monic!), that term is 0 T in inner sum!
                    non_monic_g1 = [x for x in g1 if not (monic and 16 + x == deg)]
                    c_pre += 42 * len(non_monic_g1) + 42
                if g3:
                    non_monic_g3 = [x for x in g3 if not (monic and 16 + x == deg)]
                    c_pre += 42 * len(non_monic_g3) + 42
                c_pre += 42  # Y = a^16 * W1
                # HMR erase W1:
                c_pre += 42 * len(h_sub)
                # Option 2: if hard == [21] and deg == 21 (monic), just U5 (42) + a * U5^4 (42) = 84 T!
                if hard == [21] and monic and deg == 21:
                    c_pre = min(c_pre, 84)
                elif hard == [21]:
                    # U5 (42) + T = c21*U5^4 (42) + Y ^= a*T (42) = 126 T!
                    c_pre = min(c_pre, 126)
                elif hard == [21, 23] and monic and deg == 23:
                    # 21 via U5 (126), 23=a^23=U7*a^16? U7=U3*a^4 (42) + a^16*U7 (42) = 84 -> 210!
                    c_pre = min(c_pre, 126 + 84)
                hard_cost = c_pre
            else:
                continue

        # Now partition (all_exps - set(hard)) into groups G_e (e in F0) such that every j in G_e has j - e in F0.
        # Notice: j in F0 MUST go to e=0? Wait: maybe moving j to e > 0 saves if it fills a burst!
        # Usually putting ALL F0 into e=0 is great because e=0 has NO outer multiply (saves 42 T!),
        # and F0 has 6 terms on base 1 (144 T) and 4 terms on base 3 (144 T)!
        # Let's check: for the remaining exponents R = coverable - F0, we want a minimal-cost assignment to e in F0 \ {0}.
        # Note: some elements of F0 (like c_e itself!) CAN be absorbed into group e at 0 T (since f=0 is CX)!
        # Wait: moving e from group 0 to group e saves 0 T if base 1/3 already paid full 144 T, OR saves 42 T if e wasn't in a full burst!
        # Let's optimize the assignment of R to outer bases e in F0 \ {0} via randomized/greedy + local search!
        # First, which e in F0 \ {0} can cover which j in R?
        rem = sorted(coverable - F0)
        # Note: if monic and deg not in F0, deg is in rem.
        # Build candidate outer bases E_cands = sorted(e for e in F0 if e > 0 and any(j - e in F0 for j in rem))
        E_cands = sorted(e for e in F0 if e > 0 and any(j - e in F0 for j in rem))
        # Solve exact/near-exact cover of rem by subsets of E_cands!
        # Since every j in rem can be assigned to at most ~4 outer bases e, and for each active e we pay 42 T + burst_cost(f's):
        # We can search over subsets of E_cands? |E_cands| <= 10 -> 2^10 = 1024!! EXACT!!
        # Wait: even better, for a fixed active set A subset E_cands, assign each j in rem to the e in A
        # that minimizes marginal cost (most j only have 1-2 valid e in A!).
        # Wait: also allow moving any e in A from F0 into group e (for free! f=0) if that reduces group 0's burst cost!
        if len(E_cands) <= 12:
            # Precompute for each j in rem which e in E_cands can cover j
            opts = {j: [e for e in E_cands if (j - e) in F0] for j in rem}
            # Try all valid subsets A of E_cands of size <= len(rem)
            best_part = (10**9, None)
            # Prune: for each j, A must intersect opts[j]
            # Backtracking over active set A!
            def solve_subset(idx, active_mask, active_list):
                nonlocal best_part
                # Lower bound: 42 * len(active_list) + lower bound on remaining
                if 42 * len(active_list) >= best_part[0]:
                    return
                if idx == len(rem):
                    # Assign each j in rem to best e in active_list, and check moving e in active_list from group 0
                    groups = {0: set(F0)}
                    for e in active_list:
                        groups[e] = set()
                    # First assign forced j's (only 1 choice in active_list)
                    ambig = []
                    for j in rem:
                        choices = [e for e in active_list if (j - e) in F0]
                        if len(choices) == 1:
                            groups[choices[0]].add(j)
                        else:
                            ambig.append((j, choices))
                    # Greedy + 1-opt for ambiguous j's (typically very few!)
                    for j, choices in ambig:
                        best_e = min(choices, key=lambda e: burst_cost_for_group(e, groups[e] | {j}, bases) - burst_cost_for_group(e, groups[e], bases))
                        groups[best_e].add(j)
                    # Try moving e in active_list from group 0 to group e (f=0 -> 0 T in group e!)
                    for e in active_list:
                        if e in groups[0]:
                            c_before = burst_cost_for_group(0, groups[0], bases)
                            c_after = burst_cost_for_group(0, groups[0] - {e}, bases)
                            if c_after < c_before:
                                groups[0].remove(e)
                                groups[e].add(e)
                    # Local 1-opt swap for ambig
                    improved = True
                    while improved:
                        improved = False
                        for j, choices in ambig:
                            cur_e = next(e for e in choices if j in groups[e])
                            cur_c = burst_cost_for_group(cur_e, groups[cur_e], bases)
                            for e in choices:
                                if e == cur_e:
                                    continue
                                new_c = burst_cost_for_group(cur_e, groups[cur_e] - {j}, bases) + burst_cost_for_group(e, groups[e] | {j}, bases)
                                old_c = cur_c + burst_cost_for_group(e, groups[e], bases)
                                if new_c < old_c:
                                    groups[cur_e].remove(j)
                                    groups[e].add(j)
                                    improved = True
                                    break
                    tot = sum(burst_cost_for_group(e, g, bases) for e, g in groups.items())
                    if tot < best_part[0]:
                        best_part = (tot, {e: sorted(g) for e, g in groups.items() if g})
                    return
                j = rem[idx]
                choices = opts[j]
                # If already covered by active_list, can skip adding new e
                already = any((active_mask >> E_cands.index(e)) & 1 for e in choices)
                if already:
                    solve_subset(idx + 1, active_mask, active_list)
                else:
                    for e in choices:
                        ei = E_cands.index(e)
                        solve_subset(idx + 1, active_mask | (1 << ei), active_list + [e])

            # Note: also consider adding 1 extra e to unlock a better burst? Usually minimum hitting sets suffice!
            solve_subset(0, 0, [])
            total = 42 * len(K) + hard_cost + best_part[0]
            if total < best_total:
                best_total = total
                best_desc = f"K={K}, hard={hard}({hard_cost}), groups={len(best_part[1])}"

    return best_total, best_desc

print("=== ARCHITECTURE 1: Drop-in Replacement for Unscale (Same (s,p,C) Output, Q=876) ===")
print(f"{'r':>2} {'m':>2} {'anc':>3} {'OldUnsc':>7} | {'FwdY':>5} {'Scale':>5} {'HMR_Y':>5} {'New1Rt':>6} {'New2Rt':>6} | {'Save/dir':>8} | Desc")
tot_old_unsc = 0
tot_new_unsc = 0
for r in range(35, 1, -2):
    m = r - 2
    anc = avail_bits_at_r(r)
    words = anc // 12
    old_unsc = 168 * (m - 1) + 234
    if m == 1:
        # At m=1, C(a)=a+c0, C(b)=b+c0 -> 0 T eval, 2*117=234 T scale (unchanged!)
        new_2rt = 234
        fwd_y, sc, hmr_y, desc = 0, 117, 0, "m=1 linear"
    else:
        fwd_y, desc = optimize_forward_eval(m, total_words=words, monic=True)
        sc = retain_scale_cost_for_ancillas(anc - 12)
        hmr_y, B, M = exact_hmr_erase_plan(m, monic=True)
        new_1rt = fwd_y + sc + hmr_y
        new_2rt = 2 * new_1rt
        # If old Ruffini is cheaper at tiny m, keep Ruffini!
        if old_unsc < new_2rt:
            new_2rt = old_unsc
            desc = "keep Ruffini"
    tot_old_unsc += old_unsc
    tot_new_unsc += new_2rt
    print(f"{r:2d} {m:2d} {anc:3d} {old_unsc:7d} | {fwd_y:5d} {sc:5d} {hmr_y:5d} {fwd_y+sc+hmr_y:6d} {new_2rt:6d} | {old_unsc - new_2rt:8d} | {desc}")

print(f"\nTOTAL UNSCALE (1 dir):  OLD = {tot_old_unsc:,} T  ->  NEW = {tot_new_unsc:,} T  (SAVES {tot_old_unsc - tot_new_unsc:,} T/dir)")
print(f"TOTAL UNSCALE (2 dirs): OLD = {2*tot_old_unsc:,} T  ->  NEW = {2*tot_new_unsc:,} T  (SAVES {2*(tot_old_unsc - tot_new_unsc):,} T both dirs!!)")

# ---------------------------------------------------------------------------
# 3. Also compute HALF-DEGREE Derivative Interleaving (O_r(a^2) deg h=(m+1)/2, Psi_a(b^2) deg h-1)
# ---------------------------------------------------------------------------
print("\n=== ARCHITECTURE 2/3: Half-Degree Derivative Evaluation O_r(a^2) & Psi_a(b^2) ===")
tot_deriv_ruff = 0
tot_deriv_sumset = 0
tot_hmr_C = 0
for r in range(35, 1, -2):
    m = r - 2
    h = (m + 1) // 2
    anc = avail_bits_at_r(r)
    words = anc // 12
    # In-place Ruffini + undo on O_r (monic deg h) and Psi_a (non-monic deg h-1):
    # O_r: 2*(h-1) mul12; Psi_a: 2*(h-1) mul12 -> total 4*(h-1) = 2*(m-1) mul12!
    ruff_both = 42 * 2 * (m - 1)
    # Sumset forward (no undo!) for O_r (deg h, monic) and Psi_a (deg h-1, non-monic):
    fwd_O, _ = optimize_forward_eval(h, total_words=max(3, words), monic=True)
    fwd_Psi, _ = optimize_forward_eval(h - 1, total_words=max(3, words), monic=False) if h >= 2 else (0, "")
    hmr_C, _, _ = exact_hmr_erase_plan(m, monic=True)
    tot_deriv_ruff += ruff_both
    tot_deriv_sumset += fwd_O + fwd_Psi
    tot_hmr_C += 2 * hmr_C
    print(f"  r={r:2d} m={m:2d} h={h:2d}: Ruff(O+Psi)={ruff_both:4d} T | SumsetFwd(O+Psi)={fwd_O+fwd_Psi:4d} T ({fwd_O}+{fwd_Psi}) | 2*HMR(C)={2*hmr_C:4d} T | Sumset+HMR={fwd_O+fwd_Psi+2*hmr_C:4d} T vs OldRuff={168*(m-1):4d} T")

print(f"\nHALF-DEGREE SUMMARY (1 dir, excl. scale):")
print(f"  Old Ruffini (C):                  {42*4*272:,} T/dir  ({2*42*4*272:,} T both dirs)")
print(f"  Ruffini(O+Psi) + 2*HMR(C):        {tot_deriv_ruff + tot_hmr_C:,} T/dir  ({2*(tot_deriv_ruff + tot_hmr_C):,} T both dirs) -> saves {2*(42*4*272 - tot_deriv_ruff - tot_hmr_C):,} T")
print(f"  SumsetFwd(O+Psi) + 2*HMR(C):      {tot_deriv_sumset + tot_hmr_C:,} T/dir  ({2*(tot_deriv_sumset + tot_hmr_C):,} T both dirs) -> saves {2*(42*4*272 - tot_deriv_sumset - tot_hmr_C):,} T!!")
