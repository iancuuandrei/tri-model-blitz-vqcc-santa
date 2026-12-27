"""Hunt for a <= 14-swap zero-supported shift network for L=10, 11 and K=9 (beating NET11=17, NET10=15)!
Tests:
  1. All 24 stage permutations of binary butterfly (1,2,4,8) on L=10, 11, K=9 (and K=8, 10)
  2. All mixed-radix / subset-sum stride sequences (d0, d1, d2, d3) covering 0..9 (both butterfly-style and serial!)
  3. Simulated annealing / tabu search over arbitrary sequences of M CSWAPs (any pair (a,b), any k-truth-table!)
     for L=10 (target M <= 14) and L=11 (target M <= 14..16)!
  4. Also checks 2-lane joint shifting (22 wires, shift by 2k) and odd/even with leading bit(s) extracted!
"""
import itertools, random, time

def verify_shift_net(L, K, ops, zero_supported=True):
    """ops = list of (a, b, mask_k) where bit k of mask_k means swap (a,b) for class k."""
    for k in range(K + 1):
        st = list(range(L - k)) + ([None] * k if zero_supported else list(range(L - k, L)))
        for a, b, mk in ops:
            if (mk >> k) & 1:
                st[a], st[b] = st[b], st[a]
        exp = ([None] * k if zero_supported else list(range(L - k, L))) + list(range(L - k))
        if st != exp:
            return False
    return True

# 1. Test ALL 24 stage permutations of binary butterfly (1, 2, 4, 8) with arbitrary routing per k!
# Wait: in a butterfly of stages d_0, d_1, d_2, d_3, each stage pairs (p, p^d) [XOR butterfly!] OR (p, p+d) [shift butterfly!].
# Let's test BOTH XOR-butterfly (Omega/Banyan!) AND arithmetic butterfly!
print("=== 1. XOR-BUTTERFLY (OMEGA/BANYAN) & ARITHMETIC BUTTERFLY FOR L=10, 11, K=9 ===", flush=True)
def test_butterfly_orders(L, K):
    # Note: on L positions, we can pad to 16 (2^4) conceptually or keep only pairs < L!
    # Wait: in a Banyan/Omega network on 16 wires (0..15), shifting [0..L-1-k] to [k..L-1]
    # is a monotone (order-preserving) routing of L-k wires! Every monotone routing is NON-BLOCKING
    # in an Omega/Banyan network of 4 stages (d=1,2,4,8 OR d=8,4,2,1)!
    # Let's test BOTH (d=1,2,4,8) and (d=8,4,2,1) AND all 24 permutations AND all 16 cyclic offsets of [0..L-1] inside [0..15]!
    # WAIT A SECOND!! CHECK CYCLIC/OFFSET EMBEDDING OF [0..10] INTO [0..15]!!
    # If positions 0..10 are embedded at indices (off + 0 .. off + 10) mod 16, DIFFERENT pairs fall out of bounds (> L-1)!
    best = (999, None)
    for perm in itertools.permutations([0, 1, 2, 3]):
        for off in range(16):
            # Build exact routing for each k in 0..K using greedy/exact BFS on the 4 butterfly stages?
            # Even simpler: in a 4-stage XOR butterfly (stages j in perm, pairing x with x^(1<<j)),
            # there is a UNIQUE path from src=(p+off)%16 to dst=(p+k+off)%16!!
            # Wait: check if the unique paths for p in 0..L-1-k are edge-disjoint AND stay inside {off..off+L-1}!
            valid_all = True
            used_swaps = set()
            for k in range(K + 1):
                # Track where each wire p in 0..L-1-k currently sits
                # Wait: in XOR butterfly stage j, bit j of current pos MUST become bit j of dst!
                cur = [(p + off) & 15 for p in range(L - k)]
                dst = [(p + k + off) & 15 for p in range(L - k)]
                # Check if all intermediate positions stay inside S = {(i+off)&15 for i in range(L)}
                S = set((i + off) & 15 for i in range(L))
                ok_k = True
                swaps_k = []
                for st_idx, j in enumerate(perm):
                    nxt = []
                    seen = set()
                    for c_pos, d_pos in zip(cur, dst):
                        if ((c_pos ^ d_pos) >> j) & 1:
                            np_pos = c_pos ^ (1 << j)
                            if np_pos not in S:
                                ok_k = False; break
                            pair = (min(c_pos, np_pos), max(c_pos, np_pos))
                            swaps_k.append((st_idx, pair))
                            nxt.append(np_pos)
                        else:
                            nxt.append(c_pos)
                    if not ok_k or len(set(nxt)) != len(nxt):
                        ok_k = False; break
                    # Also check no two wires disagree on whether to swap the same pair!
                    # Wait: if wire A sits at u and stays, wire B sits at u^(1<<j) and wants to swap -> CONFLICT!
                    swap_pairs = set(p for _, p in swaps_k if _ == st_idx)
                    for c_pos, n_pos in zip(cur, nxt):
                        if c_pos == n_pos:
                            p_cand = (min(c_pos, c_pos ^ (1 << j)), max(c_pos, c_pos ^ (1 << j)))
                            if p_cand in swap_pairs:
                                ok_k = False; break
                    if not ok_k: break
                    cur = nxt
                if not ok_k:
                    valid_all = False; break
                used_swaps.update(swaps_k)
            if valid_all:
                if len(used_swaps) < best[0]:
                    best = (len(used_swaps), (perm, off))
    print(f"  XOR-butterfly L={L} K={K}: best={best[0]} swaps, cfg={best[1]}", flush=True)

for L in (9, 10, 11):
    for K in (8, 9):
        test_butterfly_orders(L, K)

# 2. WAIT A SECOND! What about ARBITRARY PERMUTATION OF OUTPUT WIRES (renaming X[0..21] after NORM!)?!
# Remember ROOT/CENTRE/DIV1 only care which wire holds which bit of n, NOT physical qubit indices!
# Wait: NORM undo MUST return x to its EXACT original physical wires [0..21], which is automatic if undo = mirror(fwd)!
# So in NORM, ANY output wire permutation pi of the 11 wires is 100% FREE (0 Toffolis — just wire renaming!!)!
# TEST XOR-BUTTERFLY WITH ARBITRARY INPUT-OUTPUT OFFSET/PERMUTATION!
print("\n=== 2. ARBITRARY OUTPUT PERMUTATION (FREE WIRE RENAMING!) + GENERAL SWAP NETWORK ===", flush=True)
# Check: if we want st[pi[p + k]] = p for all p in 0..L-1-k (i.e. shift followed by fixed permutation pi!),
# let's test ALL 16 bit-XOR output masks + all 16 cyclic shifts on XOR-butterfly!
for L in (10, 11):
    for K in (9,):
        best = (999, None)
        for perm in itertools.permutations([0, 1, 2, 3]):
            for off_in in range(16):
                for xor_out in range(16):
                    # Try mapping p -> (p + k + off_in) ^ xor_out (fixed permutation of output positions!)
                    # Wait: only works if S_in == S_out? No, S_out can be any subset of size L if we stay in S_in (11 physical wires)!
                    # So S_out MUST equal S_in (the same 11 physical wires!).
                    S = set((i + off_in) & 15 for i in range(L))
                    # Check if xor_out maps S to S (or check all off_out with S_out == S)
                    if not all(((x ^ xor_out) in S) for x in S):
                        continue
                    valid_all = True
                    used_swaps = set()
                    for k in range(K + 1):
                        cur = [(p + off_in) & 15 for p in range(L - k)]
                        dst = [((p + k + off_in) & 15) ^ xor_out for p in range(L - k)]
                        ok_k = True
                        swaps_k = []
                        for st_idx, j in enumerate(perm):
                            nxt = []
                            sp = set()
                            for c_pos, d_pos in zip(cur, dst):
                                if ((c_pos ^ d_pos) >> j) & 1:
                                    np_pos = c_pos ^ (1 << j)
                                    if np_pos not in S: ok_k = False; break
                                    pair = (min(c_pos, np_pos), max(c_pos, np_pos))
                                    sp.add(pair); swaps_k.append((st_idx, pair)); nxt.append(np_pos)
                                else:
                                    nxt.append(c_pos)
                            if not ok_k or len(set(nxt)) != len(nxt): ok_k = False; break
                            for c_pos, n_pos in zip(cur, nxt):
                                if c_pos == n_pos:
                                    pc = (min(c_pos, c_pos ^ (1 << j)), max(c_pos, c_pos ^ (1 << j)))
                                    if pc in sp: ok_k = False; break
                            if not ok_k: break
                            cur = nxt
                        if not ok_k: valid_all = False; break
                        used_swaps.update(swaps_k)
                    if valid_all and len(used_swaps) < best[0]:
                        best = (len(used_swaps), (perm, off_in, xor_out))
        print(f"  XOR-butterfly+xor_out L={L} K={K}: best={best[0]}, cfg={best[1]}", flush=True)

# 3. NOW CHECK: HOW DID 19ac00a3 GET 28 TOTAL SWAPS (14 CCX + 14 CSWAP) FOR 22 BITS?!
# WAIT A SECOND!! CHECK A 2-STAGE/3-STAGE **4-WAY / SERIAL / COMBINED** SHIFT OR CHECK IF
# SOME POSITIONS ARE ALREADY MOVED BY THE THERMOMETER!!
# Look at lane-invsqrt2.md line 122:
#   "after it (instruction 243) q2 already holds x_(21-2k), n's top bit, in every class,
#    and the other wires hold partly shifted bits beside XOR differences of neighbours
#    (~x18^x19, ~x16^x17, ...)."
# WAIT A SECOND!! WHAT ABOUT L=11, K=9 USING **BINARY BARREL WITH k0, k1, k2, k3** WHERE
# WE PRUNE DEAD SWAPS FROM SERIAL (p, p+d) STAGES IN ALL 24 ORDERS?!
print("\n=== 3. SERIAL (NON-DISJOINT) BARREL SHIFTER IN ALL 24 ORDERS (L=10, 11; K=9) ===", flush=True)
for L in (10, 11):
    for K in (9,):
        best_ser = (999, None)
        for perm in itertools.permutations([1, 2, 4, 8]):
            for dir_bits in itertools.product([0, 1], repeat=4):
                # Stage s shifts by d = perm[s] when (k & d) != 0!
                # Order of swaps within stage s: top-down (L-1-d down to 0) or bottom-up (0 up to L-1-d)
                # Wait: to shift a register LEFT by d using adjacent/stride-d swaps when top d bits are 0:
                # Top-down: for p = L-1-d down to 0: swap(p, p+d) -> moves [0..L-1-d] to [d..L-1]!
                # Check if top d bits are ACTUALLY 0 when (k & d) != 0 in this stage order!
                # Track for every k in 0..K!
                # Wait: in stage order perm, at stage s, the shift so far is sum of earlier (k & d_prev).
                # If we do top-down swaps (p, p+d) for p from L-1-d down to 0, ANY swap where BOTH are None is dead!
                ops = []
                for s_idx, d in enumerate(perm):
                    rng_p = range(L - 1 - d, -1, -1) if dir_bits[s_idx] == 0 else range(0, L - d)
                    for p in rng_p:
                        ops.append([p, p + d, d, False])
                # Verify and mark live!
                ok = True
                for k in range(K + 1):
                    st = list(range(L - k)) + [None] * k
                    for op in ops:
                        if k & op[2]:
                            a, b = op[0], op[1]
                            if st[a] is not None or st[b] is not None:
                                op[3] = True
                            st[a], st[b] = st[b], st[a]
                    if st != [None] * k + list(range(L - k)):
                        ok = False; break
                if ok:
                    n_live = sum(1 for op in ops if op[3])
                    if n_live < best_ser[0]:
                        best_ser = (n_live, (perm, dir_bits))
        print(f"  Serial barrel L={L} K={K}: best={best_ser[0]}, cfg={best_ser[1]}", flush=True)

# 4. CHECK MIXED-RADIX / ARBITRARY DECOMPOSITIONS OF k IN 0..9 ON L=10, 11!
# Wait: what if we allow ANY swap (a, b) with ANY control truth table mask_k (arbitrary subset of 0..K)?
# Count the exact lower bound from exp25/27b and run fast greedy/local-search on L=7, 8, 9, 10, 11!
print("\n=== 4. CHECK GENERALIZED BUTTERFLY (ARBITRARY RADIX / PAIRING) FOR L=7..11, K=L-1/9 ===", flush=True)
# Test cyclic-shift / radix-3 / radix-5 / hybrid decompositions!
# For example: split k in 0..9 as k = q*m + r!
for L, K in [(7, 6), (8, 7), (9, 8), (10, 9), (11, 9)]:
    # Try 2-level, 3-level, 4-level decompositions with arbitrary strides d_i in 1..8!
    # In a stage with stride d, wires in each residue class mod d can be shifted by 0 or d, or swapped in disjoint pairs!
    # Wait: a butterfly stage of stride d ONLY swaps disjoint pairs (p, p+d) where (p // d) % 2 == 0!
    # Notice for d=3, disjoint pairs are (0,3),(1,4),(2,5) and (6,9),(7,10)!
    # Can a sequence of 4 disjoint-pair stages with strides (d0, d1, d2, d3) implement shift by k in 0..K?!
    # Check by BFS of reachable positions for EACH wire p -> p+k!
    best_d = (999, None)
    for strides in itertools.product([1, 2, 3, 4, 5, 6, 7, 8], repeat=4):
        if sum(strides) < K: continue
        # Check if every k in 0..K is a subset sum of strides? Not even required, wait:
        # For disjoint-pair stages, each wire can move +/- d_s or 0 at stage s.
        # Quick filter: check if wire 0 can reach every k in 0..K!
        reach = {0}
        for d in strides:
            nr = set(reach)
            for x in reach:
                if (x // d) % 2 == 0 and x + d < L: nr.add(x + d)
                elif (x // d) % 2 == 1 and x - d >= 0: nr.add(x - d)
            reach = nr
        if not all(k in reach for k in range(K + 1)):
            continue
        # Count max pairs across these 4 stages
        tot_p = sum(sum(1 for p in range(L) if (p // d) % 2 == 0 and p + d < L) for d in strides)
        if tot_p < best_d[0]:
            # Now verify if EVERY k in 0..K has a valid conflict-free swap assignment!
            ok_all = True
            used = set()
            for k in range(K + 1):
                # Backtrack / DP over the 4 stages? Just check if each stage has <= 6 pairs (<= 64 masks) — no, 4 stages!
                # Wait: for each wire p in 0..L-1-k, find all valid 4-stage trajectories from p to p+k!
                trajs = []
                ok_k = True
                for p in range(L - k):
                    t_p = []
                    def dfs(st_i, pos, path):
                        if st_i == 4:
                            if pos == p + k: t_p.append(path)
                            return
                        d = strides[st_i]
                        # Stay
                        dfs(st_i + 1, pos, path + ((st_i, pos, pos),))
                        # Move
                        if (pos // d) % 2 == 0 and pos + d < L:
                            dfs(st_i + 1, pos + d, path + ((st_i, pos, pos + d),))
                        elif (pos // d) % 2 == 1 and pos - d >= 0:
                            dfs(st_i + 1, pos - d, path + ((st_i, pos - d, pos),))
                    dfs(0, p, ())
                    if not t_p: ok_k = False; break
                    trajs.append(t_p)
                if not ok_k: ok_all = False; break
                # Check if there is a conflict-free choice of one trajectory per wire p!
                # Since usually len(t_p) == 1..2, simple backtracking finds it instantly!
                chosen = [None]
                def bt(wi, must_swap, must_stay):
                    if wi == len(trajs):
                        chosen[0] = set(must_swap); return True
                    for path in trajs[wi]:
                        ms = set(must_swap); my = set(must_stay)
                        good = True
                        for st_i, a, b in path:
                            d = strides[st_i]
                            if a != b:
                                key = (st_i, a, b)
                                if key in my: good = False; break
                                ms.add(key)
                            else:
                                # Staying at a -> its partner pair must NOT swap!
                                if (a // d) % 2 == 0 and a + d < L: key = (st_i, a, a + d)
                                elif (a // d) % 2 == 1 and a - d >= 0: key = (st_i, a - d, a)
                                else: continue
                                if key in ms: good = False; break
                                my.add(key)
                        if good and bt(wi + 1, ms, my): return True
                    return False
                if not bt(0, set(), set()):
                    ok_all = False; break
                used.update(chosen[0])
            if ok_all and len(used) < best_d[0]:
                best_d = (len(used), strides)
    print(f"  4-stage generalized disjoint-pair L={L} K={K}: best={best_d[0]}, strides={best_d[1]}", flush=True)
