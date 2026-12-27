import itertools

def test_butterfly_variants(L, K):
    best = (999, None)
    # 1. Standard mod-16 butterfly shifted by offset, with arbitrary stage order and bit-reversal
    # Actually, generalized butterfly: pick a sequence of step sizes (d0, d1, ..., ds-1)
    # or binary stages with offsets!
    for off in range(16):
        # positions are off, off+1, ..., off+L-1 (all in 0..15 if off+L <= 16, or wrap mod 16)
        if off + L > 16:
            continue
        for rev_dir in (False, True):
            # In a binary adder shift: adding k to position idx (in 0..15)
            # If we process bit j=0,1,2,3 in order:
            # At stage j (d=2^j), an element currently at pos p moves by +d if ((p_orig + k) >> j) & 1 != ...
            # Wait: more generally, we just want a bijection on 0..15 that maps
            # idx -> idx + k (for idx in [off, off+L-1-k]) where top k entries are None!
            # Using standard low-bit-first butterfly on 16 wires, pruned to active wires:
            raw = []
            for j in range(4):
                d = 1 << j
                m = 1 << j
                for p in range(16):
                    q = p + d
                    if (p & d) == 0 and q < 16:
                        # truth for swap(p, q) at k:
                        # In mod-16 shift by +k:
                        # stage j swaps (p, p+d) iff ((k >> j) & 1) ^ ((p % m) < (k % m))
                        # Wait: that's for +k mod 16! Let's check both +k and -k!
                        pass
            for sign in (1, -1):
                raw = []
                for j in range(4):
                    d = 1 << j
                    m = 1 << j
                    for p in range(16):
                        q = p + d
                        if (p & d) == 0 and q < 16:
                            if sign == 1:
                                truth = sum((((k >> j) & 1) ^ int((p % m) < (k % m))) << k for k in range(K + 1))
                            else:
                                # shift by -k mod 16: equivalent to +(16-k) mod 16
                                truth = 0
                                for k in range(K + 1):
                                    kk = (16 - k) & 15
                                    bit = ((kk >> j) & 1) ^ int((p % m) < (kk % m))
                                    truth |= (bit << k)
                            raw.append([j, p, q, truth, False, False])
                # Check if all live values stay within [0..15] AND only touch a subset of wires!
                used_wires = set()
                ok = True
                for k in range(K + 1):
                    st = [None] * 16
                    if sign == 1:
                        for i in range(L - k):
                            st[off + i] = i
                    else:
                        for i in range(L - k):
                            st[off + L - 1 - i] = i
                    for op in raw:
                        if (op[3] >> k) & 1:
                            a, b = op[1], op[2]
                            if st[a] is not None or st[b] is not None:
                                op[4] = True
                                if st[a] is not None and st[b] is not None:
                                    op[5] = True  # needs CSWAP, else CCX!
                            st[a], st[b] = st[b], st[a]
                            if st[a] is not None: used_wires.add(a)
                            if st[b] is not None: used_wires.add(b)
                    # Check final state
                    if sign == 1:
                        exp = [None] * 16
                        for i in range(L - k):
                            exp[(off + i + k) & 15] = i
                    else:
                        exp = [None] * 16
                        for i in range(L - k):
                            exp[(off + L - 1 - i - k) & 15] = i
                    if st != exp:
                        ok = False
                        break
                if ok and len(used_wires) <= L:
                    live = [op for op in raw if op[4]]
                    cswaps = sum(1 for op in live if op[5])
                    ccxs = len(live) - cswaps
                    if len(live) < best[0]:
                        best = (len(live), (off, sign, len(used_wires), ccxs, cswaps, [(op[0], op[1], op[2], bin(op[3])) for op in live]))
    return best

for L in (11, 10, 9):
    for K in (9, 10):
        res = test_butterfly_variants(L, K)
        print(f"L={L} K={K}: best={res[0]} info={res[1][:5] if res[1] else None}")

# Now test ALL mod-M (M = L..16) low-bit-first AND mixed-radix shift networks!
print("\n--- Testing mixed-radix (e.g. factorizations of M=11,12,13,14,15,16) ---")
# Wait: a shift by k in 0..K on L wires (mapping [0..L-1-k, None*k] -> [None*k, 0..L-1-k])
# Suppose we decompose k = k_0 + s_1*k_1 + s_2*k_2 + ... or use arbitrary shift steps d_0, d_1, ...
# For each step d, we can EITHER do a butterfly layer (pairs (p, p+d)) OR a ripple layer!
# Even simpler: check arbitrary step sets where each step is a matching of pairs (a, b) with b - a = d!

def test_general_steps(L, K):
    # Test all subsets of steps of size 4 from 1..10 that can represent 0..K with 0/1 coefficients!
    steps_pool = list(range(1, 10))
    best = (999, None)
    for comb in itertools.combinations(steps_pool, 4):
        # Check if every k in 0..K has at least one subset sum in comb
        reps = {k: [] for k in range(K + 1)}
        for mask in range(16):
            s = sum(comb[i] for i in range(4) if (mask >> i) & 1)
            if s <= K:
                reps[s].append(mask)
        if any(len(v) == 0 for v in reps.values()):
            continue
        # For each permutation of comb, try ripple-shift (reverse order of p so target is 0 if possible)
        # Wait: in a ripple shift by +d, you MUST swap (L-1-d, L-1), ..., (0, d), which is L-d swaps
        # unless some wires are ALWAYS None when that step fires!
        # Let's check for each permutation and each choice of reps[k] (pick unique rep or optimize):
        for perm in itertools.permutations(comb):
            # Greedy pick rep for each k that minimizes max active index? Try simple canonical rep first.
            # Actually, for each stage i with step d = perm[i], a ripple shift by +d touches positions
            # where at least one of the elements moving is non-None!
            # Even better: check if every element in stage i shifts by +d when bit_i(k) == 1.
            # Wait: how many swaps does stage i need?
            # If positions [a .. b] are live when bit_i(k) == 1, shifting them by +d takes:
            # ONLY len(live_pos_when_firing) swaps! Because we shift right-to-left:
            # for p from max_live down to min_live: swap(p, p+d) (if p+d is 0, it's a CCX!).
            # Wait: what if two elements at p and p+d are both live? Still 1 swap (p+d moves to p+2d FIRST)!
            # So the number of swaps in stage i is just |{p : exists k with bit_i(k)=1 and pos p is live}|!
            # WAIT A SECOND!! IS THAT TRUE?!
            # CHECK: If p is live, we move p -> p+d. Doing p from HIGH to LOW:
            # When we process p, p+d was ALREADY moved to p+2d (so p+d is now 0, UNLESS p+d was not moved — wait:
            # if p+d wasn't live for THIS k, p+d is ALREADY 0!).
            # Wait: for a DIFFERENT k', p+d might be live and moved to p+2d, leaving p+d = 0!
            # WAIT A SECOND! If you run for p = max_p down to 0: if p is NOT live for this k, then swapping (p, p+d)
            # swaps 0 with 0 -> NO-OP! And if p IS live, p+d has ALREADY been evacuated (to p+2d, or was 0) ->
            # EVERY SINGLE GATE IN HIGH-TO-LOW ORDER IS A CCX INTO ZERO?!!
            # HOLD ON! Only if you swap (p, p+d) when bit_i(k)=1:
            # Suppose L=10, d=1, k=1: live = {0..8}, 9 is 0.
            # Swap (8,9): 8->9, 8 becomes 0!
            # Swap (7,8): 7->8, 7 becomes 0!
            # ...
            # Swap (0,1): 0->1, 0 becomes 0!
            # ALL 9 GATES ARE CSWAPs (well, actually CX(8,9)+CCX(ctrl,8,9)? No, when ctrl=0 you MUST NOT swap 8 and 9!
            # Wait: when ctrl=1, 9 is 0, so CCX(ctrl, 8, 9) copies 8 into 9, THEN you STILL have to clear 8!
            # To clear 8 with CCX you'd need another Toffoli — whereas CSWAP(ctrl, 8, 9) is 1 Toffoli!
            # UNLESS 8 is KNOWN TO BE 0 when ctrl=0? No!
            #Wait: in ANY case, each pair (p, p+d) costs 1 Toffoli (CSWAP)!
            # Let's count total active pairs across all 4 stages!
            # Choose rep for each k dynamically or enumerate? For comb=(1,2,4,8) rep is unique.
            if len(reps[K]) == 1 and all(len(v) == 1 for v in reps.values()):
                chosen = {k: v[0] for k, v in reps.items()}
                # Simulate
                total = 0
                counts = []
                # Track for each k the set of live positions
                live_by_k = {k: set(range(L - k)) for k in range(K + 1)}
                for idx_s, d in enumerate(perm):
                    orig_bit = comb.index(d)
                    active_p = set()
                    for k in range(K + 1):
                        if (chosen[k] >> orig_bit) & 1:
                            active_p |= live_by_k[k]
                            live_by_k[k] = {p + d for p in live_by_k[k]}
                    counts.append((d, len(active_p)))
                    total += len(active_p)
                if total < best[0]:
                    best = (total, (comb, perm, counts))
    return best

for L in (11, 10):
    for K in (9, 10):
        print(f"Ripple L={L} K={K}: {test_general_steps(L, K)}")
