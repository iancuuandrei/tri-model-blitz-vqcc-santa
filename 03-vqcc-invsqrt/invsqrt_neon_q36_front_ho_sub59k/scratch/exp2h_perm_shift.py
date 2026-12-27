"""Scratch Exp 2h: TEST REVERSAL / ARBITRARY OUTPUT PERMUTATION `pi` FOR ZERO-SUPPORTED SHIFT!
WAIT A SECOND!!
For ANY fixed output wire permutation `pi` (costs 0 Toffolis — just wire relabeling!!):
  Shift by k followed by reversal maps `i -> (L - 1 - k - i)` for `i in 0..L-1-k`!
  Notice: `i <-> (L - 1 - k - i)` is a PRODUCT OF DISJOINT 2-CYCLES (an INVOLUTION!) of size floor((L-k)/2)!!
  Wait: even more generally, ANY fixed permutation `pi` at the end is FREE (0 Toffolis)!
  Let's test:
    1. Exact minimum swaps for L=4, 5, 6 with arbitrary `pi`!
    2. Reversal-butterfly / Benes / recursive involution shift for L=8, 10, 11!
"""
import itertools

# 1. Exact check for L=4, K=3 with arbitrary output permutation pi (0 Toffolis relabeling!):
# Can L=4, K=3 be done in ONLY **3** CSWAPs (vs butterfly=4)?!
def check_L4_3swaps():
    all_e = [(a, b) for a in range(4) for b in range(a + 1, 4)]
    for e1 in all_e:
        for e2 in all_e:
            if e2 == e1: continue
            for e3 in all_e:
                if e3 == e2: continue
                edges = (e1, e2, e3)
                # Compute all reachable states for k=0, 1, 2, 3 (each has 8 subsets!)
                reach = []
                for k in range(4):
                    start = list(range(4 - k)) + [-1] * k
                    rs = set()
                    for mask in range(8):
                        st = start[:]
                        for i, (a, b) in enumerate(edges):
                            if (mask >> i) & 1:
                                st[a], st[b] = st[b], st[a]
                        rs.add(tuple(st))
                    reach.append(rs)
                # Does there exist a fixed permutation pi of (0,1,2,3) such that for ALL k=0..3,
                # goal_k = tuple([-1]*k + list(range(4-k))) permuted by pi is in reach[k]?!
                for pi in itertools.permutations(range(4)):
                    ok = True
                    for k in range(4):
                        raw = [-1] * k + list(range(4 - k))
                        goal = tuple(raw[pi[j]] for j in range(4))
                        if goal not in reach[k]:
                            ok = False; break
                    if ok:
                        print(f"EUREKA L=4, K=3 IN ONLY **3** SWAPS (vs butterfly=4)!! edges={edges}, pi={pi}")
                        return edges, pi
    print("L=4, K=3 in 3 swaps: NONE")
    return None

check_L4_3swaps()

# 2. WAIT A SECOND!! CHECK `L = 11` WITH **TWO** HALVES OR **RECURSIVE SHIFT WITH ARBITRARY `pi`**!!
# Wait: If L=4 dropped from 4 -> 3 swaps using `pi`, check L=5 (butterfly=5 -> 4?!), L=6 (butterfly=7 -> 5 or 6?!),
# L=8 (butterfly=12 -> 9 or 10?!), L=10 (butterfly=15 -> 12 or 13?!), L=11 (butterfly=17 -> **14**?!)!!
def check_small(L, n_swaps):
    all_e = [(a, b) for a in range(L) for b in range(a + 1, L)]
    # Notice: for k=0, goal is `pi` itself!
    # So `pi` MUST be reachable from `(0, 1, ..., L-1)` in `edges`!
    # That means we don't even have to loop over all L! permutations — ONLY loop over `reach[0]` (at most 2^n_swaps states)!!
    import random
    # For L=5, n_swaps=4: total edge sequences = 10 * 9^3 = 7,290 -> EXACT EXHAUSTIVE SEARCH IN 0.2 SECONDS!!
    if L == 5 and n_swaps == 4:
        for e1 in all_e:
            for e2 in all_e:
                if e2 == e1: continue
                for e3 in all_e:
                    if e3 == e2: continue
                    for e4 in all_e:
                        if e4 == e3: continue
                        edges = (e1, e2, e3, e4)
                        # Compute reach[0] (at most 16 perms!)
                        r0 = set()
                        for m in range(16):
                            st = list(range(5))
                            for i, (a, b) in enumerate(edges):
                                if (m >> i) & 1: st[a], st[b] = st[b], st[a]
                            r0.add(tuple(st))
                        # For each candidate pi in r0 (meaning output pos j holds slot pi[j] of canonical [-1]*k + [0..L-1-k]):
                        # Check k=1..4!
                        r_ks = []
                        for k in range(1, 5):
                            start = list(range(5 - k)) + [-1] * k
                            rs = set()
                            for m in range(16):
                                st = start[:]
                                for i, (a, b) in enumerate(edges):
                                    if (m >> i) & 1: st[a], st[b] = st[b], st[a]
                                rs.add(tuple(st))
                            r_ks.append(rs)
                        for pi in r0:
                            ok = True
                            for k in range(1, 5):
                                raw = [-1] * k + list(range(5 - k))
                                goal = tuple(raw[pi[j]] for j in range(5))
                                if goal not in r_ks[k - 1]:
                                    ok = False; break
                            if ok:
                                print(f"EUREKA L=5, K=4 IN ONLY **4** SWAPS (vs butterfly=5)!! edges={edges}, pi={pi}")
                                return edges, pi
        print("L=5, K=4 in 4 swaps: NONE")

check_small(5, 4)

# 3. WAIT A SECOND!! CHECK WHAT HAPPENS TO BUTTERFLY(L, K) WHEN WE PICK THE BEST `pi` (OUTPUT PERMUTATION)
#    AND PRUNE ANY SWAP THAT BECOMES CONSTANT (ALWAYS-ON OR ALWAYS-OFF) FOR ALL k in 0..K!!
#    HOLD EVERYTHING!! STOP AND CHECK THIS!!
#    In a butterfly network of 4 stages on L wires, ANY stage-3 swap that is ALWAYS-ON or NEVER-NEEDED
#    under some output permutation `pi` (i.e. shifting by a constant offset `c`, OR reversing!) DISAPPEARS!!
#    Let's check ALL 16 cyclic/XOR/affine output permutations of a 16-wire butterfly for L=11, K=10 and L=10, K=10!!
print("\n=== CHECKING ALL AFFINE/XOR OUTPUT PERMUTATIONS `pi(j)` ON BUTTERFLY FOR L=11, L=10, L=8 ===")
for L, K in [(4, 3), (5, 4), (6, 5), (7, 6), (8, 7), (9, 8), (10, 9), (10, 10), (11, 9), (11, 10)]:
    best = (999, None)
    M = 16 if L > 8 else 8
    nst = M.bit_length() - 1
    # Test ALL bit-XOR masks `xor_m` in 0..M-1 AND cyclic shifts `rot` in 0..M-1 AND stage orders!
    for rev_st in (False, True):
        stages = list(reversed(range(nst))) if rev_st else list(range(nst))
        for xor_m in range(M):
            for off in range(M):
                # Map canonical output slot `s` (in 0..L-1) to wire `(off + s) ^ xor_m` (mod M) -> check if all in 0..L-1?
                # Wait: input is at `0..L-1`. Output wires MUST be a permutation of `0..L-1` (no OOB wires)!
                # So `pi_map(s) = ((off + s) % M) ^ xor_m` must map `0..L-1` bijectively into `0..L-1`?
                # Even better: just let input be at `0..L-1`, and at each stage `j`, route item `i` (whose canonical dest is `i+k`)
                # to `target(i+k) = ((i + k + off) % M) ^ xor_m`, provided `{target(0)..target(L-1)} == {0..L-1}`!
                outs = [((s + off) % M) ^ xor_m for s in range(L)]
                if set(outs) != set(range(L)):
                    continue
                swaps = []
                for j in stages:
                    d = 1 << j
                    for p in range(M):
                        if (p & d) == 0:
                            swaps.append([j, p, p + d, 0, False, False])
                ok = True
                for k in range(K + 1):
                    st = [None] * M
                    for i in range(L - k): st[i] = i
                    for op in swaps:
                        j, p, q = op[0], op[1], op[2]
                        wp = (outs[st[p] + k] >> j) & 1 if st[p] is not None else None
                        wq = (outs[st[q] + k] >> j) & 1 if st[q] is not None else None
                        if wp is not None and wq is not None and wp == wq:
                            ok = False; break
                        do_sw = (wp == 1) or (wq == 0)
                        if do_sw:
                            op[3] |= (1 << k)
                            if st[p] is not None or st[q] is not None:
                                op[4] = True
                                if p >= L or q >= L: op[5] = True
                            st[p], st[q] = st[q], st[p]
                    if not ok: break
                if not ok: continue
                if any(op[5] for op in swaps if op[4]): continue
                # Count NON-CONSTANT swaps!! (A swap that is ALWAYS-ON for all live k is a FREE 0-Toffoli SWAP!!)
                # Check for each swap: is there a constant bool `c` that works for ALL k where (st[p]!=None or st[q]!=None)?
                # Actually even simpler: count swaps whose truth table over ALL k where it's live isn't all-0 and isn't all-1!
                # Re-run to track `live_mask` per swap!
                live_mask = [0] * len(swaps)
                sw_mask = [0] * len(swaps)
                for k in range(K + 1):
                    st = [None] * M
                    for i in range(L - k): st[i] = i
                    for idx, op in enumerate(swaps):
                        j, p, q = op[0], op[1], op[2]
                        wp = (outs[st[p] + k] >> j) & 1 if st[p] is not None else None
                        wq = (outs[st[q] + k] >> j) & 1 if st[q] is not None else None
                        if wp is not None or wq is not None:
                            live_mask[idx] |= (1 << k)
                        do_sw = (wp == 1) or (wq == 0)
                        if do_sw:
                            sw_mask[idx] |= (1 << k)
                            st[p], st[q] = st[q], st[p]
                n_cswap = 0
                for idx in range(len(swaps)):
                    lm = live_mask[idx]; sm = sw_mask[idx] & lm
                    if lm == 0 or sm == 0 or sm == lm:
                        continue  # FREE (0 CSWAP, either identity or unconditional SWAP!)
                    n_cswap += 1
                if n_cswap < best[0]:
                    best = (n_cswap, (rev_st, xor_m, off, outs))
    print(f"  L={L:2d}, K={K:2d}: MIN CSWAPs = {best[0]:2d} | cfg={best[1]}")