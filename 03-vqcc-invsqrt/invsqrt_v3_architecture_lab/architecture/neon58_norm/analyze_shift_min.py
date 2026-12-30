"""Search for minimal-CSWAP zero-supported shift networks for L=11, L=10, K=9.
We test:
1. Arbitrary-sequence greedy/beam search over ALL (L choose 2) swap pairs (a, b) with arbitrary control truth tables c(k) in {0,1}^(K+1).
2. Exact CP-SAT / MILP lower/upper bounds for small S (e.g. S=12..16).
3. Also check if k in 0..8 (or k in 0..9 with leading bit extracted) saves more!
"""
import itertools
import random
import time

def verify_net(L, K, net):
    for k in range(K + 1):
        st = list(range(L - k)) + [None] * k
        for a, b, mask in net:
            if (mask >> k) & 1:
                st[a], st[b] = st[b], st[a]
        if st != [None] * k + list(range(L - k)):
            return False
    return True

def dist_state(L, K, states):
    """Exact minimum number of transpositions needed for each k, summed (or max)."""
    # For each k, compute minimum transpositions to move every live item i (0..L-1-k) from its current pos to i+k.
    # Notice: each cycle of length c with all live items needs c-1 transpositions;
    # a chain starting at a live item and ending at a None (zero) of length m needs m-1 transpositions!
    # In fact, if we count: for each live item i not at target i+k, it must move.
    # Better: exact min transpositions for partial permutation f: live -> target!
    tot = 0
    mx = 0
    for k in range(K + 1):
        st = states[k]
        # Map cur_pos -> target_pos for live items, None for zeros
        pos_of = {}
        for p, v in enumerate(st):
            if v is not None:
                pos_of[p] = v + k
        # Find cycles completely inside pos_of, and chains ending outside pos_of
        vis = set()
        sw = 0
        for p in pos_of:
            if p in vis:
                continue
            cur = p
            path = []
            while cur in pos_of and cur not in vis:
                vis.add(cur)
                path.append(cur)
                cur = pos_of[cur]
            if cur in path:
                # pure cycle!
                idx = path.index(cur)
                cyc_len = len(path) - idx
                if cyc_len > 1:
                    sw += cyc_len - 1
                sw += idx # tail leading into cycle
            else:
                # chain ending at a None (outside pos_of) or already visited
                # Wait: if it ends at None, every step in path needs 1 swap!
                # Wait: if path has length m ending at None: e.g. p0 -> p1 (None), needs 1 swap!
                # If cur was already visited, it's a tail merging? Impossible because target_pos is injective!
                sw += len(path)
        tot += sw
        if sw > mx:
            mx = sw
    return mx, tot

def apply_swap(states, a, b, mask):
    out = []
    for k, st in enumerate(states):
        if (mask >> k) & 1:
            ns = list(st)
            ns[a], ns[b] = ns[b], ns[a]
            out.append(tuple(ns))
        else:
            out.append(st)
    return tuple(out)

def best_mask_for_pair(L, K, states, a, b):
    """For a fixed pair (a, b), choose independently for each k whether swapping (a, b) reduces exact transposition count!"""
    mask = 0
    gain = 0
    for k in range(K + 1):
        st = states[k]
        if st[a] is None and st[b] is None:
            continue
        # Compute min swaps before and after
        def min_sw(s):
            pos_of = {p: v + k for p, v in enumerate(s) if v is not None}
            vis = set()
            sw = 0
            for p in pos_of:
                if p in vis:
                    continue
                cur = p
                path = []
                while cur in pos_of and cur not in vis:
                    vis.add(cur)
                    path.append(cur)
                    cur = pos_of[cur]
                if cur in path:
                    idx = path.index(cur)
                    cyc = len(path) - idx
                    if cyc > 1:
                        sw += cyc - 1
                    sw += idx
                else:
                    sw += len(path)
            return sw
        d0 = min_sw(st)
        ns = list(st); ns[a], ns[b] = ns[b], ns[a]
        d1 = min_sw(ns)
        if d1 < d0:
            mask |= (1 << k)
            gain += (d0 - d1)
    return mask, gain

def beam_search(L, K, width=80, max_steps=18):
    init = tuple(tuple(list(range(L - k)) + [None] * k) for k in range(K + 1))
    pairs = [(a, b) for a in range(L) for b in range(a + 1, L)]
    beam = [(dist_state(L, K, init), init, [])]
    for step in range(1, max_steps + 1):
        cand = {}
        for (mx, tot), states, path in beam:
            if tot == 0:
                return path
            for a, b in pairs:
                mask, gain = best_mask_for_pair(L, K, states, a, b)
                if gain == 0:
                    continue
                # Also try variants? First just the greedy-optimal mask for (a,b)
                ns = apply_swap(states, a, b, mask)
                d = dist_state(L, K, ns)
                if d[1] == 0:
                    return path + [(a, b, mask)]
                key = ns
                if key not in cand or d < cand[key][0]:
                    cand[key] = (d, ns, path + [(a, b, mask)])
        # Sort by (mx, tot) and also keep diversity
        items = sorted(cand.values(), key=lambda x: (x[0][0] * 100 + x[0][1], x[0][0]))
        beam = items[:width]
        print(f"  L={L} K={K} step {step}: best (mx, tot)={beam[0][0]}")
    return None

for L, K in [(11, 9), (10, 9)]:
    t0 = time.time()
    net = beam_search(L, K, width=60, max_steps=17)
    print(f"Result L={L} K={K}: {len(net) if net else None} switches in {time.time()-t0:.2f}s")
    if net:
        assert verify_net(L, K, net)
        print("  switches:", [(a, b, bin(m)) for a, b, m in net])
