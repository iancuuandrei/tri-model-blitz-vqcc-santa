"""Test whether adding A extra |0> ancilla wires (so total W = L + A wires, output lands on ANY fixed
subset of L wires, and the other A wires end at |0> for all k in 0..K) reduces the minimum CSWAP count!
Also test: what if the shift is NOT binary butterfly, e.g., what if input x[0..L-1] is mapped into
L wires chosen from L+A wires via a butterfly on M = L + A wires!
WAIT A SECOND!!
CHECK A BUTTERFLY ON M = 16 WIRES WHERE INPUT IS AT 0..10 AND OUTPUT IS AT off..off+10 (for off in 0..5)!!
"""
# First, fast analytical test: mod-16 (and mod-M) butterfly with output offset off in 0..16-L!
def test_offset_butterfly(L, K):
    best = (999, None)
    for M_bits in (3, 4):
        N = 1 << M_bits
        if N < L: continue
        for in_off in range(N - L + 1):
            for out_off in range(N - L + 1):
                # For each k in 0..K, item i (0 <= i < L-k) starts at in_off + i
                # and must end at out_off + i + k!
                # So the shift amount for class k is s(k) = (out_off - in_off + k) mod N!
                # Wait: does low-bit-first butterfly work for ANY s(k) in 0..N-1? YES!
                # Count how many swaps are LIVE (touch at least one non-None wire across k=0..K)!
                # AND check how many total physical wires are ever touched (must fit in Q=36, i.e., <= L+A)!
                for sign in (1, -1):
                    raw = []
                    for j in range(M_bits):
                        d = 1 << j
                        m = 1 << j
                        for p in range(N):
                            q = p + d
                            if (p & d) == 0 and q < N:
                                truth = 0
                                for k in range(K + 1):
                                    s = (out_off - in_off + k) % N if sign == 1 else (in_off - out_off - k) % N
                                    bit = ((s >> j) & 1) ^ int((p % m) < (s % m))
                                    truth |= (bit << k)
                                raw.append([j, p, q, truth, False, False])
                    used = set()
                    ok = True
                    for k in range(K + 1):
                        st = [None] * N
                        for i in range(L - k):
                            pos0 = (in_off + i) if sign == 1 else (N - 1 - in_off - i)
                            st[pos0] = i
                            used.add(pos0)
                        for op in raw:
                            if (op[3] >> k) & 1:
                                a, b = op[1], op[2]
                                if st[a] is not None or st[b] is not None:
                                    op[4] = True
                                    if st[a] is not None and st[b] is not None:
                                        op[5] = True
                                st[a], st[b] = st[b], st[a]
                                if st[a] is not None: used.add(a)
                                if st[b] is not None: used.add(b)
                        exp = [None] * N
                        for i in range(L - k):
                            pos1 = (out_off + i + k) % N if sign == 1 else (N - 1 - out_off - i - k) % N
                            exp[pos1] = i
                        if st != exp:
                            ok = False
                            break
                    if ok:
                        live = [op for op in raw if op[4]]
                        ccxs = sum(1 for op in live if not op[5])
                        csws = sum(1 for op in live if op[5])
                        cand = (len(live), len(used), ccxs, csws, N, in_off, out_off, sign)
                        if cand < best:
                            best = cand
    return best

print("Offset butterfly (L, K) -> (swaps, wires_used, ccxs, cswaps, N, in_off, out_off, sign):")
for L in range(4, 12):
    for K in (L - 2, L - 1):
        if K >= 1:
            print(f"  L={L:2d} K={K:2d}: {test_offset_butterfly(L, K)}")

# NOW TEST: What if we do bit-reversal or stage-permutation of mod-16 butterfly?!
# Wait: in a butterfly on N=16, there are 4 stages (j=0,1,2,3).
# Low-bit-first (0,1,2,3) adds s mod 16.
# High-bit-first (3,2,1,0) is the INVERSE of low-bit-first (subtracts s mod 16 = adds -s mod 16)!
# WAIT A SECOND!! CHECK HIGH-BIT-FIRST (REVERSED STAGE ORDER)!!
def test_rev_butterfly(L, K):
    best = (999, None)
    for M_bits in (3, 4):
        N = 1 << M_bits
        if N < L: continue
        for in_off in range(N - L + 1):
            for out_off in range(N - L + 1):
                raw = []
                # High-bit-first: inverse of low-bit-first shifting by (-s) mod N!
                for j in range(M_bits - 1, -1, -1):
                    d = 1 << j
                    m = 1 << j
                    for p in range(N):
                        q = p + d
                        if (p & d) == 0 and q < N:
                            truth = 0
                            for k in range(K + 1):
                                s = (in_off - out_off - k) % N  # inverse shifts by -s = out_off - in_off + k!
                                bit = ((s >> j) & 1) ^ int((p % m) < (s % m))
                                truth |= (bit << k)
                            raw.append([j, p, q, truth, False, False])
                used = set()
                ok = True
                for k in range(K + 1):
                    st = [None] * N
                    for i in range(L - k):
                        st[in_off + i] = i
                        used.add(in_off + i)
                    for op in raw:
                        if (op[3] >> k) & 1:
                            a, b = op[1], op[2]
                            if st[a] is not None or st[b] is not None:
                                op[4] = True
                                if st[a] is not None and st[b] is not None:
                                    op[5] = True
                            st[a], st[b] = st[b], st[a]
                            if st[a] is not None: used.add(a)
                            if st[b] is not None: used.add(b)
                    exp = [None] * N
                    for i in range(L - k):
                        exp[(out_off + i + k) % N] = i
                    if st != exp:
                        ok = False; break
                if ok:
                    live = [op for op in raw if op[4]]
                    ccxs = sum(1 for op in live if not op[5])
                    csws = sum(1 for op in live if op[5])
                    cand = (len(live), len(used), ccxs, csws, N, in_off, out_off)
                    if cand < best:
                        best = cand
    return best

print("\nReversed (high-bit-first) butterfly:")
for L in range(4, 12):
    for K in (L - 2, L - 1):
        if K >= 1:
            print(f"  L={L:2d} K={K:2d}: {test_rev_butterfly(L, K)}")
