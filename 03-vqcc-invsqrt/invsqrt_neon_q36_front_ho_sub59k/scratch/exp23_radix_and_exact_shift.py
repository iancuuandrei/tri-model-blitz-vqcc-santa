from functools import lru_cache

# 1. Exact DP for zero-supported shift network using arbitrary radix r at each level,
# PLUS checking whether the last partial block needs fewer swaps!
# Wait: for a block of size r (full block) needing cyclic shift by s in 0..r-1:
# Wait: does a cyclic shift of r elements by s in 0..r-1 ALWAYS take r-1 swaps?
# Wait: for r=2: s in {0,1} -> 1 swap.
# For r=3: s in {0,1,2} -> 2 swaps! Check:
#   s=0: [0,1,2]
#   s=1: [2,0,1]
#   s=2: [1,2,0]
#   Wait: can ALL 3 cyclic shifts of 3 NON-ZERO elements be done in 2 swaps?!
#   Check! Swap1=(a,b) under c1(s), Swap2=(c,d) under c2(s).
#   With 2 swaps, the 4 possible control combinations give AT MOST 4 permutations:
#   id, (a,b), (c,d), (a,b)*(c,d).
#   If (a,b)=(0,1), (c,d)=(1,2):
#   (0,1) alone -> [1,0,2] (odd!)
#   (1,2) alone -> [0,2,1] (odd!)
#   BOTH -> [0,1,2] -> [1,0,2] -> [1,2,0] (s=2)!
#   Wait: how do you get s=1 ([2,0,1])?! You CAN'T with 2 fixed swaps because (0,1)*(1,2) only gives ONE 3-cycle,
#   and the other 3-cycle [2,0,1] needs (1,2)*(0,1) — opposite order!
#   WHOA!! THANK GOODNESS WE CHECKED!!
#   Let's check: a 3-element cyclic shift (for ALL non-zero elements) needs 3 swaps: (0,1), (1,2), (0,1)!
#   WAIT: unless one of the elements is ZERO (like in our L=3 zero-supported shift where s=1 had [0,1,Z]!),
#   OR unless you allow the output order to be PERMUTED!!

def check_cyclic_min_swaps(r, max_swaps=6, allow_zero_top=False, K=None):
    """Find minimum number of fixed-pair controlled swaps to do shift by s in 0..K on r items."""
    if K is None:
        K = r - 1
    pairs = [(i, j) for i in range(r) for j in range(i + 1, r)]
    # Target mappings for each s in 0..K:
    targets = []
    for s in range(K + 1):
        if allow_zero_top:
            src = list(range(r - s)) + [None] * s
            dst = [None] * s + list(range(r - s))
        else:
            src = list(range(r))
            dst = [(i - s) % r for i in range(r)]
        targets.append((tuple(src), tuple(dst)))

    import itertools
    for m in range(1, max_swaps + 1):
        for seq in itertools.product(pairs, repeat=m):
            # Avoid adjacent identical pairs
            if any(seq[i] == seq[i + 1] for i in range(m - 1)):
                continue
            ok = True
            for src, dst in targets:
                found = False
                for mask in range(1 << m):
                    st = list(src)
                    for idx, (a, b) in enumerate(seq):
                        if (mask >> idx) & 1:
                            st[a], st[b] = st[b], st[a]
                    if tuple(st) == dst:
                        found = True
                        break
                if not found:
                    ok = False
                    break
            if ok:
                return m, seq
    return None

print("Cyclic full (no zeros):")
for r in (2, 3, 4):
    print(f"  r={r}: {check_cyclic_min_swaps(r, max_swaps=5, allow_zero_top=False)}")

print("Zero-supported shift (top s elements are None):")
for r in (2, 3, 4, 5):
    print(f"  L={r} K={r-1}: {check_cyclic_min_swaps(r, max_swaps=5, allow_zero_top=True)}")
