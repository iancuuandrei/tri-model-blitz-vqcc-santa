"""Scratch Exp 6c: Find a 14-CSWAP-per-lane shift network for NORM (L=11, K=9 or K=10)!
Wait: why did V30/19ac achieve 14 CSWAP/lane (28 CSWAP reverse) + 46 fwd / 37.78 rev?!
Let's test:
  1. All 24 stage orders of {1, 2, 4, 8} (and {1, 2, 4, 7}, etc.) on L=11, K=9 and K=10!
  2. Non-butterfly greedy/exact minimal-CSWAP shift networks (allowing ANY swap pair (a, b) per stage,
     or swapping WITH output permutation pi, OR using 1 extra clean wire, OR moving leading-1 first!).
"""
from itertools import permutations, combinations

def test_butterfly_orders(L, K):
    print(f"=== Butterfly stage orders for L={L}, K={K} ===")
    for order in permutations([0, 1, 2, 3]):
        # For each k in 0..K, decompose shift k into stages in `order`!
        # Wait: standard Beneš/barrel shifter works in ANY order of {1, 2, 4, 8} IF we allow
        # each stage d to shift by d (i.e. swap (p, p+d) on active blocks)!
        # Let's simulate: at stage s_idx with step d = 1<<j, for each k in 0..K,
        # the elements live at positions [off_k .. off_k + L - 1 - k] where off_k is sum of
        # ALREADY-APPLIED shifts of k!
        # A stage with step d adds d to off_k iff (k >> j) & 1 == 1!
        # How many swaps (a, b) with b = a + d (or arbitrary pairing within residue class mod d)
        # are needed to translate [off_k .. off_k + L-1-k] by +d?
        # Wait: in a residue class mod d: indices r, r+d, r+2d, ...
        # To shift a contiguous interval [a..b] up by 1 step in the chain (0,1,2,...),
        # we simply swap from TOP down: (b, b+1), (b-1, b), ..., (a, a+1) -> that's (b-a+1) swaps,
        # UNLESS we swap pairs (2m, 2m+1) in parallel (like butterfly)!
        # Wait: in a standard barrel shifter of step d:
        #   - If we do TOP-DOWN swaps `(p, p+d)` for `p = L-1-d` down to `0` controlled by `f_j` (`(k>>j)&1`):
        #     Wait: if `p+d` is NOT always 0, swapping `(p, p+d)` shifts elements UP by d ONLY when `p+d` was 0!
        #     When `p+d` is NOT 0, top-down `(L-1-d, L-1), ..., (0, d)` CYCLES `0..L-1-d` up by `d` AND moves `L-d..L-1` (which ARE 0 whenever `k >= d`!!) down into `0..d-1`!
        #     AND ANY swap `(p, p+d)` where BOTH `p` and `p+d` are ALWAYS 0 when `(k>>j)&1 == 1` is PRUNED!!
        raw = []
        for j in order:
            d = 1 << j
            for p in range(L - 1 - d, -1, -1):
                raw.append([j, p, p + d, False])
        # Simulate every k in 0..K!
        for k in range(K + 1):
            st = list(range(L - k)) + [None] * k
            for op in raw:
                j, a, b, _ = op
                if (k >> j) & 1:
                    if st[a] is not None or st[b] is not None:
                        op[3] = True
                    st[a], st[b] = st[b], st[a]
            assert st == [None] * k + list(range(L - k)), f"failed order={order} k={k}: {st}"
        live = [(j, a, b) for j, a, b, lv in raw if lv]
        # Count how many swaps depend on ONLY 1 control bit f_j! (ALL OF THEM DO!!)
        if len(live) <= 17:
            by_j = {j: sum(1 for x in live if x[0] == j) for j in order}
            print(f"  order={order} (steps {[1<<j for j in order]}): {len(live):2d} CSWAPs! per-stage={by_j}")

test_butterfly_orders(11, 10)
test_butterfly_orders(11, 9)
test_butterfly_orders(10, 10)
test_butterfly_orders(10, 9)
