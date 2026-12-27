"""Investigate ALL zero-supported shift network constructions for L=10,11 and K=7,8,9,10:
1. All 24 stage orders x 16 index offsets x bit-flips of pruned Butterfly/Omega networks
2. All 24 stage orders of pruned Barrel shifters (linear & cyclic)
3. Exact mixed-radix & arbitrary-radix step sequences
4. Effect of free output permutation pi and free extra ancilla wires!
"""
import itertools

def test_barrel(L, K, steps, cyclic=False):
    """Pruned barrel shifter with stage step sizes `steps` (each stage shifts by d_i or 0)."""
    # For each k in 0..K, find a subset of steps summing to k (if exists)
    # Wait: even more general: for each stage, we can pick per-k shift!
    # First check standard binary representation of k using `steps`
    reps = {}
    for k in range(K + 1):
        found = None
        for mask in range(1 << len(steps)):
            if sum(steps[i] for i in range(len(steps)) if (mask >> i) & 1) == k:
                found = mask
                break
        if found is None:
            return None
        reps[k] = found
    # Simulate all k in 0..K simultaneously with a stage-by-stage barrel swap network
    # In stage s with shift d: for each residue class mod d, shift elements up by d using swaps!
    # Note: in a residue class r, r+d, r+2d, ..., r+md, shifting UP by d when top elements are None:
    # From top down: swap(r+(m-1)d, r+md), ..., swap(r, r+d) moves r+id -> r+(i+1)d and puts top at r!
    # Wait: if we ONLY swap pairs where at least one element is non-None for SOME k that activates stage s!
    st = {k: list(range(L - k)) + [None] * k for k in range(K + 1)}
    swaps = []
    for si, d in enumerate(steps):
        # Which k fire this stage?
        ks_on = [k for k in range(K + 1) if (reps[k] >> si) & 1]
        # Top-down chain per residue class
        for r in range(d):
            chain = list(range(r, L, d))
            for idx in range(len(chain) - 2, -1, -1):
                a, b = chain[idx], chain[idx + 1]
                live = any(st[k][a] is not None or st[k][b] is not None for k in ks_on)
                if live:
                    swaps.append((si, a, b))
                    for k in ks_on:
                        st[k][a], st[k][b] = st[k][b], st[k][a]
    # Verify
    for k in range(K + 1):
        target = [None] * k + list(range(L - k))
        if st[k] != target:
            return None
    return len(swaps), swaps

print("=== 1. PRUNED BARREL SHIFTER (ALL 24 ORDERS OF {1,2,4,8} AND MIXED RADIX) ===")
for L, K in [(11, 9), (10, 9), (11, 7), (10, 7)]:
    best = (999, None)
    for steps in itertools.permutations([1, 2, 4, 8]):
        r = test_barrel(L, K, steps)
        if r and r[0] < best[0]:
            best = (r[0], steps)
    # Also try mixed radix of length 4..5
    for steps in [(1,2,3,4), (4,3,2,1), (1,2,3,6), (6,3,2,1), (1,2,4,3), (3,4,2,1), (1,2,2,4), (4,2,2,1), (1,1,2,4,8), (8,4,2,1,1), (5,4,2,1), (1,2,4,5), (1,2,3,5), (5,3,2,1), (4,2,1), (1,2,4)]:
        r = test_barrel(L, K, steps)
        if r and r[0] < best[0]:
            best = (r[0], steps)
    print(f"  L={L:2d}, K={K}: best barrel = {best[0]} swaps via steps={best[1]}")

print("\n=== 2. PRUNED BUTTERFLY / OMEGA NETWORK (ALL 24 STAGE ORDERS x 16 OFFSETS) ===")
def test_butterfly_general(L, K, stage_order, off, rev_shift=False):
    """N=16 Butterfly/Omega network on wires [off .. off+L-1] (mod 16 or clipped to 0..15).
    Wait: butterfly of size N=16 shifts x[i] at pos (off+i) to pos (off+i+k) mod 16!
    If off + L <= 16, ALL target positions off+i+k are in [off..off+L-1] as long as i < L-k!
    Wait: what if off + L > 16 (wrap mod 16)? Then wires wrap around mod 16, STILL only L physical wires!
    """
    N = 16
    # Standard Omega/Butterfly: stage j swaps (p, p^(1<<j)).
    # For a shift by +k mod 16:
    # Low-to-high (j=0,1,2,3): at stage j, element at p moves to p' where bit j of (p' - p) equals carry_j!
    # Specifically, if we use low-to-high (0,1,2,3), bit j of final pos = (bit j of init + bit j of k + carry_{j-1}).
    # What about high-to-low (3,2,1,0)? For a cyclic shift by +k mod 16, the Omega network (3,2,1,0) ALSO routes
    # EVERY cyclic shift without conflict! Let's compute exact switch settings for BOTH (0,1,2,3) and (3,2,1,0)!
    active = {(off + i) % N for i in range(L)}
    # Check if every swap (p, p^d) with at least one endpoint in `active` has BOTH endpoints in `active`?
    # NO! Only if a NON-NONE element ever wants to leave `active`!
    st = {}
    for k in range(K + 1):
        arr = [None] * N
        for i in range(L - k):
            arr[(off + i) % N] = i
        st[k] = arr
    # Determine switch setting per stage:
    # For order (0,1,2,3): at stage j, element with original pos x0=(off+i)%N has target y0=(off+i+k)%N.
    # Its current bits 0..j-1 match y0; bits j..3 match x0. So it wants bit j to become bit j of y0!
    # Therefore switch (p, p^d) swaps iff bit j of current pos != bit j of target pos!
    swaps = 0
    ok = True
    for j in stage_order:
        d = 1 << j
        for p in range(N):
            if p & d: continue
            q = p | d
            need_swap_any = False
            for k in range(K + 1):
                a, b = st[k][p], st[k][q]
                if a is None and b is None: continue
                # Determine if a wants bit j flipped, or b wants bit j flipped
                sw_a = None
                if a is not None:
                    tgt_a = (off + a + k) % N
                    sw_a = ((p >> j) & 1) != ((tgt_a >> j) & 1)
                sw_b = None
                if b is not None:
                    tgt_b = (off + b + k) % N
                    sw_b = ((q >> j) & 1) != ((tgt_b >> j) & 1)
                if sw_a is not None and sw_b is not None and sw_a != sw_b:
                    ok = False; break
                sw = sw_a if sw_a is not None else sw_b
                if sw:
                    if p not in active or q not in active:
                        ok = False; break
                    need_swap_any = True
                    st[k][p], st[k][q] = st[k][q], st[k][p]
            if not ok: break
            if need_swap_any: swaps += 1
        if not ok: break
    if not ok: return None
    for k in range(K + 1):
        for i in range(L - k):
            if st[k][(off + i + k) % N] != i:
                return None
    return swaps

for L, K in [(11, 9), (10, 9), (11, 8), (11, 7), (10, 7)]:
    best = (999, None, None)
    for order in itertools.permutations([0, 1, 2, 3]):
        for off in range(16):
            r = test_butterfly_general(L, K, order, off)
            if r is not None and r < best[0]:
                best = (r, order, off)
    print(f"  L={L:2d}, K={K}: best N=16 butterfly = {best[0]} swaps (order={best[1]}, off={best[2]})")
