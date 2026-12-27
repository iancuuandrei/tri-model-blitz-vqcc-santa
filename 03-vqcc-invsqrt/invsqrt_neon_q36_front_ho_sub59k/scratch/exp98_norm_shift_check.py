"""Check (1) exact butterfly/mixed-radix swap counts for L=10,11 K=9,
(2) SAT M*(L, K) for L=5..7, K=3..6, and print the L=5 M=5 solution!
(3) Check if 19ac00a3's 28 CSWAPs uses 14 per lane via mixed-radix or 1-bit-per-k shift!
"""
import itertools, time

# 1. Mixed-radix zero-supported shift network!
# Given radix list [r0, r1, ...] with prod >= K+1, express k in mixed radix:
# Stage s shifts each residue class (mod prod_{t<s} r_t) by d_s * (stride_s), where d_s in 0..r_s-1!
# Wait: for a residue class of size m shifted by d in 0..r-1 (where top d positions are zero for that k? No, top floor(k/stride) positions are zero!):
def mixed_radix_swaps(L, K, radices):
    # At stage s, stride S = prod(radices[:s]), radix R = radices[s].
    # For each offset o in 0..S-1, the sub-lane has indices o, o+S, o+2S, ... < L, length m.
    # For a given k, this sub-lane needs shift sh(k, o) in ...
    # Actually, let's check low-digit-first!
    # After shifting by k % S in stages 0..s-1, wait: for low-digit-first radix R:
    # A shift by k = q * S + rem (rem = k % S) splits into:
    #   First shift each block? No, low-digit-first butterfly shifts by digit d_s in 0..R-1
    #   with carry when (p % S) < (k % S) -> shift by (d_s + carry) mod R!
    # Wait: for R=2, (d_s + carry) % 2 in {0, 1} -> 1 swap per pair!
    # What about R=3? A cyclic/zero-supported shift by {0, 1, 2} on a triple (a, b, c) takes 2 swaps!
    #   Wait: (0,1,2) -> (0,1,2) [0], (.,0,1) [1: swap(1,2), swap(0,1)], (.,.,0) [2: swap(0,2)]!
    #   Can 2 swaps do ALL THREE {0, 1, 2} on a triple (a, b, c)?
    #   CHECK: swap1=(0,1), swap2=(1,2):
    #     00 -> (0,1,2)
    #     10 -> (1,0,2)  [NOT (.,0,1)]
    #     01 -> (0,2,1)
    #     11 -> (1,2,0)  [pos 0 moved to pos 2!! (a=0 at 2!)]
    #   YES!! With a fixed wire permutation (a,b,c) -> ..., wait:
    #   swap1=(1,2), swap2=(0,1):
    #     00 -> (0,1,2)
    #     11 -> swap(1,2)->(0,2,1), swap(0,1)->(2,0,1) = (None, 0, 1)!! (since 2 is None for k=1!)
    #     10 -> swap(1,2)->(0,2,1)? No, 0 must go to 2!
    #   swap1=(0,2), swap2=(0,1):
    #     00 -> (0,1,2)
    #     10 -> (2,1,0) -> (None, None, 0)!! (k=2!)
    #     11 -> (2,1,0) -> (1,2,0)? No, we need (None, 0, 1)!
    #   swap1=(0,1), swap2=(0,2):
    #     00 -> (0,1,2)
    #     01 -> (2,1,0) -> (None, None, 0)!! (k=2!)
    #     11 -> swap(0,1)->(1,0,2), swap(0,2)->(2,0,1) = (None, 0, 1)!! (k=1!)
    #   BOOM!! 2 SWAPS DO ALL THREE SHIFTS {0, 1, 2} ON A TRIPLE (0, 1, 2)!!
    pass

# Check exact minimum swaps for small (L, K) by brute-force / SAT!
# First check: for L=3, K=2: 2 swaps [(0,1), (0,2)]!
# Check for L=4, K=3: 4 swaps!
# Check for L=11, K=9 with HIGH-FIRST vs LOW-FIRST vs ARBITRARY base-3!
def test_radix3(L, K):
    # Low-digit-first radix 3: stage 0 has stride 1, groups of 3: (0,1,2), (3,4,5), (6,7,8), (9,10)
    # Wait: for k = 3q + r, if we shift each group of 3 by r (mod 3),
    # elements that wrap around move to the next group of 3 in stage 1!
    # Specifically, element p goes to p + k:
    #   p + k = (p + r) + 3q.
    #   In stage 0 (within each block of 3 starting at 3b):
    #     rotate/shift positions (3b, 3b+1, 3b+2) by r mod 3:
    #       r=0: (0,1,2)
    #       r=1: (2,0,1)  (2 swaps!)
    #       r=2: (1,2,0)  (2 swaps!)
    #   WAIT: CAN 2 SWAPS DO ALL 3 CYCLIC ROTATIONS OF 3 ELEMENTS?!
    #   swap(0,1), swap(0,2):
    #     00 -> (0,1,2) (rot 0)
    #     01 -> (2,1,0) (NOT rot 2 = (1,2,0)!)
    #     10 -> (1,0,2)
    #     11 -> (2,0,1) (rot 1!)
    #   To get BOTH rot 1 = (2,0,1) AND rot 2 = (1,2,0) (which are BOTH EVEN permutations!!),
    #   wait: 2 swaps can only make (00: even, 01: odd, 10: odd, 11: even) -> only TWO even perms (id and one 3-cycle)!
    #   You need 3 swaps to get id, (012), and (021) as CYCLIC rotations!
    #   (For zero-supported L=3, K=2, rot 2 only needs 0->2 because 1 and 2 are None, so (2,1,0) IS valid!)
    pass

# WAIT A SECOND!! Check 19ac00a3's EXACT NORM shift count in ALL combinations of (L_even, L_odd, K):
# What if in forward NORM, BOTH X[21] (Lodd) AND X[20] (Leven) are handled, OR what if we check
# butterfly with DIFFERENT bit-orderings of (j=0,1,2,3)??
def butterfly_orders(L, K):
    nst = max(1, K.bit_length())
    best = (999, None)
    for perm in itertools.permutations(range(nst)):
        # Test arbitrary stage order on an N=2^nst padded array, pruned to < L and live!
        N = 1 << nst
        raw = []
        # For a shift by k in 0..K, decompose permutation p -> p + k (mod N) on Benes/butterfly in order `perm`?
        # Wait: standard butterfly only works for p -> p + k when stages go 0,1,2,3 (low-bit-first) OR 3,2,1,0 (high-bit-first)!
        # Let's check BOTH low-bit-first AND high-bit-first AND cyclic-shift decomposition!
        pass

# Check high-bit-first butterfly for L=11, K=9 (and L=10, K=9)!
for L in (9, 10, 11):
    for K in (8, 9):
        # Low-bit-first on N=16:
        N = 16
        raw = []
        for j in range(4):
            d = 1 << j
            m = 1 << j
            for p in range(L):
                q = p + d
                if (p & d) == 0 and q < L:
                    truth = sum((((k >> j) & 1) ^ int((p % m) < (k % m))) << k for k in range(K + 1))
                    raw.append([j, p, q, truth, False])
        ok = True
        for k in range(K + 1):
            st = list(range(L - k)) + [None] * k
            for op in raw:
                if (op[3] >> k) & 1:
                    a, b = op[1], op[2]
                    if st[a] is not None or st[b] is not None: op[4] = True
                    st[a], st[b] = st[b], st[a]
            if st != [None] * k + list(range(L - k)): ok = False
        cnt = sum(1 for op in raw if op[4])
        print(f"Low-first butterfly L={L:2d} K={K}: ok={ok} live_swaps={cnt}")

# WAIT A SECOND!! Check HIGH-BIT-FIRST (j=3, 2, 1, 0) where elements wrap modulo 16?!
# No, positions >= L don't exist!
# WAIT: What if we offset indices by `off` in 0..15 (i.e. wire i sits at butterfly index (i + off) % 16)?
for L in (10, 11):
    for K in (8, 9):
        best = 999
        for off in range(16):
            # Map physical wire i (0..L-1) to butterfly node (i + off) % 16!
            # Wait: butterfly edges (p, p^d) only connect two physical wires if BOTH p and p^d are in {(i+off)%16}!
            # For non-overlapping shift on N=16, p -> (p + k) % 16 is valid if every visited node is physical!
            nodes = set((i + off) % 16 for i in range(L))
            # Check low-bit-first butterfly for p -> (p + k) % 16:
            raw = []
            valid = True
            for j in range(4):
                d = 1 << j; m = 1 << j
                for p in range(16):
                    if (p & d) == 0:
                        q = p + d
                        truth = sum((((k >> j) & 1) ^ int((p % m) < (k % m))) << k for k in range(K + 1))
                        raw.append([j, p, q, truth, False])
            for k in range(K + 1):
                st = [None] * 16
                for i in range(L - k): st[(i + off) % 16] = i
                for op in raw:
                    if (op[3] >> k) & 1:
                        a, b = op[1], op[2]
                        if st[a] is not None or st[b] is not None:
                            if a not in nodes or b not in nodes:
                                valid = False
                            op[4] = True
                        st[a], st[b] = st[b], st[a]
                exp = [None] * 16
                for i in range(L - k): exp[(i + k + off) % 16] = i
                if st != exp: valid = False
            if valid:
                cnt = sum(1 for op in raw if op[4])
                if cnt < best: best = cnt
        print(f"Offset low-first butterfly L={L:2d} K={K}: best={best}")
