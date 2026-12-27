"""3-second search: Can we shift L=11 (or L=10) wires by k in 0..9 (or 0..10) in <= 14 CSWAPs per lane?!
Tests:
  1. All offsets off in 0..15 for LSB-first & MSB-first butterfly networks!
  2. Splitting k = 8*k3 + (k mod 8) with k mod 8 butterfly (14 swaps!) vs merging k3!
  3. Checking how many wires are actually nonzero in each stage of NORM (for x in 1..3,133,452:
     remember x < 3*2^20 -> for k=0, (x21, x20) != (1, 1), and for k=10, x in 1..3)!
"""
from itertools import permutations

def test_offset_butterflies(L, K):
    best = (999, None)
    for off in range(16):
        for order in permutations([0, 1, 2, 3]):
            # Test butterfly where stage j swaps (p, p+d) if ((p+off)&d)==0 and p+d < L
            # Wait: for general order, a Benes/barrel butterfly shifts by k in 0..K?
            # For standard LSB-first (0,1,2,3):
            if order != (0, 1, 2, 3): continue
            raw = []
            for j in order:
                d = 1 << j
                m = 1 << j
                for p in range(L):
                    q = p + d
                    if ((p + off) & d) == 0 and q < L:
                        # truth for shifting right by k on positions off..off+L-1 (in mod-16 butterfly!):
                        truth = 0
                        for k in range(K + 1):
                            # Check which pair (p+off, p+off+d) swaps at stage j for shift k!
                            # In LSB-first butterfly on 0..15: shifting x -> x + k mod 16:
                            # At stage j, element starting at a is at (a + (k & (m-1))) mod 16?
                            # Wait: bit j of (a + k) differs from bit j of (a + (k & (m-1))) iff
                            # ((k>>j)&1) ^ carry_from_low_j_bits(a, k)!
                            # carry_from_low_j_bits(a, k) = 1 iff ((a % m) + (k % m)) >= m!
                            # Since current position before stage j is r = (a + k%m), we have r%m = (a%m + k%m)%m,
                            # so carry == 1 iff (r % m) < (k % m)!!
                            # That holds for r = p + off!!
                            r = p + off
                            bit = ((k >> j) & 1) ^ int((r % m) < (k % m))
                            truth |= (bit << k)
                        raw.append([j, p, q, truth, False])
            # Verify!
            ok = True
            for k in range(K + 1):
                st = list(range(L - k)) + [None] * k
                for op in raw:
                    if (op[3] >> k) & 1:
                        a, b = op[1], op[2]
                        if st[a] is not None or st[b] is not None:
                            op[4] = True
                        st[a], st[b] = st[b], st[a]
                if st != [None] * k + list(range(L - k)):
                    ok = False; break
            if ok:
                live = [op for op in raw if op[4]]
                if len(live) < best[0]:
                    best = (len(live), off, [(o[0], o[1], o[2]) for o in live])
    print(f"L={L} K={K} LSB-first offset butterfly best: {best[0]} swaps at off={best[1]}")

for L in (9, 10, 11):
    for K in (7, 8, 9, 10):
        test_offset_butterflies(L, K)

# ALSO test: What if we do `d = 8` FIRST (`(0,8),(1,9),(2,10)` if K>=8), THEN LSB-first butterfly on remaining shift `k & 7`?!
# Wait: for k=9 (rem=1), data is at 8,9 -> needs to reach 9,10!
# Check ALL offsets on MSB-first (3,2,1,0) butterfly for shifting `a -> a + k`!
def test_msb_first(L, K):
    best = (999, None)
    for off in range(16):
        raw = []
        # MSB-first (j = 3, 2, 1, 0):
        # For shift by k: start at `a` (shifted index `a+off`), target is `a+off+k`.
        # Wait: in MSB-first butterfly, you can ONLY route a shift `x -> x + k mod 16`
        # if no two paths collide at an intermediate wire!
        # Let's check for each k in 0..K if bit-fixing MSB-first (`3,2,1,0`) is collision-free!
        # At stage j, current pos has top bits from target (a+off+k) for bits > j, and source bits <= j!
        ok_all = True
        pair_truth = {}
        for k in range(K + 1):
            # Track where each live element i in 0..L-1-k is!
            pos = {i: i + off for i in range(L - k)}
            for j in (3, 2, 1, 0):
                d = 1 << j
                # Desired bit j is bit j of (i + off + k)!
                # Check if for every pair (r, r^d), both occupants (if any) agree on whether to swap!
                swaps = {}
                for i, r in pos.items():
                    want = ((i + off + k) >> j) & 1
                    cur = (r >> j) & 1
                    need = want ^ cur
                    base = r & ~d
                    if base in swaps and swaps[base] != need:
                        ok_all = False; break
                    swaps[base] = need
                if not ok_all: break
                # Apply swaps and check bounds [off, off+L-1]!
                for base, sw in swaps.items():
                    if sw:
                        p0, p1 = base - off, (base | d) - off
                        if not (0 <= p0 < L and 0 <= p1 < L):
                            ok_all = False; break
                        pair_truth[(j, p0, p1)] = pair_truth.get((j, p0, p1), 0) | (1 << k)
                if not ok_all: break
                for i in list(pos.keys()):
                    r = pos[i]
                    if swaps.get(r & ~d, 0):
                        pos[i] = r ^ d
            if not ok_all: break
            if any(pos[i] != i + off + k for i in range(L - k)):
                ok_all = False; break
        if ok_all and len(pair_truth) < best[0]:
            best = (len(pair_truth), off)
    print(f"L={L} K={K} MSB-first offset butterfly best: {best[0]} swaps at off={best[1]}")

print()
for L in (9, 10, 11):
    for K in (7, 8, 9, 10):
        test_msb_first(L, K)
