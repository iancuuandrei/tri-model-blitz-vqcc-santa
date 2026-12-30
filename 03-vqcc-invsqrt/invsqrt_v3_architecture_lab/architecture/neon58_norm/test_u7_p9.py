"""Test our breakthrough U7_P9 = [f0, f1, f2, f3, f0&f1&f2, f0&f2, f1&f2] (3.00 T build, P9 at TOP instead of P3!)
AND check ALL 10 3-AND U7 bases + U6_3 / U6_5 / U6_7 / U5 for exact witness-pair coverage AND minimum total cost!
"""
import time
import numpy as np
from pysat.solvers import Solver
from pysat.card import CardEnc, EncType

t0 = time.time()

def mask_of(fn):
    return sum((fn(k) & 1) << k for k in range(10))

f0 = mask_of(lambda k: k & 1)
f1 = mask_of(lambda k: (k >> 1) & 1)
f2 = mask_of(lambda k: (k >> 2) & 1)
f3 = mask_of(lambda k: (k >> 3) & 1)
P10 = {j: mask_of(lambda k, j=j: int(k >= j)) for j in range(1, 10)}
one_10 = 0x3FF

U7_std = [f0, f1, f2, f3, f0 & f1, f0 & f2, f1 & f2]
U7_P9  = [f0, f1, f2, f3, f0 & f1 & f2, f0 & f2, f1 & f2]
# Wait: what about U7_P7 (missing P7: P2,3,4,5,6,8,9)?
# Check span(1, P1, U7_P9):
def gf2_basis(rows):
    b = {}
    for r in rows:
        x = r
        while x:
            p = x.bit_length() - 1
            if p not in b: b[p] = x; break
            x ^= b[p]
    return b

def in_span(b, x):
    while x:
        p = x.bit_length() - 1
        if p not in b: return False
        x ^= b[p]
    return True

for name, U in [("U7_std", U7_std), ("U7_P9", U7_P9)]:
    bas = gf2_basis([one_10, P10[1]] + U)
    ps = [j for j in range(1, 10) if in_span(bas, P10[j])]
    # find missing odd P and which odd P is XORed with it
    print(f"{name}: dim={len(bas)}, exact P_j in span = {ps}")
    for a in range(2, 10):
        for b in range(a+1, 10):
            if a not in ps and b not in ps and in_span(bas, P10[a] ^ P10[b]):
                print(f"  coupled pair: P{a} ^ P{b}")

# Check dual checks of U7_P9
def dual_checks(basis_masks):
    rows = [(m >> 1) for m in basis_masks]
    pivs = {}
    for w in rows:
        while w:
            p = w.bit_length() - 1
            if p not in pivs: pivs[p] = w; break
            w ^= pivs[p]
    for p in sorted(pivs):
        for q in pivs:
            if q != p and (pivs[q] >> p) & 1: pivs[q] ^= pivs[p]
    free = [c for c in range(9) if c not in pivs]
    checks = []
    for fc in free:
        v = (1 << fc)
        for p, w in pivs.items():
            if (w >> fc) & 1: v |= (1 << p)
        checks.append([k + 1 for k in range(9) if (v >> k) & 1])
    return len(pivs), checks

# Check which switches of fusion36's routes ALREADY lie in U7_P9!
# fusion36 routes:
fus_U = U7_std
fus_r0 = [
    (0, 7, [0]), (2, 5, [0]), (4, 3, [0]), (6, 1, [0]), (8, 9, [0, 5]),
    (0, 4, [2]), (0, 8, [0, 1, 2, 3, 4, 5]), (0, 10, [0, 1, 4, 5]),
    (2, 6, [0, 1, 2]), (2, 8, [1]), (2, 10, [2, 3, 4, 6]), (4, 6, [1]),
    (1, 3, [0, 1]), (5, 7, [0, 1]), (1, 5, [0, 1, 2]), (1, 9, [1, 2, 3, 6]), (3, 7, [0, 2]),
]
fus_r1 = [
    (7, 3, [2, 4]), (9, 1, [1, 2, 3, 6]), (9, 5, [0, 1, 2, 4]), (5, 3, [0, 1]), (9, 7, [1]),
    (4, 0, [1, 2]), (6, 2, [2]), (4, 2, [1]), (8, 0, [1, 2, 3, 6]), (8, 6, [0, 1]),
    (10, 0, [0, 1, 5, 6]), (10, 2, [0, 2, 3]),
    (2, 1, [0, 5]), (4, 5, [0, 6]), (6, 9, [0]), (8, 7, [0]), (10, 3, [0]),
]

def to_mask(inds, U):
    m = 0
    for j in inds: m ^= U[j]
    return m

bas_p9 = gf2_basis(U7_P9)
print("\nCheck fusion36 switches in U7_P9:")
for rname, rt in [("fus_r0", fus_r0), ("fus_r1", fus_r1)]:
    bad = []
    for i, (a, b, inds) in enumerate(rt):
        m = to_mask(inds, fus_U)
        if not in_span(bas_p9, m):
            bad.append((i, a, b, f"{m:010b}"))
    print(f"  {rname}: {len(bad)} switches outside U7_P9: {bad}")

# NOW check ALL 17-switch routes in U7_P9 for fusion36_m2 AND rev_all AND fus_r1_m2!
# Wait: for fus_r0, ONLY L=6 even switches (indices 6,7,10) failed! L=5 odd switches ALL passed!
# And for fus_r1, ONLY L=5 odd switches (indices 0,2) failed! L=6 even switches + mod2 ALL passed!
# OH!! WAIT A SECOND!! CHECK IF WE CAN KEEP ALL OF fus_r1's L=6 + mod2 AND JUST RE-SOLVE L=5 IN U7_P9,
# AND KEEP ALL OF fus_r0's mod2 + L=5 AND JUST RE-SOLVE L=6 IN U7_P9!!
_, chks_p9 = dual_checks(U7_P9)
from scan_mod2_u5_u6 import solve_sub

# Check fus_r0 mod2 = [(0,7),(2,5),(4,3),(6,1),(8,9)] with (8,9) mask [0,5]=f0^(f0&f2) (which IS in U7_P9!)
m2_r0 = [(0,7,f0),(2,5,f0),(4,3,f0),(6,1,f0),(8,9,f0^(f0&f2))]
r6_0 = {}
for k in range(1, 10):
    st = list(range(11 - k)) + [None] * k
    for a, b, m in m2_r0:
        if (m >> k) & 1: st[a], st[b] = st[b], st[a]
    r6_0[k] = [(p // 2, (v + k) // 2) for p, v in enumerate(st) if v is not None and p % 2 == 0]
s6_p9 = solve_sub(6, r6_0, 3, 7, chks_p9, max_sols=15, max_conf=15000)
print(f"\nU7_P9 L=6 for fus_r0 mod2: found {len(s6_p9)} solutions!")

# Check fus_r1 mod2 (applied at END of forward = START of reverse!):
# In fus_r1: forward order is L=5 (0..4), L=6 (5..11), mod2 (12..16)!
# Let's compute what L=5 must map to BEFORE mod2!
m2_r1 = [(2,1,f0^(f0&f2)), (4,5,f0^(f1&f2)), (6,9,f0), (8,7,f0), (10,3,f0)]
r5_1 = {}
for k in range(1, 10):
    # Target after mod2 is [None]*k + list(range(11-k)); invert mod2 to get target after L=5, L=6!
    tgt = [None]*k + list(range(11 - k))
    for a, b, m in reversed(m2_r1):
        if (m >> k) & 1: tgt[a], tgt[b] = tgt[b], tgt[a]
    # Input at start is list(range(11-k)) + [None]*k; odd positions are 1,3,5,7,9
    pos_tgt = {v: p for p, v in enumerate(tgt) if v is not None}
    r5_1[k] = [(p // 2, pos_tgt[p] // 2) for p in range(1, 11 - k, 2)]
    for p in range(1, 11 - k, 2):
        assert pos_tgt[p] % 2 == 1, f"Parity err k={k} p={p}"
s5_p9 = solve_sub(5, r5_1, 3, 5, chks_p9, max_sols=15, max_conf=15000)
print(f"U7_P9 L=5 for fus_r1 mod2: found {len(s5_p9)} solutions!")

# WAIT: ALSO CHECK L=5 for fus_r0 and L=6 for fus_r1 in U7_P9!
# AND check rev_all (which ALREADY has U5 <= U7_P9!)
print(f"Done in {time.time()-t0:.2f}s")
