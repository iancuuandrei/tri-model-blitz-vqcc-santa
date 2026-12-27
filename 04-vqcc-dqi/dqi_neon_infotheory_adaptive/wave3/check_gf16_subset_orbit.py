# SPDX-License-Identifier: Apache-2.0
"""Check exact orbit_dim of Qu(a + p*b) for subsets S c GF(16) of sizes m = 3..16,
and check polarized GF(4) R=2 / GF(8) R=4 / GF(16) R=5 savings on xform3 at m = 3, 5, 7, 9..15!
"""
import itertools, random

CROSS_GF16_5 = (
    (15, 11, 11, 15, 13),
    (3, 3, 9, 10, 3),
    (1, 13, 12, 12, 11),
    (5, 5, 2, 7, 2),
    (8, 6, 14, 14, 7),
)

def mul16(a, b):
    r = 0
    for i in range(4):
        if (b >> i) & 1:
            r ^= a << i
    for i in range(6, 3, -1):
        if (r >> i) & 1:
            r ^= 0x13 << (i - 4)
    return r

Qu = [0] * 16
for u in range(16):
    v = 0
    for av, bv, cv, dv, wv in CROSS_GF16_5:
        if ((av & u).bit_count() & 1) and ((cv & u).bit_count() & 1):
            v ^= wv
    Qu[u] = v

pairs8 = [(i, j) for i in range(8) for j in range(i + 1, 8)]
q8_by_p = []
for p in range(16):
    fn = lambda x, p=p: Qu[(x & 15) ^ mul16(p, x >> 4)]
    f1 = [fn(1 << i) for i in range(8)]
    qvecs = [0] * 4
    for idx, (i, j) in enumerate(pairs8):
        diff = f1[i] ^ f1[j] ^ fn((1 << i) | (1 << j))
        for k in range(4):
            if (diff >> k) & 1:
                qvecs[k] |= 1 << idx
    q8_by_p.append(qvecs)

def rank_gf2(vecs):
    bas = []
    for v in vecs:
        x = v
        for b in bas:
            if x.bit_length() == b.bit_length():
                x ^= b
        if x:
            bas.append(x)
            bas.sort(reverse=True)
    return len(bas)

# Check default order [1..15, 0]
default_p = list(range(1, 16)) + [0]
print("=== Default order [1..15, 0] orbit_dim(S[:m]) ===")
for m in (3, 5, 7, 8, 9, 11, 13, 15, 16):
    d = rank_gf2([v for p in default_p[:m] for v in q8_by_p[p]])
    cost_pol = 95 * m + 15 * d
    cost_std = 126 * m
    print(f"  m={m:2d}: dim={d:2d}, xform3_pol={cost_pol:4d} vs std={cost_std:4d} (delta={cost_pol-cost_std:+4d})")

# Check ALL subsets S of size m = 3, 4, 5, 6, 7, 8 (containing 0 without loss? No, test affine subsets too!)
print("\n=== Minimum orbit_dim over ALL subsets S c GF(16) ===")
for m in (3, 4, 5, 6, 7, 8, 9):
    best_d = 99
    best_S = None
    if m <= 6:
        for S in itertools.combinations(range(16), m):
            d = rank_gf2([v for p in S for v in q8_by_p[p]])
            if d < best_d:
                best_d, best_S = d, S
    else:
        # Check all 3-dim affine subspaces + random subsets
        # First check all 3-dim subspaces (8 pts) and their 7-pt subsets
        rng = random.Random(42)
        cands = []
        # All 8-element affine 3-spaces (there are 30)
        for mask in range(1, 16):
            sub = [x for x in range(16) if (x & mask).bit_count() % 2 == 0]
            if len(sub) == 8:
                cands.append(sub)
                cands.append([x for x in range(16) if x not in sub])
        if m == 7:
            for sub in cands:
                for drop in range(8):
                    S = tuple(sub[:drop] + sub[drop+1:])
                    d = rank_gf2([v for p in S for v in q8_by_p[p]])
                    if d < best_d:
                        best_d, best_S = d, S
            for _ in range(10000):
                S = tuple(rng.sample(range(16), 7))
                d = rank_gf2([v for p in S for v in q8_by_p[p]])
                if d < best_d:
                    best_d, best_S = d, S
        elif m == 8:
            for sub in cands:
                d = rank_gf2([v for p in sub for v in q8_by_p[p]])
                if d < best_d:
                    best_d, best_S = d, tuple(sub)
            for _ in range(10000):
                S = tuple(rng.sample(range(16), 8))
                d = rank_gf2([v for p in S for v in q8_by_p[p]])
                if d < best_d:
                    best_d, best_S = d, S
        else:
            for _ in range(10000):
                S = tuple(rng.sample(range(16), m))
                d = rank_gf2([v for p in S for v in q8_by_p[p]])
                if d < best_d:
                    best_d, best_S = d, S
    cost_pol = 95 * m + 15 * best_d
    cost_std = 126 * m
    print(f"  m={m:2d}: min_dim={best_d:2d}, S={best_S}, pol={cost_pol:4d} vs std={cost_std:4d} (delta={cost_pol-cost_std:+4d})")
