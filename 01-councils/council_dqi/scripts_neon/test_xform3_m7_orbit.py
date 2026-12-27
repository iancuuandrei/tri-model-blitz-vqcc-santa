import itertools, random

# 1. Check u-orbit dimension of CROSS_GF16_5 over S c GF(16) of sizes m = 7, 9, 11, 13, 15!
# 2. Check tensor.py (5 x GF(4) + 3 x GF(16), 92*m!) u-orbit dimension over m = 15, 13, 11, 9, 7!

def mul16(a, b):
    r = 0
    for i in range(4):
        if (b >> i) & 1: r ^= a << i
    for i in range(6, 3, -1):
        if (r >> i) & 1: r ^= 0x13 << (i - 4)
    return r
def mul12(a, b):
    r = 0
    while b:
        if b & 1: r ^= a
        b >>= 1; a <<= 1
        if a & 0x1000: a ^= 0x1053
    return r
def dot(a, b): return (a & b).bit_count() & 1

CROSS_GF16_5 = (
    (15, 11, 11, 15, 13),
    (3, 3, 9, 10, 3),
    (1, 13, 12, 12, 11),
    (5, 5, 2, 7, 2),
    (8, 6, 14, 14, 7),
)

Qu = [0] * 16
for u in range(16):
    v = 0
    for a, b, c, d, w in CROSS_GF16_5:
        if dot(a, u) and dot(c, u): v ^= w
    Qu[u] = v

def gf2_rank(vecs):
    bas = []
    for v in vecs:
        x = v
        for b in bas:
            if x.bit_length() == b.bit_length(): x ^= b
        if x: bas.append(x); bas.sort(reverse=True)
    return len(bas)

# For each p in GF(16), compute the 4 alternating-form 28-bit vectors of Qu(a + p*b) on (a, b) in F_2^8!
forms_by_p = {}
for p in range(16):
    val1 = [Qu[(1 << i) if i < 4 else mul16(p, 1 << (i - 4))] for i in range(8)]
    bv = [0, 0, 0, 0]
    pidx = 0
    for i in range(8):
        ai = (1 << i) if i < 4 else 0
        bi = (1 << (i - 4)) if i >= 4 else 0
        for j in range(i + 1, 8):
            aj = (1 << j) if j < 4 else 0
            bj = (1 << (j - 4)) if j >= 4 else 0
            d = Qu[0] ^ val1[i] ^ val1[j] ^ Qu[(ai ^ aj) ^ mul16(p, bi ^ bj)]
            for k in range(4):
                if (d >> k) & 1: bv[k] |= (1 << pidx)
            pidx += 1
    forms_by_p[p] = [v for v in bv if v]

print("Full GF(16) (16 pts) u-orbit dim:", gf2_rank([v for p in range(16) for v in forms_by_p[p]]))
rng = random.Random(42)
for m in [3, 5, 7, 9, 11, 13, 15]:
    best = 99
    best_s = None
    # Check structured subsets (subspaces + cosets + random)
    # All 16 choose m if small, else 3000 samples + all affine subspaces!
    pts = list(range(16))
    trials = list(itertools.combinations(pts, m)) if m in (3, 15, 13) else [tuple(sorted(rng.sample(pts, m))) for _ in range(3000)]
    # Add GF(4)-coset unions for m=7, 9, 11
    w4 = next(x for x in range(2, 16) if (mul16(x, x) ^ x ^ 1) == 0)
    gf4 = [0, 1, w4, w4 ^ 1]
    for s in trials:
        rk = gf2_rank([v for p in s for v in forms_by_p[p]])
        if rk < best: best = rk; best_s = s
    # Compare 95*m + 15*best vs 126*m!
    pol_cost = 95 * m + 15 * best
    std_cost = 126 * m
    print(f"  m={m:2d}: min u-orbit={best:2d} (subset={best_s}) -> 95*m + 15*orb = {pol_cost:4d} vs 126*m = {std_cost:4d} (delta={pol_cost - std_cost:+4d} T!)")

# Also check if we include infinity (p=inf: Q(b) alone, which is ONLY 4 forms, already inside the span of p!=0? Check!)
val_inf = [Qu[(1 << (i - 4)) if i >= 4 else 0] for i in range(8)]
bv_inf = [0, 0, 0, 0]
pidx = 0
for i in range(8):
    bi = (1 << (i - 4)) if i >= 4 else 0
    for j in range(i + 1, 8):
        bj = (1 << (j - 4)) if j >= 4 else 0
        d = Qu[0] ^ val_inf[i] ^ val_inf[j] ^ Qu[bi ^ bj]
        for k in range(4):
            if (d >> k) & 1: bv_inf[k] |= (1 << pidx)
        pidx += 1
forms_inf = [v for v in bv_inf if v]
print("Rank with {0, inf}:", gf2_rank(forms_by_p[0] + forms_inf), "Rank with {0, 1, inf}:", gf2_rank(forms_by_p[0] + forms_by_p[1] + forms_inf))
# Check 7-point subsets including inf (6 finite + inf):
best7 = 99; best7_s = None
for s in [tuple(sorted(rng.sample(range(16), 6))) for _ in range(3000)]:
    rk = gf2_rank(forms_inf + [v for p in s for v in forms_by_p[p]])
    if rk < best7: best7 = rk; best7_s = s
print(f"  m=7 (6 finite + inf): min u-orbit={best7} -> 95*7 + 15*{best7} = {95*7 + 15*best7} vs 882 (delta={95*7 + 15*best7 - 882:+d} T)")
# Check ALL 4-dim? Wait: 3-dim F_2-subspaces (8 pts) minus 1 pt = 7 pts!
sub3 = []
for v1 in range(1, 16):
    for v2 in range(v1+1, 16):
        for v3 in range(v2+1, 16):
            S = {0, v1, v2, v3, v1^v2, v1^v3, v2^v3, v1^v2^v3}
            if len(S) == 8: sub3.append(tuple(sorted(S)))
sub3 = sorted(set(sub3))
best_sub3 = 99
for S in sub3:
    rk = gf2_rank([v for p in S for v in forms_by_p[p]])
    if rk < best_sub3: best_sub3 = rk; best_sub3_S = S
print(f"  All 3-dim F_2 subspaces (8 pts): min u-orbit={best_sub3} (S={best_sub3_S}) -> m=7 cost={95*7+15*best_sub3} vs 882 (delta={95*7+15*best_sub3-882:+d} T!)")
# Check ALL 7-point subsets of each 3-dim subspace AND + inf!
for S in sub3:
    for skip in S:
        s7 = [p for p in S if p != skip]
        rk = gf2_rank([v for p in s7 for v in forms_by_p[p]])
        if rk < best_sub3: best_sub3 = rk; best_sub3_S = tuple(s7)
print(f"  7-pt subsets of 3-dim subspaces: min u-orbit={best_sub3} (S={best_sub3_S}) -> m=7 cost={95*7+15*best_sub3} vs 882 (delta={95*7+15*best_sub3-882:+d} T!)")

# Check GF(4)-linear subspaces (4 pts = GF(4)):
rk_gf4 = gf2_rank([v for p in gf4 for v in forms_by_p[p]])
print(f"  GF(4) (4 pts): u-orbit={rk_gf4}, GF(4)+inf (5 pts): {gf2_rank(forms_inf + [v for p in gf4 for v in forms_by_p[p]])}")
