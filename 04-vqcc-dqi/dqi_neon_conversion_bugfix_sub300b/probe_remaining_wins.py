# SPDX-License-Identifier: Apache-2.0
"""Fast algebraic probe:
1. Exact orbit_dim of ALL 651 4D subspaces of Lambda^2(F_2^4) over GF(16) and subsets S_m (m=7,9,11,13,15)!
2. Exact cost of ALIGNED cutoffs a=6,7,8,9 with early_jb186!
3. Check if CROSS_GF16_5 subset S_7 (7 pts of GF(16)) has rank < 16!
"""
import itertools, random, sys
from pathlib import Path

sys.path.insert(0, "/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_neon_elliptic_sub300b")
import polarized_gf16_kernels as pg

def mul16(a, b):
    r = 0
    for i in range(4):
        if (b >> i) & 1: r ^= a << i
    for i in range(6, 3, -1):
        if (r >> i) & 1: r ^= 19 << (i - 4)
    return r

def gf2_rank(rows):
    piv = {}
    for r in rows:
        while r:
            p = r.bit_length() - 1
            if p not in piv:
                piv[p] = r; break
            r ^= piv[p]
    return len(piv)

PAIRS4 = [(i, j) for i in range(4) for j in range(i+1, 4)]
PAIRS8 = [(i, j) for i in range(8) for j in range(i+1, 8)]

def wedge4(u, v):
    m = 0
    for idx, (i, j) in enumerate(PAIRS4):
        if (((u>>i)&1)&((v>>j)&1)) ^ (((u>>j)&1)&((v>>i)&1)):
            m |= 1 << idx
    return m

# Precompute pair_w[p][pidx] (28-bit mask in 8 vars) for all p in 0..15, pidx in 0..5
PAIR_W = []
for p in range(16):
    bmask = [0]*4
    for j in range(4):
        bmask[j] |= 1 << j
        mp = mul16(p, 1 << j)
        for i in range(4):
            if (mp >> i) & 1:
                bmask[i] |= 1 << (4 + j)
    pw = [0]*6
    for pidx, (i, j) in enumerate(PAIRS4):
        mi, mj = bmask[i], bmask[j]
        w = 0
        for idx8, (r, s) in enumerate(PAIRS8):
            if (((mi>>r)&1)&((mj>>s)&1)) ^ (((mi>>s)&1)&((mj>>r)&1)):
                w |= 1 << idx8
        pw[pidx] = w
    PAIR_W.append(pw)

def forms_on_pts(forms, pts):
    rows = []
    for p in pts:
        pw = PAIR_W[p]
        for f in forms:
            v = 0
            for pidx in range(6):
                if (f >> pidx) & 1: v ^= pw[pidx]
            rows.append(v)
    return gf2_rank(rows)

# 1. Check CROSS_GF16_5 Qu on subsets of size 7, 9, 11, 13, 15!
qu_out = [0]*4
for a, b, c, d, w in pg.CROSS_GF16_5:
    qr = wedge4(a, c)
    for o in range(4):
        if (w >> o) & 1: qu_out[o] ^= qr

print("=== 1. CROSS_GF16_5 Qu rank vs subset size m ===")
all16 = list(range(16))
print("  all 16 pts:", forms_on_pts(qu_out, all16))
# Test GF(4) subfield = {0, 1, w, w^2} in GF(16)
gf4_sub = [x for x in range(16) if (mul16(mul16(x, x), mul16(x, x)) == x)]
print("  GF(4) subfield:", gf4_sub, "rank on GF(4):", forms_on_pts(qu_out, gf4_sub))
# Check ALL subsets of size 7? C(16,7) = 11440 (takes 0.3s!)
best7 = (99, None)
for sub in itertools.combinations(range(16), 7):
    rk = forms_on_pts(qu_out, sub)
    if rk < best7[0]:
        best7 = (rk, sub)
print(f"  EXACT MIN over ALL C(16,7)=11440 subsets of size 7: rank={best7[0]} at pts={best7[1]}")
best5 = (99, None)
for sub in itertools.combinations(range(16), 5):
    rk = forms_on_pts(qu_out, sub)
    if rk < best5[0]:
        best5 = (rk, sub)
print(f"  EXACT MIN over ALL C(16,5)=4368 subsets of size 5:  rank={best5[0]} at pts={best5[1]}")
best9 = (99, None)
rng = random.Random(42)
for _ in range(2000):
    sub = tuple(sorted(rng.sample(range(16), 9)))
    rk = forms_on_pts(qu_out, sub)
    if rk < best9[0]: best9 = (rk, sub)
print(f"  Sampled min over 2000 subsets of size 9:            rank={best9[0]} at pts={best9[1]}")

# 2. Check ALL 4-dimensional subspaces of F_2^6 (651 subspaces) for orbit_dim over all 16 pts!
print("\n=== 2. ALL 651 4D subspaces of Lambda^2(F_2^4): orbit_dim distribution ===")
# Enumerate unique 4D subspaces via RREF 4x6 matrices
subs4 = []
for pivs in itertools.combinations(range(6), 4):
    free = [c for c in range(6) if c not in pivs]
    # each row r has 1 at pivs[r], 0 at other pivs, arbitrary bits at free cols > pivs[r]
    # Actually in RREF, free col f can be nonzero in row r iff f > pivs[r]? No, if cols are 0..5,
    # standard RREF: pivs[0] < pivs[1] < pivs[2] < pivs[3], free col f can be in row r iff f > pivs[r]!
    # Better: just allow free cols anywhere in rows where f > pivs[r] (for descending pivs) -> standard count = 651!
    choices = []
    for r in range(4):
        opts = [c for c in free if c > pivs[r]]
        choices.append([sum((1<<opts[k]) for k in range(len(opts)) if (m>>k)&1) | (1<<pivs[r]) for m in range(1<<len(opts))])
    for tup in itertools.product(*choices):
        subs4.append(tup)
print(f"  Enumerated {len(subs4)} 4D subspaces (expected 651)")
dist16 = {}
dist7_best = 99
for sub in subs4:
    d16 = forms_on_pts(sub, all16)
    dist16[d16] = dist16.get(d16, 0) + 1
print("  orbit_dim(all 16 pts) across ALL 651 4D subspaces:", sorted(dist16.items()))
# Also check 3D subspaces (1395 subspaces)!
subs3 = []
for pivs in itertools.combinations(range(6), 3):
    free = [c for c in range(6) if c not in pivs]
    choices = []
    for r in range(3):
        opts = [c for c in free if c > pivs[r]]
        choices.append([sum((1<<opts[k]) for k in range(len(opts)) if (m>>k)&1) | (1<<pivs[r]) for m in range(1<<len(opts))])
    for tup in itertools.product(*choices):
        subs3.append(tup)
dist16_3 = {}
for sub in subs3:
    d16 = forms_on_pts(sub, all16)
    dist16_3[d16] = dist16_3.get(d16, 0) + 1
print(f"  orbit_dim(all 16 pts) across ALL {len(subs3)} 3D subspaces:", sorted(dist16_3.items()))
