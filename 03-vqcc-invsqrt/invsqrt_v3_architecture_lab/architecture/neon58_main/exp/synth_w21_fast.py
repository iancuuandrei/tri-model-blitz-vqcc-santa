# SPDX-License-Identifier: Apache-2.0
"""Find the lowest-Toffoli exact reversible circuit for w21(v0..6, w20) using 3 clean ancillas.

Tests:
1. Exact circuits for each quadrant Q00, Q01, Q10, Q11 and octant O000..O111.
2. Pairwise differences Q_i ^ Q_j (putting best quadrant as unselected base!).
3. Half-split H0 (v6=0), H1 (v6=1), and H0^H1.
4. Direct linear-in-w20 decomposition f0(v) ^ (f1(v) & w20).
5. Global circuit for w21 using structured hidden ANDs + symplectic rank minimization.
"""
import sys, itertools, time, random
import numpy as np
sys.path.insert(0, str(__file__.rsplit("exp", 1)[0]))
from exp.synth_w21 import get_expanded_prefix, truth_table, bitvecs, gf2_quad_check, minimize_symp_rank

v, u, R, S = get_expanded_prefix()
vbits = [(v >> i) & 1 for i in range(7)]
pts, y = truth_table(vbits + [S[11]], S[12])
# Map (v, w20) -> y
tab = {(int(z) & 127, (int(z) >> 7) & 1): int(yi) for z, yi in zip(pts, y)}

def eval_aff(ones, ws, mask):
    res = ones if (mask & 1) else 0
    mm = mask >> 1
    while mm:
        lsb = mm & -mm
        res ^= ws[lsb.bit_length() - 1]
        mm ^= lsb
    return res

def find_best_hidden_quad(name, sub_pts, sub_y, n, max_hidden=2, trials=1500, seed=1):
    """Find best (h_count, quad_rank, gates, sol) for partial function on n bits."""
    ones, xs, yt = bitvecs(sub_pts, sub_y, n)
    ok, sol, nn = gf2_quad_check(ones, xs, yt)
    if ok:
        rk, bsol, dd, pairs = minimize_symp_rank(sol, max_null_enum=12)
        return (rk, 0, rk, [], bsol, dd, pairs)
    if max_hidden == 0:
        return None
    rng = random.Random(seed)
    best = None
    # Try 1 hidden AND: all pairs of weight <= 3 affine forms + random
    seen_g = set()
    cands = []
    # Exhaustive weight <= 2 (and const)
    affs = []
    for m in range(2, 1 << (n + 1)):
        if (m >> 1).bit_count() <= 2:
            affs.append((m, eval_aff(ones, xs, m)))
    for i in range(len(affs)):
        ma, va = affs[i]
        for j in range(i + 1, len(affs)):
            mb, vb = affs[j]
            if (ma & ~1) == (mb & ~1): continue
            g = va & vb
            if g and g != ones and g not in seen_g:
                seen_g.add(g); cands.append((ma, mb, g))
    for _ in range(trials):
        ma = rng.randrange(2, 1 << (n + 1))
        mb = rng.randrange(2, 1 << (n + 1))
        if (ma & ~1) == (mb & ~1): continue
        g = eval_aff(ones, xs, ma) & eval_aff(ones, xs, mb)
        if g and g != ones and g not in seen_g:
            seen_g.add(g); cands.append((ma, mb, g))

    # Build base basis once for fast filtering
    d = len(xs)
    base = {}
    def ins(b, w):
        while w:
            p = w.bit_length() - 1
            if p not in b: b[p] = w; return True
            w ^= b[p]
        return False
    ins(base, ones)
    for w in xs: ins(base, w)
    for i in range(d):
        for j in range(i + 1, d):
            ins(base, xs[i] & xs[j])
    base_z = yt
    for p in sorted(base.keys(), reverse=True):
        if (base_z >> p) & 1: base_z ^= base[p]

    for ma, mb, g in cands:
        extra = {}
        for col in [g] + [g & w for w in xs]:
            w = col
            while w:
                p = w.bit_length() - 1
                if p in base: w ^= base[p]
                elif p in extra: w ^= extra[p]
                else: extra[p] = w; break
        z = base_z
        while z:
            p = z.bit_length() - 1
            if p in base: z ^= base[p]
            elif p in extra: z ^= extra[p]
            else: break
        if z == 0:
            ok1, sol1, _ = gf2_quad_check(ones, xs + [g], yt)
            assert ok1
            rk1, bsol1, dd1, pairs1 = minimize_symp_rank(sol1, max_null_enum=11)
            tot = 1 + rk1
            if best is None or tot < best[0]:
                best = (tot, 1, rk1, [(ma, mb)], bsol1, dd1, pairs1)
                if tot <= 2:
                    return best
    if best is not None or max_hidden < 2:
        return best

    # Try 2 hidden ANDs! (Sample pairs of candidate gates, including chained!)
    # Pick top 80 diverse gates (or small-support gates) as g1
    g1_pool = cands[:120]
    rng.shuffle(cands)
    g1_pool += cands[:60]
    for ma1, mb1, g1 in g1_pool[:80]:
        ws1 = xs + [g1]
        # Build basis for ws1
        b1 = dict(base)
        for col in [g1] + [g1 & w for w in xs]:
            ins(b1, col)
        z1 = yt
        for p in sorted(b1.keys(), reverse=True):
            if (z1 >> p) & 1: z1 ^= b1[p]
        if z1 == 0:
            continue
        # Test 250 random (including chained on g1) gates g2
        for _ in range(250):
            ma2 = rng.randrange(2, 1 << (n + 2))
            mb2 = rng.randrange(2, 1 << (n + 2))
            if (ma2 & ~1) == (mb2 & ~1): continue
            g2 = eval_aff(ones, ws1, ma2) & eval_aff(ones, ws1, mb2)
            if not g2 or g2 == ones: continue
            extra = {}
            for col in [g2] + [g2 & w for w in ws1]:
                w = col
                while w:
                    p = w.bit_length() - 1
                    if p in b1: w ^= b1[p]
                    elif p in extra: w ^= extra[p]
                    else: extra[p] = w; break
            z = z1
            while z:
                p = z.bit_length() - 1
                if p in b1: z ^= b1[p]
                elif p in extra: z ^= extra[p]
                else: break
            if z == 0:
                ok2, sol2, _ = gf2_quad_check(ones, ws1 + [g2], yt)
                assert ok2
                rk2, bsol2, dd2, pairs2 = minimize_symp_rank(sol2, max_null_enum=10)
                tot = 2 + rk2
                if best is None or tot < best[0]:
                    best = (tot, 2, rk2, [(ma1, mb1), (ma2, mb2)], bsol2, dd2, pairs2)
                    if tot <= 3:
                        return best
    return best

print("=== Quadrants (v0..4, w20) -> 6 vars ===")
quad_data = {}
for q in range(4):
    spts, sy = [], []
    for (vi, a), val in sorted(tab.items()):
        if (vi >> 5) == q:
            spts.append((vi & 31) | (a << 5)); sy.append(val)
    quad_data[q] = (np.array(spts), np.array(sy))
    res = find_best_hidden_quad(f"Q{q:02b}", quad_data[q][0], quad_data[q][1], 6, max_hidden=2, trials=1200)
    if res:
        print(f"  Q{q:02b} (care={len(spts)}): total={res[0]} T (hidden={res[1]}, rank={res[2]})")
    else:
        print(f"  Q{q:02b} (care={len(spts)}): >2 hidden ANDs needed")

print("\n=== Half H1 (v6=1, v0..5, w20 -> 7 vars) ===")
spts, sy = [], []
for (vi, a), val in sorted(tab.items()):
    if (vi >> 6) == 1:
        spts.append((vi & 63) | (a << 6)); sy.append(val)
res_h1 = find_best_hidden_quad("H1", np.array(spts), np.array(sy), 7, max_hidden=2, trials=2000)
print(f"  H1 (care={len(spts)}): " + (f"total={res_h1[0]} T (hidden={res_h1[1]}, rank={res_h1[2]})" if res_h1 else "None"))

print("\n=== Base-subtracted quadrants (subtract Q10 polynomial from ALL quadrants!) ===")
# Find exact Q10 polynomial (rank 1 quadratic!)
res10 = find_best_hidden_quad("Q10", quad_data[2][0], quad_data[2][1], 6, max_hidden=0)
assert res10 and res10[0] == 1
# Evaluate Q10's quadratic polynomial on ALL (v0..4, w20)!
_, _, _, _, bsol10, dd10, pairs10 = res10
def eval_quad_poly(bsol, dd, pairs, z):
    out = bsol & 1
    for i in range(dd):
        if (bsol >> (1 + i)) & 1:
            out ^= (z >> i) & 1
    for idx, (i, j) in enumerate(pairs):
        if (bsol >> (1 + dd + idx)) & 1:
            out ^= ((z >> i) & 1) & ((z >> j) & 1)
    return out

for q in range(4):
    spts, sy = quad_data[q]
    dy = np.array([int(sy[i]) ^ eval_quad_poly(bsol10, dd10, pairs10, int(spts[i])) for i in range(len(spts))], dtype=np.int64)
    if not np.any(dy):
        print(f"  Q{q:02b} ^ Q10_poly: IDENTICALLY ZERO!")
        continue
    res = find_best_hidden_quad(f"Q{q:02b}^Q10", spts, dy, 6, max_hidden=2, trials=1200)
    print(f"  Q{q:02b} ^ Q10_poly (care={len(spts)}): " + (f"total={res[0]} T (hidden={res[1]}, rank={res[2]})" if res else "None"))

print("\n=== Also test ALL 8 octants with Q10_poly subtracted ===")
for o in range(8):
    spts, sy = [], []
    for (vi, a), val in sorted(tab.items()):
        if (vi >> 4) == o:
            z6 = (vi & 31) | (a << 5)
            z5 = (vi & 15) | (a << 4)
            spts.append(z5)
            sy.append(val ^ eval_quad_poly(bsol10, dd10, pairs10, z6))
    spts, sy = np.array(spts), np.array(sy)
    if not np.any(sy):
        print(f"  O{o:03b} ^ Q10_poly: ZERO")
        continue
    res = find_best_hidden_quad(f"O{o:03b}^Q10", spts, sy, 5, max_hidden=1, trials=600)
    print(f"  O{o:03b} ^ Q10_poly (care={len(spts)}): " + (f"total={res[0]} T (hidden={res[1]}, rank={res[2]})" if res else "None"))
