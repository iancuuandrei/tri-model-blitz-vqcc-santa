# SPDX-License-Identifier: Apache-2.0
"""Inspect ALL GF(16) R=6 formulas with rk(Qg) <= 2 or rk(Qu) <= 2:
Compute exact (mc(Qg), mc(Qu), orbit_dim(Qu), orbit_dim(Qg)) and find the GLOBAL BEST
for xform3 (m=5..15), xform2, K=1, and GF(2^24) M x N batches!
Also check GF(16) R=7 with mc(Qg) <= 1!
"""
import itertools, time

t0 = time.monotonic()

def mul16(a, b):
    r = 0
    for i in range(4):
        if (b >> i) & 1: r ^= a << i
    for i in range(6, 3, -1):
        if (r >> i) & 1: r ^= 19 << (i - 4)
    return r

def gf2_rank_int(rows):
    piv = {}
    for r in rows:
        while r:
            p = r.bit_length() - 1
            if p not in piv: piv[p] = r; break
            r ^= piv[p]
    return len(piv)

PAIRS4 = [(i, j) for i in range(4) for j in range(i+1, 4)]
PAIRS8 = [(i, j) for i in range(8) for j in range(i+1, 8)]

def wedge4(u, v):
    m = 0
    for idx, (i, j) in enumerate(PAIRS4):
        if (((u>>i)&1)&((v>>j)&1)) ^ (((u>>j)&1)&((v>>i)&1)): m |= 1 << idx
    return m

def pfaff4(m):
    return (((m>>0)&1)&((m>>5)&1)) ^ (((m>>1)&1)&((m>>4)&1)) ^ (((m>>2)&1)&((m>>3)&1))

SIMPLES4 = [m for m in range(1, 64) if pfaff4(m) == 0]

# Exact MC of a subspace of Lambda^2(GF(2)^4) given basis/list of forms (cached by canonical frozenset of span!)
_mc_cache = {}
def exact_mc4(forms):
    sp = {0}
    for f in forms:
        if f: sp = sp | {x ^ f for x in sp}
    key = frozenset(sp)
    if key in _mc_cache: return _mc_cache[key]
    nz = [x for x in sp if x]
    if not nz:
        _mc_cache[key] = 0; return 0
    rk = gf2_rank_int(nz)
    # Check k = rk..5: is nz contained in span of k simple 2-forms?
    if rk == 1:
        ans = 1 if pfaff4(nz[0]) == 0 else 2
        _mc_cache[key] = ans; return ans
    if rk == 2:
        # 3 nonzero elements in span!
        # Can be spanned by 2 simples iff >= 2 of the 3 nonzero elements are simple!
        n_simp = sum(1 for x in nz if pfaff4(x) == 0)
        ans = 2 if n_simp >= 2 else 3
        _mc_cache[key] = ans; return ans
    if rk == 3:
        # 7 nonzero elements in span; spanned by 3 simples iff simples inside span have rank 3!
        simps_in = [x for x in nz if pfaff4(x) == 0]
        if gf2_rank_int(simps_in) == 3:
            ans = 3
        else:
            ans = 4
        _mc_cache[key] = ans; return ans
    _mc_cache[key] = rk
    return rk

# Precompute exact orbit_dim of any set of forms over GF(16)
PAIR_ORBIT = [[0]*16 for _ in range(6)]
for p in range(16):
    bmask = [0]*4
    for j in range(4):
        bmask[j] |= 1 << j
        mp = mul16(p, 1 << j)
        for i in range(4):
            if (mp >> i) & 1: bmask[i] |= 1 << (4 + j)
    for pidx, (i, j) in enumerate(PAIRS4):
        mi, mj = bmask[i], bmask[j]
        w = 0
        for idx8, (r, s) in enumerate(PAIRS8):
            if (((mi>>r)&1)&((mj>>s)&1)) ^ (((mi>>s)&1)&((mj>>r)&1)):
                w |= 1 << idx8
        PAIR_ORBIT[pidx][p] = w

_od_cache = {}
def orbit_dim4(forms):
    sp = {0}
    for f in forms:
        if f: sp = sp | {x ^ f for x in sp}
    key = frozenset(sp)
    if key in _od_cache: return _od_cache[key]
    rows = []
    for f in forms:
        if not f: continue
        for p in range(16):
            v = 0
            for pidx in range(6):
                if (f >> pidx) & 1: v ^= PAIR_ORBIT[pidx][p]
            rows.append(v)
    ans = gf2_rank_int(rows)
    _od_cache[key] = ans
    return ans

# Also check exact MC of the orbit Qu(u0 + p*u1) in 8 vars! Wait: if orbit_dim is D,
# we only need D ANDs if the D-dim subspace of Lambda^2(GF(2)^8) has a basis of simple 2-forms!
# First check what orbit_dim values occur for ALL rk<=2 subspaces of Lambda^2(GF(2)^4)!
print("=== Checking orbit_dim of the Hermitian 2D subspace ['100111', '011011'] ===")
herm = [0b100111, 0b011011]
print("  forms:", [f"{x:06b}" for x in herm], "exact_mc4:", exact_mc4(herm), "orbit_dim:", orbit_dim4(herm))

# Check ALL 2D subspaces of Lambda^2(GF(2)^4) (35 + ... wait: (63*62)/6 = 651 2D subspaces!)
sub2_stats = {}
for a in range(1, 64):
    for b in range(a+1, 64):
        c = a ^ b
        if c < b: continue
        mc = exact_mc4([a, b])
        od = orbit_dim4([a, b])
        sub2_stats[(mc, od)] = sub2_stats.get((mc, od), 0) + 1
print("=== ALL 2D subspaces of Lambda^2(GF(2)^4): (mc, orbit_dim) -> count ===")
for k in sorted(sub2_stats):
    print(f"  mc={k[0]}, orbit_dim={k[1]:2d}: {sub2_stats[k]}")

# Now rerun R=6 fast scan and record EXACT (mc(Qg), mc(Qu), od(Qg), od(Qu)) for ALL formulas with rk(Qg)<=3 or rk(Qu)<=3!
def row_col_wedges4(M):
    rb = []
    for x in M:
        for b in rb:
            if x ^ b < x: x ^= b
        if x: rb.append(x)
    rk = len(rb)
    if rk <= 1: return rk, 0, 0
    if rk > 2: return rk, -1, -1
    rw = wedge4(rb[0], rb[1])
    cols = [sum((((M[i] >> j) & 1) << i) for i in range(4)) for j in range(4)]
    cb = []
    for x in cols:
        for b in cb:
            if x ^ b < x: x ^= b
        if x: cb.append(x)
    return 2, wedge4(cb[0], cb[1]), rw

V16 = []
for y in range(16):
    m_int = 0
    for i in range(4):
        row = 0
        for j in range(4):
            if (y & mul16(1<<i, 1<<j)).bit_count() & 1: row |= 1 << j
        m_int |= row << (4*i)
    V16.append(m_int)

coset_rep = [0]*65536
coset_members = {}
for m in range(65536):
    if coset_rep[m] == 0 and m != 0:
        rep = min(m ^ vy for vy in V16)
        members = []
        for y, vy in enumerate(V16):
            mm = rep ^ vy
            coset_rep[mm] = rep + 1
            M = (mm & 15, (mm >> 4) & 15, (mm >> 8) & 15, (mm >> 12) & 15)
            info = row_col_wedges4(M)
            if info[0] <= 2: members.append((y, info[0], info[1], info[2]))
        if members: coset_members[rep] = members

def left_mul_mat(a, m_int):
    out = 0
    rows = [(m_int >> (4*k)) & 15 for k in range(4)]
    for i in range(4):
        v = mul16(a, 1 << i)
        r = 0
        for k in range(4):
            if (v >> k) & 1: r ^= rows[k]
        out |= r << (4*i)
    return out

visited = set()
orbits_c2 = []
for rep, mems in coset_members.items():
    if len(mems) < 2 or rep in visited: continue
    orb = {coset_rep[left_mul_mat(a, rep)] - 1 for a in range(1, 16)}
    visited |= orb
    orbits_c2.append(rep)

stats = {}
best_ex = {}
all_reps = list(coset_members.keys())
for c1 in orbits_c2:
    m1 = coset_members[c1]; l1 = len(m1)
    for c2 in all_reps:
        if c2 == c1: continue
        m2 = coset_members[c2]
        c3 = coset_rep[c1 ^ c2] - 1
        m3 = coset_members.get(c3, ())
        if l1 + len(m2) + len(m3) < 6 or c2 > c3: continue
        pool = ([( (1<<4)|y, rk, cw, rw ) for (y, rk, cw, rw) in m1] +
                [( (2<<4)|y, rk, cw, rw ) for (y, rk, cw, rw) in m2] +
                [( (3<<4)|y, rk, cw, rw ) for (y, rk, cw, rw) in m3])
        if len(pool) > 10: continue
        for sub in itertools.combinations(pool, 6):
            aug = [(sub[r][0], 1 << r) for r in range(6)]
            ok = True
            for col in range(6):
                piv = -1
                for r in range(col, 6):
                    if (aug[r][0] >> col) & 1: piv = r; break
                if piv < 0: ok = False; break
                if piv != col: aug[col], aug[piv] = aug[piv], aug[col]
                av, am = aug[col]
                for r in range(6):
                    if r != col and ((aug[r][0] >> col) & 1):
                        aug[r] = (aug[r][0] ^ av, aug[r][1] ^ am)
            if not ok: continue
            qg = []; qu = []
            for o in range(4):
                mask6 = aug[o][1]
                g_f = 0; u_f = 0
                for r in range(6):
                    if (mask6 >> r) & 1: u_f ^= sub[r][2]; g_f ^= sub[r][3]
                qg.append(g_f); qu.append(u_f)
            rkg = gf2_rank_int(qg); rku = gf2_rank_int(qu)
            if rkg > 3 and rku > 3: continue
            mcg = exact_mc4(qg); mcu = exact_mc4(qu)
            odg = orbit_dim4(qg); odu = orbit_dim4(qu)
            key = (mcg, mcu, odg, odu)
            stats[key] = stats.get(key, 0) + 1
            if key not in best_ex:
                best_ex[key] = (c1, c2, c3, qg, qu, sub, [aug[o][1] for o in range(4)])

print(f"\n=== ALL GF(16) R=6 FORMULAS WITH rk(Qg)<=3 OR rk(Qu)<=3 ({time.monotonic()-t0:.2f}s) ===")
print(f"{'mc(Qg)':>6} {'mc(Qu)':>6} {'od(Qg)':>6} {'od(Qu)':>6} {'count':>8}  {'xform3@7':>9} {'xform3@9':>9} {'xform3@15':>10} {'gf24_1x3':>9}")
for k in sorted(stats):
    mcg, mcu, odg, odu = k
    xf7 = (30*3 + 5*mcg)*7 + 15*odu
    xf9 = (30*3 + 5*mcg)*9 + 15*odu
    xf15 = (30*3 + 5*mcg)*15 + 15*odu
    g24_13 = 66*3 + 11*mcu + 33*mcg
    print(f"{mcg:6d} {mcu:6d} {odg:6d} {odu:6d} {stats[k]:8d}  {xf7:9d} {xf9:9d} {xf15:10d} {g24_13:9d}")

# Print the BEST witness for xform3@7 (compare 882!), xform3@9 (compare 1095!), and gf24_1x3 (compare 297!)
for lbl, fn in [
    ("BEST xform3@7 (ref 882, R=5 905)", lambda k: (30*3 + 5*k[0])*7 + 15*k[3]),
    ("BEST xform3@9 (ref 1134, R=5 1095)", lambda k: (30*3 + 5*k[0])*9 + 15*k[3]),
    ("BEST xform3@15 (ref 1890, R=5 1665)", lambda k: (30*3 + 5*k[0])*15 + 15*k[3]),
    ("BEST xform2@15 (ref 1260, R=5 1210)", lambda k: (30*2 + 5*k[0])*15 + 10*k[3]),
    ("BEST gf24_1x3 (ref 297)", lambda k: 66*3 + 11*k[1] + 33*k[0]),
]:
    bk = min(stats, key=fn)
    print(f"\n{lbl}: key={bk}, score={fn(bk)}")
    c1, c2, c3, qg, qu, sub, wmasks = best_ex[bk]
    print(f"  c1={c1:#06x} c2={c2:#06x} c3={c3:#06x}")
    print(f"  qg={[f'{x:06b}(pf={pfaff4(x)})' for x in qg]}")
    print(f"  qu={[f'{x:06b}(pf={pfaff4(x)})' for x in qu]}")
    print(f"  wmasks={[f'{x:06b}' for x in wmasks]}")
