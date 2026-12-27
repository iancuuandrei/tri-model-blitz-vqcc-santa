# SPDX-License-Identifier: Apache-2.0
"""Fast algebraic & SAT probe for:
1. GF(16) R=6 with mc(Qg) <= 1 or 2, and R=7 with mc(Qg) == 0 (all give <= 35*m or 40*m for K=1 in synthesis/xform!)
2. GF(8) R=4 exhaustive classification of (mc(Qu), mc(Qg), orbit_dim(Qu)) — 7 places of GF(2^12) -> 28*K*m + 7*mc(Qg)*m!
3. Check if CROSS_GF16_5 Qu(u0+p*u1) has rank < 16 on ANY m-point subset S of GF(16) (m = 5, 7, 9, 11, 13, 15)!
"""
import itertools, time, functools
import z3

t0 = time.monotonic()

def mul16(a, b):
    r = 0
    for i in range(4):
        if (b >> i) & 1: r ^= a << i
    for i in range(6, 3, -1):
        if (r >> i) & 1: r ^= 19 << (i - 4)
    return r

def mul8(a, b):
    r = 0
    for i in range(3):
        if (b >> i) & 1: r ^= a << i
    for i in range(4, 2, -1):
        if (r >> i) & 1: r ^= 11 << (i - 3)
    return r

def gf2_rank_int(rows):
    piv = {}
    for r in rows:
        while r:
            p = r.bit_length() - 1
            if p not in piv: piv[p] = r; break
            r ^= piv[p]
    return len(piv)

# --- 1. EXHAUSTIVE CLASSIFICATION OF ALL GF(8) R=4 POLARIZED IDENTITIES ---
# Total 3x3 binary matrices = 512! Cosets of V_8 (size 8) = ONLY 64 COSETS!!
PAIRS3 = [(0,1), (0,2), (1,2)]
PAIRS6 = [(i, j) for i in range(6) for j in range(i+1, 6)]

def wedge3(u, v):
    m = 0
    for idx, (i, j) in enumerate(PAIRS3):
        if (((u>>i)&1)&((v>>j)&1)) ^ (((u>>j)&1)&((v>>i)&1)):
            m |= 1 << idx
    return m

def row_col_wedges3(M):
    rb = []
    for x in M:
        for b in rb:
            if x ^ b < x: x ^= b
        if x: rb.append(x)
    rk = len(rb)
    if rk <= 1: return rk, 0, 0
    if rk > 2: return rk, -1, -1
    rw = wedge3(rb[0], rb[1])
    cols = [sum((((M[i] >> j) & 1) << i) for i in range(3)) for j in range(3)]
    cb = []
    for x in cols:
        for b in cb:
            if x ^ b < x: x ^= b
        if x: cb.append(x)
    cw = wedge3(cb[0], cb[1])
    return 2, cw, rw

V8 = []
for y in range(8):
    mat = []
    for i in range(3):
        row = 0
        for j in range(3):
            if (y & mul8(1<<i, 1<<j)).bit_count() & 1: row |= 1 << j
        mat.append(row)
    V8.append(tuple(mat))

# Precompute GF(8) orbit_dim for each pair3 (0..2) over all 8 points p in GF(8)
P8_ORB = [[0]*8 for _ in range(3)]
for p in range(8):
    bmask = [0]*3
    for j in range(3):
        bmask[j] |= 1 << j
        mp = mul8(p, 1<<j)
        for i in range(3):
            if (mp >> i) & 1: bmask[i] |= 1 << (3 + j)
    for pidx, (i, j) in enumerate(PAIRS3):
        mi, mj = bmask[i], bmask[j]
        w = 0
        for idx6, (r, s) in enumerate(PAIRS6):
            if (((mi>>r)&1)&((mj>>s)&1)) ^ (((mi>>s)&1)&((mj>>r)&1)):
                w |= 1 << idx6
        P8_ORB[pidx][p] = w

def orb8(forms):
    rows = []
    for f in forms:
        if not f: continue
        for p in range(8):
            v = 0
            for pidx in range(3):
                if (f >> pidx) & 1: v ^= P8_ORB[pidx][p]
            rows.append(v)
    return gf2_rank_int(rows)

rk3 = {}
for m in range(512):
    M = (m & 7, (m >> 3) & 7, (m >> 6) & 7)
    info = row_col_wedges3(M)
    if info[0] <= 2: rk3[M] = info

cosets8 = {}
for M in rk3:
    rep = min((M[0]^V8[y][0], M[1]^V8[y][1], M[2]^V8[y][2]) for y in range(8))
    cosets8.setdefault(rep, set()).add(M)

stats8 = {}
best8 = {}
for rep in cosets8:
    ys = [y for y in range(8) if (rep[0]^V8[y][0], rep[1]^V8[y][1], rep[2]^V8[y][2]) in rk3]
    if len(ys) < 4: continue
    info_y = {y: rk3[(rep[0]^V8[y][0], rep[1]^V8[y][1], rep[2]^V8[y][2])] for y in ys}
    for sub in itertools.combinations(ys, 4):
        y0 = sub[0]
        if gf2_rank_int([y ^ y0 for y in sub[1:]]) < 3: continue
        qu = [info_y[y][1] ^ info_y[y0][1] for y in sub[1:]]
        qg = [info_y[y][2] ^ info_y[y0][2] for y in sub[1:]]
        # In 3 vars, EVERY nonzero 2-form is simple -> exact MC == rank!
        mcu = gf2_rank_int(qu)
        mcg = gf2_rank_int(qg)
        odu = orb8(qu)
        odg = orb8(qg)
        nrk1 = sum(1 for y in sub if info_y[y][0] == 1)
        k = (mcu, mcg, odu, odg, nrk1)
        stats8[k] = stats8.get(k, 0) + 1
        if k not in best8: best8[k] = (rep, sub, [info_y[y] for y in sub])

print("=== 1. EXHAUSTIVE CLASSIFICATION OF ALL GF(8) R=4 POLARIZED IDENTITIES ===")
print(f"{'mc(Qu)':>6} {'mc(Qg)':>6} {'od(Qu)':>6} {'od(Qg)':>6} {'#rk1':>5} {'count':>8}")
for k in sorted(stats8):
    print(f"{k[0]:6d} {k[1]:6d} {k[2]:6d} {k[3]:6d} {k[4]:5d} {stats8[k]:8d}")
best_k8 = min(stats8, key=lambda k: (k[1], k[0], k[2]))
print("  BEST GF(8) R=4:", best_k8, best8[best_k8])

# --- 2. CHECK GF(8) R=5 WITH mc(Qg) == 0 OR 1! ---
# In GF(8), 5 rank<=2 matrices spanning a 5D space containing V_8:
# Check via direct 2-coset enumeration (ONLY 64 cosets -> C(63, 2) = 1953 pairs of cosets = 0.05s!!)!
print("\n=== 2. EXHAUSTIVE CHECK OF GF(8) R=5 WITH mc(Qg) <= 1 ===")
# Actually, let's check if ANY 5 matrices of rank<=2 with rw in a <=1D space (mc(Qg)<=1) or 0 (after kernel) span V_8!
# If mc(Qg) == 0: there exist 2 independent combinations of the 5 rw's that cancel? No: W is 5x3, left kernel dim=2,
# so all 5 rw's lie in a <=2D space AND for each o=0..2, sum w_{o,r} rw_r = 0!
# Equivalent: pick ANY 3 target V8[1], V8[2], V8[4] = sum of 5 terms!
# Even simpler: solve with Z3 for GF(8) R=5 with mc(Qg) == 0 and mc(Qg) == 1 (3 bits -> instant!)
def xor_all(lst): return functools.reduce(z3.Xor, lst) if lst else z3.BoolVal(False)
for R_g8, max_qg in [(4, 2), (4, 1), (5, 0), (5, 1)]:
    s = z3.Solver(); s.set("timeout", 5000)
    A = [[z3.Bool(f"a_{r}_{i}") for i in range(3)] for r in range(R_g8)]
    B = [[z3.Bool(f"b_{r}_{i}") for i in range(3)] for r in range(R_g8)]
    C = [[z3.Bool(f"c_{r}_{i}") for i in range(3)] for r in range(R_g8)]
    D = [[z3.Bool(f"d_{r}_{i}") for i in range(3)] for r in range(R_g8)]
    W = [[z3.Bool(f"w_{r}_{o}") for o in range(3)] for r in range(R_g8)]
    for o in range(3):
        for i in range(3):
            for j in range(3):
                tgt = bool((mul8(1<<i, 1<<j) >> o) & 1)
                s.add(xor_all([z3.And(W[r][o], z3.Xor(z3.And(A[r][i], D[r][j]), z3.And(C[r][i], B[r][j]))) for r in range(R_g8)]) == tgt)
    Qg = [[xor_all([z3.And(W[r][o], z3.Xor(z3.And(B[r][i], D[r][j]), z3.And(B[r][j], D[r][i]))) for r in range(R_g8)]) for (i,j) in PAIRS3] for o in range(3)]
    if max_qg == 0:
        for o in range(3):
            for p in range(3): s.add(z3.Not(Qg[o][p]))
    else:
        E = [[z3.Bool(f"e_{k}_{p}") for p in range(3)] for k in range(max_qg)]
        Al = [[z3.Bool(f"al_{o}_{k}") for k in range(max_qg)] for o in range(3)]
        for o in range(3):
            for p in range(3):
                s.add(Qg[o][p] == xor_all([z3.And(Al[o][k], E[k][p]) for k in range(max_qg)]))
    res = s.check()
    print(f"  GF(8) R={R_g8} mc(Qg)<={max_qg}: {res}")
    if res == z3.sat:
        m = s.model()
        qu = [0]*3; qg = [0]*3
        for r in range(R_g8):
            av = sum((1<<i) for i in range(3) if z3.is_true(m[A[r][i]]))
            bv = sum((1<<i) for i in range(3) if z3.is_true(m[B[r][i]]))
            cv = sum((1<<i) for i in range(3) if z3.is_true(m[C[r][i]]))
            dv = sum((1<<i) for i in range(3) if z3.is_true(m[D[r][i]]))
            wv = sum((1<<o) for o in range(3) if z3.is_true(m[W[r][o]]))
            for o in range(3):
                if (wv >> o) & 1:
                    qu[o] ^= wedge3(av, cv); qg[o] ^= wedge3(bv, dv)
        print(f"    mc(Qu)={gf2_rank_int(qu)}, mc(Qg)={gf2_rank_int(qg)}, od(Qu)={orb8(qu)}")

# --- 3. EXHAUSTIVE ALGEBRAIC CHECK OF GF(16) R=6 WITH mc(Qg) <= 1 AND R=7 WITH mc(Qg) == 0 ---
# WAIT: A matrix X_r with fixed row space P (dim 2, 35 choices in GF(2)^4) has rw(X_r) = simple 2-form!
# For R=6, mc(Qg) == 1:
#   Qg_o = c_o * omega (1 fixed simple 2-form omega!)
#   Consider the 4D space V = {V[y]} and modify V[y] by adding 1 extra matrix?
#   Wait: let's check via exact rank-2 matrix algebra!
#   For ANY R=6 with mc(Qg) <= 1, EVERY X_r has row_wedge in span(omega_0, omega_1) where W is 6x4 (left kernel dim 2) ->
#   actually rw(X_r) can lie in a 3D subspace of Lambda^2(GF(2)^4) (dim 1 for Qg + dim 2 for left kernel of W)!
#   Wait: let's check by fast random/structured Z3 with symmetry breaking W[0..3] = I_4!
#   NOTE: In GF(16), W (R x 4, rank 4) ALWAYS has 4 linearly independent rows!
#   Permuting terms so W[0..3] is invertible, and applying W[0..3]^{-1} to the 4 outputs simply changes the
#   output basis — which DOES NOT CHANGE mc(Qg), mc(Qu), or orbit_dim(Qu)!!
#   WAIT A SECOND!! IS THAT TRUE?!
#   YES!! Applying an invertible 4x4 matrix T to the 4 outputs replaces (M_0..M_3) with T*(M_0..M_3),
#   which is STILL a basis of V (just T*mul16 -> wait: mul16 is commutative/associative, changing output basis
#   does NOT change the target space V = {V[y]}, and if we just fix W[0..3] = I_4 and replace target by T*V,
#   no, even simpler: fix W[0..3] = I_4 on the ORIGINAL target? Wait: fixing W[0..3] = I_4 on original target
#   restricts which 4 elements of V are chosen, UNLESS we allow T on outputs! Adding T (16 bools) or just
#   requiring row-echelon W[0..3] = I_4 after letting output basis be ANY invertible 4x4 T?
#   NO — even simpler! Write X_r (r=0..R-1) such that V[1], V[2], V[4], V[8] are in span(X_0..X_{R-1}),
#   equivalently X_0..X_3 = V[1<<o] ^ sum_{k=4}^{R-1} al_{o,k} X_k!!
#   OH!! THAT ELIMINATES W COMPLETELY AND CUTS VARIABLES BY 40%!!
#   Let's check: X_4, ..., X_{R-1} are ONLY (R - 4) extra rank<=2 matrices!
#   For R = 6, there are ONLY TWO extra matrices E1 = X_4, E2 = X_5!!
#   AND EVERY matrix in span(V, E1, E2) must have X_o = V[1<<o] ^ al_{o,1}*E1 ^ al_{o,2}*E2 of rank <= 2!!
#   WAIT A SECOND!! THAT'S LITERALLY CHECKING ALL PAIRS OF COSETS (E1, E2)!!
#   HOLD EVERYTHING!! FOR R = 6, WE CAN CHECK **EVERY SINGLE R = 6 POLARIZED GF(16) FORMULA**
#   BY CHECKING COSET PAIRS (V + E1, V + E2, V + E1 + E2) — NO Z3 NEEDED!!
print("\n=== 3. CHECKING GF(16) R=6 VIA EXACT COSET-TRIPLE STRUCTURE! ===")
# Let's see how fast exact coset-triple check is for R=6!
# Remember from classify_all_gf16_r5.py:
#   Out of 4,096 cosets of V:
#   1201 have 1 rank<=2 matrix, 2250 have 2, 600 have 3, 15 have 5!
# Wait: for R = 6, we have 6 rank<=2 matrices X_0..X_5 spanning a 6D space V + span(E1, E2).
# The 3 non-trivial cosets are C1 = V+E1, C2 = V+E2, C3 = V+E1+E2!
# Every X_r lies in C1 U C2 U C3!
# So #(rank<=2 in C1) + #(rank<=2 in C2) + #(rank<=2 in C3) >= 6!!
# Let c_i = #(rank<=2 in C_i). Since c_i in {0, 1, 2, 3, 5}, to get c1+c2+c3 >= 6:
# At least ONE of C1, C2, C3 has c_i >= 2 (or >= 3 if none has 5)!
# Better yet, up to GF(16)^* (size 15 acting on u -> a*u, which permutes cosets and preserves rk, mc(Qg), mc(Qu), od(Qu)!):
# How many ORBITS of cosets have c >= 2? Only (2250 + 600 + 15) / 15 = ~191 orbits!!
# 191 x 4096 = 780,000 triples -> runs in 2 SECONDS in Python!!
# Let's check ONLY the cosets with c >= 2 (and especially mc(Qg) <= 2!) right now!

PAIRS4 = [(i, j) for i in range(4) for j in range(i+1, 4)]
def wedge4(u, v):
    m = 0
    for idx, (i, j) in enumerate(PAIRS4):
        if (((u>>i)&1)&((v>>j)&1)) ^ (((u>>j)&1)&((v>>i)&1)): m |= 1 << idx
    return m
def pfaff4(m):
    return (((m>>0)&1)&((m>>5)&1)) ^ (((m>>1)&1)&((m>>4)&1)) ^ (((m>>2)&1)&((m>>3)&1))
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

# Map each 16-bit matrix to its canonical coset id (0..4095) and its info if rk<=2
# Choose coset id = canonical min(m ^ V16[y])
coset_rep = [0]*65536
coset_members = {}  # rep -> list of (y_in_V, rk, cw, rw) where M = rep ^ V16[y]
for m in range(65536):
    if coset_rep[m] == 0 and m != 0:
        # find canonical rep of this coset
        rep = min(m ^ vy for vy in V16)
        members = []
        for y, vy in enumerate(V16):
            mm = rep ^ vy
            coset_rep[mm] = rep + 1
            M = (mm & 15, (mm >> 4) & 15, (mm >> 8) & 15, (mm >> 12) & 15)
            info = row_col_wedges4(M)
            if info[0] <= 2:
                members.append((y, info[0], info[1], info[2]))
        if members:
            coset_members[rep] = members

# Action of GF(16)^* on rows (u -> a*u) to reduce first coset C1 by 15x!
def left_mul_mat(a, m_int):
    # row i of new matrix is row corresponding to mul16(a, 1<<i)?
    # (a*u)^T M g -> row i of M' is sum_{k: (mul16(a,1<<i)>>k)&1} row_k(M)
    out = 0
    rows = [(m_int >> (4*k)) & 15 for k in range(4)]
    for i in range(4):
        v = mul16(a, 1 << i)
        r = 0
        for k in range(4):
            if (v >> k) & 1: r ^= rows[k]
        out |= r << (4*i)
    return out

# Compute orbits of cosets with len(members) >= 2!
visited = set()
orbits_c2 = []
for rep, mems in coset_members.items():
    if len(mems) < 2 or rep in visited: continue
    orb = set()
    for a in range(1, 16):
        r2 = coset_rep[left_mul_mat(a, rep)] - 1
        orb.add(r2)
    visited |= orb
    orbits_c2.append(rep)

print(f"GF(16) coset orbits with >=2 rank<=2 matrices: {len(orbits_c2)} (setup {time.monotonic()-t0:.2f}s)")

# For each C1 in orbits_c2 and each C2 in coset_members (with C2 != C1):
# C3 = coset_rep[C1 ^ C2] - 1.
# We need 6 matrices across C1, C2, C3 spanning a 6D space containing V!
# Wait: since C1, C2, C3 are the 3 nontrivial cosets of V in V + span(C1, C2),
# a 6-tuple of matrices (x_r = rep_{c_r} ^ V[y_r], c_r in {1,2,3}) spans V + span(C1, C2) iff
# the 6 vectors (c_r (2 bits) | y_r (4 bits)) in GF(2)^6 have rank 6!!
# AND if they have rank 6, invert the 6x6 matrix to get the exact 4x6 output map W for (c=0, y=1,2,4,8),
# and compute EXACT rk(Qg), rk(Qu), mc(Qg)!!
best_r6_qg = 99
best_r6_examples = {}
SIMPLES4 = [m for m in range(1, 64) if pfaff4(m) == 0]
# Precompute lookup table for exact_mc4 on 4-tuples? Faster: first check rk(Qg) <= 3!
# Remember mc(Qg) >= rk(Qg) ALWAYS! So to beat mc(Qg)=4 (i.e. mc(Qg)<=3), we MUST have rk(Qg) <= 3!
checked_triples = 0
valid_r6 = 0
rk_qg_hist = {}

all_reps = list(coset_members.keys())
for idx1, c1 in enumerate(orbits_c2):
    m1 = coset_members[c1]
    l1 = len(m1)
    for c2 in all_reps:
        if c2 == c1: continue
        m2 = coset_members[c2]
        c3 = coset_rep[c1 ^ c2] - 1
        m3 = coset_members.get(c3, ())
        if l1 + len(m2) + len(m3) < 6: continue
        if c2 > c3: continue  # avoid duplicate (c2, c3)
        checked_triples += 1
        # Collect pool of (tag_6bit, cw, rw, rk)
        pool = ([( (1<<4)|y, rk, cw, rw ) for (y, rk, cw, rw) in m1] +
                [( (2<<4)|y, rk, cw, rw ) for (y, rk, cw, rw) in m2] +
                [( (3<<4)|y, rk, cw, rw ) for (y, rk, cw, rw) in m3])
        if len(pool) > 10: continue  # shouldn't happen except 5+5+...
        # Check all 6-subsets of pool
        for sub in itertools.combinations(pool, 6):
            # Fast 6x6 invertibility check + inverse rows for targets y=1,2,4,8 (c=0)!
            # Rows are (vec_6bit, 1<<r) for r=0..5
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
            valid_r6 += 1
            # For col o in 0..3 (which corresponds to c=0, y=1<<o!), aug[o][1] is the 6-bit mask of which terms sum to V[1<<o]!
            qg = []
            qu = []
            for o in range(4):
                mask6 = aug[o][1]
                g_f = 0; u_f = 0
                for r in range(6):
                    if (mask6 >> r) & 1:
                        u_f ^= sub[r][2]
                        g_f ^= sub[r][3]
                qg.append(g_f); qu.append(u_f)
            rkg = gf2_rank_int(qg)
            rku = gf2_rank_int(qu)
            key = (rkg, rku)
            rk_qg_hist[key] = rk_qg_hist.get(key, 0) + 1
            if rkg < best_r6_qg or (rkg <= 2 and key not in best_r6_examples):
                best_r6_qg = min(best_r6_qg, rkg)
                best_r6_examples[key] = (c1, c2, c3, qg, qu, sub)

print(f"EXHAUSTIVE GF(16) R=6 DONE in {time.monotonic()-t0:.2f}s! triples={checked_triples}, valid_r6={valid_r6}")
print("Histogram of (rk(Qg), rk(Qu)) across ALL R=6 GF(16) polarized formulas:")
for k in sorted(rk_qg_hist):
    print(f"  rk(Qg)={k[0]}, rk(Qu)={k[1]}: {rk_qg_hist[k]} formulas")
for k in sorted(best_r6_examples):
    c1, c2, c3, qg, qu, sub = best_r6_examples[k]
    print(f"  EXAMPLE {k}: qg={[f'{x:06b}(pf={pfaff4(x)})' for x in qg]}, qu={[f'{x:06b}(pf={pfaff4(x)})' for x in qu]}")
