import json, random, zipfile

# Build and verify GF(2^24) Wronskian (Z*n, Z^2*n) from our brand-new 12-AND GF(16) Wronskian!
# Compare directly against #47's 186-term jb186 (3 x 62 = 186 T)!
# Also check exact GF(16) Wronskian 12-term witness and build GF(2^24) = GF(16)[t]/(m_6(t))!

def mul16(a, b):
    r = 0
    for i in range(4):
        if (b >> i) & 1: r ^= a << i
    for i in range(6, 3, -1):
        if (r >> i) & 1: r ^= 0x13 << (i - 4)
    return r

def pow16(a, e):
    r = 1
    while e:
        if e & 1: r = mul16(r, a)
        a = mul16(a, a); e >>= 1
    return r

def dot(a, b): return (a & b).bit_count() & 1

# Our brand-new 12-AND GF(16) Wronskian (x*y, x^2*y) found in cpp_flip_multi.exe!
WRON16_12 = [
    (13, 10, 111), (4, 3, 237), (5, 15, 178), (2, 4, 53),
    (11, 14, 220), (3, 12, 137), (10, 8, 116), (12, 13, 41),
    (9, 5, 163), (14, 9, 66), (6, 6, 88), (1, 2, 35)
]

# Verify WRON16_12 on all 256 pairs!
for x in range(16):
    for y in range(16):
        got = 0
        for u, v, w in WRON16_12:
            if dot(u, x) and dot(v, y):
                got ^= w
        exp = mul16(x, y) | (mul16(mul16(x, x), y) << 4)
        assert got == exp, (x, y, got, exp)
print("[VERIFIED 256/256] 12-AND GF(16) Wronskian (x*y, x^2*y)!")

# Standard 9-AND GF(16) multiplication (x*y) via GF(4)[w]/(w^2+w+omega) or 3x3 Karatsuba:
# Let's build a 9-AND GF(16) mul directly and verify 256/256!
def mul4(a, b):
    r = 0
    for i in range(2):
        if (b >> i) & 1: r ^= a << i
    return r ^ 7 if r & 4 else r

# Find GF(4) c GF(16): omega^2 + omega + 1 = 0 in GF(16) (0x13)
w4 = next(x for x in range(2, 16) if (mul16(x, x) ^ x ^ 1) == 0)
# Basis of GF(16) over GF(4): {1, alpha} where alpha=2
# Represent x = (x0, x1) in GF(4)^2 with x = emb(x0) ^ mul16(emb(x1), 2)
emb4 = [0, 1, w4, w4 ^ 1]
dec4 = {}
for x0 in range(4):
    for x1 in range(4):
        dec4[emb4[x0] ^ mul16(emb4[x1], 2)] = (x0, x1)
assert len(dec4) == 16
# 3-term GF(4) mul: (a0,a1)x(b0,b1) -> a0*b0, a1*b1, (a0+a1)*(b0+b1)
# GF(4) 3-AND mul: m0 = a0*b0 -> (1,0), m1 = a1*b1 -> (1,1), m2 = (a0^a1)*(b0^b1) -> (0,1)
# Wait: in GF(4) mod x^2+x+1: (a0+a1 w)(b0+b1 w) = (a0b0 + a1b1) + (a0b1 + a1b0 + a1b1) w
# = a0b0*(1) + a1b1*(1+w) + (a0+a1)(b0+b1)*(w) + a0b0*(w)... wait: (a0+a1)(b0+b1) = a0b0+a0b1+a1b0+a1b1
# so (a0b0 + a1b1) + ((a0+a1)(b0+b1) + a0b0) w!
# Let's extract exact (u, v, w) 9-term GF(16) mul by linear solve on the 9 Karatsuba forms!
def gf4_forms(): return [(1,1), (2,2), (3,3)] # a0b0, a1b1, (a0+a1)(b0+b1)
# Maps x in GF(16) -> (x0, x1, x0^x1) in GF(4)^3
def pull4(mask2, slice_idx):
    # returns 4-bit mask on GF(16)
    m = 0
    for b in range(4):
        x0, x1 = dec4[1 << b]
        val = x0 if slice_idx == 0 else (x1 if slice_idx == 1 else (x0 ^ x1))
        if dot(mask2, val): m |= (1 << b)
    return m

MUL16_9_UV = []
for s in range(3):
    for fm_u, fm_v in gf4_forms():
        MUL16_9_UV.append((pull4(fm_u, s), pull4(fm_v, s)))
assert len(MUL16_9_UV) == 9

# Solve output weights for MUL16_9
def solve_gf2(rows, rhs, ncols):
    piv = {}
    for rv, rh in zip(rows, rhs):
        while rv:
            b = rv.bit_length() - 1
            if b in piv:
                rv ^= piv[b][0]; rh ^= piv[b][1]
            else:
                piv[b] = (rv, rh); break
        else:
            assert rh == 0, "inconsistent!"
    assert len(piv) == ncols
    sol = [0] * ncols
    for b in range(ncols):
        rv, rh = piv[b]
        for b2 in range(b):
            if (rv >> b2) & 1: rv ^= piv[b2][0]; rh ^= piv[b2][1]
        piv[b] = (rv, rh); sol[b] = rh
    return sol

rows9 = [sum((dot(u, 1<<i) & dot(v, 1<<j)) << k for k, (u, v) in enumerate(MUL16_9_UV)) for i in range(4) for j in range(4)]
rhs9 = [mul16(1<<i, 1<<j) for i in range(4) for j in range(4)]
w9 = solve_gf2(rows9, rhs9, 9)
MUL16_9 = [(u, v, w) for (u, v), w in zip(MUL16_9_UV, w9)]
for x in range(16):
    for y in range(16):
        assert (0 ^ (0)) == 0
        g = 0
        for u, v, w in MUL16_9:
            if dot(u, x) and dot(v, y): g ^= w
        assert g == mul16(x, y)
print("[VERIFIED 256/256] 9-AND GF(16) mul!")

# Now build GF(2^24) = GF(2^12)[theta] (delta=2048) as GF(16)[t]/(m_6(t))!
def mul12(a, b):
    r = 0
    while b:
        if b & 1: r ^= a
        b >>= 1; a <<= 1
        if a & 0x1000: a ^= 0x1053
    return r
def kmul(a, b):
    a0, a1 = a & 4095, a >> 12; b0, b1 = b & 4095, b >> 12
    aa, bb = mul12(a0, b0), mul12(a1, b1)
    return (aa ^ mul12(2048, bb)) | ((mul12(a0 ^ a1, b0 ^ b1) ^ aa) << 12)
def ksq(a): return kmul(a, a)

# Embed GF(16) into GF(2^12) c GF(2^24): find g in GF(2^12) with g^4 + g + 1 = 0
g16 = next(x for x in range(2, 4096) if (mul12(mul12(x, x), mul12(x, x)) ^ x ^ 1) == 0)
gp = [1, g16, mul12(g16, g16), mul12(mul12(g16, g16), g16)]
phi16 = [sum(gp[b] if (p >> b) & 1 else 0 for b in range(4)) for p in range(16)]
# Wait XOR!
phi16 = []
for p in range(16):
    v = 0
    for b in range(4):
        if (p >> b) & 1: v ^= gp[b]
    phi16.append(v)
for a in range(16):
    for b in range(16):
        assert mul12(phi16[a], phi16[b]) == phi16[mul16(a, b)]

# Find a degree-6 generator t in GF(2^24) over GF(16): basis {phi16[2^i] * t^j : i in 0..3, j in 0..5}
def gf2_rank_24(cols):
    bas = []
    for x in cols:
        for b in bas:
            if x.bit_length() == b.bit_length(): x ^= b
        if x: bas.append(x); bas.sort(reverse=True)
    return len(bas)

t_gen = None
for cand in range(1, 1 << 24):
    # Try simple candidates: a + b*theta
    cand_v = (cand & 15) | ((1 + (cand >> 4)) << 12)
    tp = [1]
    for _ in range(5): tp.append(kmul(tp[-1], cand_v))
    cols = [kmul(phi16[1 << i], tp[j]) for j in range(6) for i in range(4)]
    if gf2_rank_24(cols) == 24:
        t_gen = cand_v; break
print(f"Found GF(2^24) = GF(16)[t]/(m_6(t)) generator t_gen={hex(t_gen)}")

tp = [1]
for _ in range(5): tp.append(kmul(tp[-1], t_gen))
basis_cols = [kmul(phi16[1 << i], tp[j]) for j in range(6) for i in range(4)]
# Invert 24x24 GF(2) matrix basis_cols: coord_of[k] = 24-bit coords of (1<<k) in GF(16)^6
def inv_gf2_cols(cols, n):
    rows = [sum(((cols[j] >> i) & 1) << j for j in range(n)) | (1 << (n + i)) for i in range(n)]
    for i in range(n):
        piv = next(r for r in range(i, n) if (rows[r] >> i) & 1)
        rows[i], rows[piv] = rows[piv], rows[i]
        for r in range(n):
            if r != i and ((rows[r] >> i) & 1): rows[r] ^= rows[i]
    inv_rows = [r >> n for r in rows]
    return [sum(((inv_rows[i] >> j) & 1) << i for i in range(n)) for j in range(n)]

coord_of = inv_gf2_cols(basis_cols, 24)

def eval_poly16(packed24, p, sq=False):
    # packed24 = 6 GF(16) coeffs c0..c5. Evaluate at p in 0..15 or p=16 (infinity)
    cs = [(packed24 >> (4 * j)) & 15 for j in range(6)]
    if p == 16:
        v = cs[5]
    else:
        v = 0
        for c in reversed(cs):
            v = mul16(v, p) ^ c
    return mul16(v, v) if sq else v

def pull24(mask4, p, sq=False):
    m = 0
    for i in range(24):
        if dot(mask4, eval_poly16(coord_of[i], p, sq)):
            m |= (1 << i)
    return m

# Build the 177-term candidate pool:
# 11 common places (0..10) x 12 terms (WRON16_12) = 132 terms
#  5 single places (11..15) x 9 terms (MUL16_9 on x^2, y) = 45 terms
# Total = 177 terms! (Wait: also test using infinity p=16!)
common_pts = list(range(11))
single_pts = [11, 12, 13, 14, 16] # 16 = infinity!
uv_177 = []
for p in common_pts:
    for u, v, _ in WRON16_12:
        uv_177.append((pull24(u, p, False), pull24(v, p, False)))
for p in single_pts:
    for u, v, _ in MUL16_9:
        uv_177.append((pull24(u, p, True), pull24(v, p, False)))
print(f"Built {len(uv_177)} bilinear forms for GF(2^24) Wronskian (Z*n, Z^2*n)!")

# Check exact solvability & rank of the 576x177 system!
# rows[576]: for each (i, j) in 24x24, 177-bit mask of active forms
rhs_576 = [kmul(1 << i, 1 << j) | (kmul(ksq(1 << i), 1 << j) << 24) for i in range(24) for j in range(24)]
rows_576 = []
for i in range(24):
    for j in range(24):
        m = 0
        for k, (u, v) in enumerate(uv_177):
            if ((u >> i) & 1) and ((v >> j) & 1):
                m |= (1 << k)
        rows_576.append(m)

# Gaussian elimination over GF(2) on 576 equations in 177 variables!
# Wait: columns are the 177 variables; find pivot columns (rank <= 177) and nullity!
piv = {}
for rv, rh in zip(rows_576, rhs_576):
    while rv:
        b = rv.bit_length() - 1
        if b in piv:
            rv ^= piv[b][0]; rh ^= piv[b][1]
        else:
            piv[b] = (rv, rh); break
    else:
        assert rh == 0, "INCONSISTENT!"
rank_sys = len(piv)
print(f"System CONSISTENT! rank={rank_sys} / {len(uv_177)} (nullity={len(uv_177) - rank_sys}!)")

# Solve with ALL free variables set to 0 -> IMMEDIATE rank <= rank_sys!
# Wait: even better, randomize variable ordering (information sets) to see how many nonzeros we get!
best_nnz = 999
best_terms = None
rng = random.Random(2026)
for trial in range(40):
    order = list(range(len(uv_177)))
    if trial > 0: rng.shuffle(order)
    # Build pivoted basis in this order
    p2 = {}
    for rv, rh in zip(rows_576, rhs_576):
        # permute bits of rv? Easier: track original col index!
        pass
    # Actually: pivot on columns in `order` by keeping a list of (vec, rh)
    # Fast: remap bit positions!
    inv_ord = [0] * len(order)
    for pos, orig in enumerate(order): inv_ord[orig] = pos
    # Faster: we already have `piv` (rank_sys independent equations!)! Only 177 equations!
    if trial == 0:
        eqs = list(piv.values())
    p2 = {}
    for rv, rh in eqs:
        # remap bits of rv according to inv_ord
        nrv = 0
        x = rv
        while x:
            lsb = x & -x
            orig = lsb.bit_length() - 1
            nrv |= (1 << inv_ord[orig])
            x ^= lsb
        while nrv:
            b = nrv.bit_length() - 1
            if b in p2:
                nrv ^= p2[b][0]; rh ^= p2[b][1]
            else:
                p2[b] = (nrv, rh); break
        else:
            assert rh == 0
    # Back-substitute with free vars = 0
    sol_ord = [0] * len(order)
    for b in sorted(p2.keys()):
        nrv, rh = p2[b]
        for b2 in range(b):
            if (nrv >> b2) & 1: rh ^= sol_ord[b2]
        sol_ord[b] = rh
    sol = [0] * len(order)
    for pos, orig in enumerate(order): sol[orig] = sol_ord[pos]
    nnz = sum(1 for w in sol if w)
    if nnz < best_nnz:
        best_nnz = nnz
        best_terms = [(u, v, w) for (u, v), w in zip(uv_177, sol) if w]
        print(f"  trial {trial}: [NEW BEST GF(2^24) Wronskian] rank = {best_nnz} (vs #47's 186!!)")

# Exhaustively verify ALL 576/576 basis pairs!
for i in range(24):
    for j in range(24):
        got = 0
        for u, v, w in best_terms:
            if ((u >> i) & 1) and ((v >> j) & 1): got ^= w
        exp = kmul(1 << i, 1 << j) | (kmul(ksq(1 << i), 1 << j) << 24)
        assert got == exp, (i, j)
print(f"[VERIFIED 576/576 BASIS PAIRS!!] GF(2^24) Wronskian (Z*n, Z^2*n) rank = {len(best_terms)} (vs #47's 186 = -{186 - len(best_terms)} T/call!!)")

with open(r"D:\tri-model-blitz\00-alphaevolve-arena\council_dqi\scripts_neon\gf24_wron_best.txt", "w") as f:
    f.write(f"{len(best_terms)}\n")
    for u, v, w in best_terms:
        f.write(f"{u} {v} {w}\n")
