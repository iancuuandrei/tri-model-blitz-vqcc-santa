import json

# Dump exact 204-form (17 places x 12 WRON16_12) linear system for GF(2^24) Wronskian
# in compact nullspace form: w0[204] (uint64_t 48-bit) and null_basis[29][204] (or 204 rows of 29-bit masks)
# so C++20 can search ALL 29-dim nullspace circuits / subsets to smash 172 -> <= 155!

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
def dot(a, b): return (a & b).bit_count() & 1
def mul16(a, b):
    r = 0
    for i in range(4):
        if (b >> i) & 1: r ^= a << i
    for i in range(6, 3, -1):
        if (r >> i) & 1: r ^= 0x13 << (i - 4)
    return r
def inv_gf2_cols(cols, n):
    rows = [sum(((cols[j] >> i) & 1) << j for j in range(n)) | (1 << (n + i)) for i in range(n)]
    for i in range(n):
        piv = next(r for r in range(i, n) if (rows[r] >> i) & 1)
        rows[i], rows[piv] = rows[piv], rows[i]
        for r in range(n):
            if r != i and ((rows[r] >> i) & 1): rows[r] ^= rows[i]
    inv_rows = [r >> n for r in rows]
    return [sum(((inv_rows[i] >> j) & 1) << i for i in range(n)) for j in range(n)]

WRON16_12 = [
    (13, 10, 111), (4, 3, 237), (5, 15, 178), (2, 4, 53),
    (11, 14, 220), (3, 12, 137), (10, 8, 116), (12, 13, 41),
    (9, 5, 163), (14, 9, 66), (6, 6, 88), (1, 2, 35)
]
g16 = next(x for x in range(2, 4096) if (mul12(mul12(x, x), mul12(x, x)) ^ x ^ 1) == 0)
gp16 = [1, g16, mul12(g16, g16), mul12(mul12(g16, g16), g16)]
phi16 = [0]*16
for p in range(16):
    for b in range(4):
        if (p >> b) & 1: phi16[p] ^= gp16[b]

t_gen = 0x1001
tp = [1]
for _ in range(5): tp.append(kmul(tp[-1], t_gen))
basis_cols = [kmul(phi16[1 << i], tp[j]) for j in range(6) for i in range(4)]
coord_of = inv_gf2_cols(basis_cols, 24)
def eval_p16(packed24, p):
    cs = [(packed24 >> (4*j)) & 15 for j in range(6)]
    if p == 16: return cs[5]
    v = 0
    for c in reversed(cs): v = mul16(v, p) ^ c
    return v
def pull24(m4, p): return sum((dot(m4, eval_p16(coord_of[i], p)) << i) for i in range(24))

uv = [(pull24(u, p), pull24(v, p)) for p in range(17) for u, v, _ in WRON16_12]
M = len(uv) # 204
rhs = [kmul(1<<i, 1<<j) | (kmul(ksq(1<<i), 1<<j) << 24) for i in range(24) for j in range(24)]
rows = [sum((((u>>i)&1) & ((v>>j)&1)) << k for k, (u, v) in enumerate(uv)) for i in range(24) for j in range(24)]

# RREF on rows (in variables 0..203) to get exact particular solution w0[204] and nullspace basis N[29][204]!
piv = {}
for rv, rh in zip(rows, rhs):
    while rv:
        b = rv.bit_length() - 1
        if b in piv: rv ^= piv[b][0]; rh ^= piv[b][1]
        else: piv[b] = (rv, rh); break
    else: assert rh == 0

# Full RREF (eliminate upwards)
piv_cols = sorted(piv.keys())
for b in piv_cols:
    rv, rh = piv[b]
    for b2 in piv_cols:
        if b2 < b and ((rv >> b2) & 1):
            rv ^= piv[b2][0]; rh ^= piv[b2][1]
    piv[b] = (rv, rh)

free_cols = [c for c in range(M) if c not in piv]
nullity = len(free_cols)
print(f"M={M}, rank={len(piv)}, nullity={nullity}")

# Particular solution w0 (setting all free cols to 0)
w0 = [0] * M
for b, (rv, rh) in piv.items():
    w0[b] = rh

# Nullspace rows: for each var i in 0..M-1, null_row[i] is a `nullity`-bit mask!
# If free_col k (0..nullity-1) is set to 1, var free_cols[k] gets 1, and pivot var b gets (piv[b][0] >> free_cols[k]) & 1!
null_row = [0] * M
for k, fc in enumerate(free_cols):
    null_row[fc] = 1 << k
    for b, (rv, _) in piv.items():
        if (rv >> fc) & 1:
            null_row[b] |= (1 << k)

# Verify A * (w0 ^ N*c) == rhs for random c!
for bit_col in range(48):
    c_rand = (1 << nullity) - 1 if bit_col == 0 else (bit_col * 1234567) & ((1 << nullity) - 1)
    # Check each of 576 eqs on bit_col
for i in range(24):
    for j in range(24):
        g = 0
        for k, (u, v) in enumerate(uv):
            if ((u>>i)&1) and ((v>>j)&1): g ^= w0[k]
        assert g == rhs[24*i + j]
# Check each nullspace basis vector annihilates all 576 eqs!
for fc_idx in range(nullity):
    for i in range(24):
        for j in range(24):
            g = 0
            for k, (u, v) in enumerate(uv):
                if ((u>>i)&1) and ((v>>j)&1) and ((null_row[k] >> fc_idx) & 1): g ^= 1
            assert g == 0
print("[VERIFIED] Particular solution w0 (nnz=%d) and %d-dim nullspace exact!" % (sum(bool(x) for x in w0), nullity))

with open(r"D:\tri-model-blitz\00-alphaevolve-arena\council_dqi\scripts_neon\wron24_nullspace.txt", "w") as f:
    f.write(f"{M} {nullity}\n")
    for k in range(M):
        f.write(f"{uv[k][0]} {uv[k][1]} {w0[k]} {null_row[k]}\n")
print("Wrote wron24_nullspace.txt!")
