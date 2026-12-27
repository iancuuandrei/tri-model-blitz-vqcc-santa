import random

# Push GF(2^24) Wronskian below 172!
# Idea 1: Notice W0 on 17x12 = 204 gave rank=175, nnz=172 (32 zeros!) IMMEDIATELY on t_gen=0x1001!
#         Why did it get 172? Because placing p=inf LAST made 3 extra terms of WRON16_12 vanish!
#         Test ALL 17 choices of which place is LAST, AND test 12..16 common x 12 + (17-k) single x 9,
#         AND test multiple irreducible m_6(t) polynomials (different t_gen) AND Frobenius/scaling twists!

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
        piv = next((r for r in range(i, n) if (rows[r] >> i) & 1), None)
        if piv is None: return None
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
# Wait: inspect WRON16_12! How many terms of WRON16_12 have w_hi == 0 (only contribute to x*y, NOT x^2*y)?
print("WRON16_12 w_lo/w_hi:", [(w & 15, w >> 4) for _, _, w in WRON16_12])
# Wait: we can ALSO find a basis of WRON16_12 for x^2*y ONLY (rank 9!) or use MUL16_9!
w4 = next(x for x in range(2, 16) if (mul16(x, x) ^ x ^ 1) == 0)
emb4 = [0, 1, w4, w4 ^ 1]
dec4 = {emb4[x0] ^ mul16(emb4[x1], 2): (x0, x1) for x0 in range(4) for x1 in range(4)}
def pull4(m2, s):
    return sum((dot(m2, dec4[1<<b][0] if s==0 else (dec4[1<<b][1] if s==1 else dec4[1<<b][0]^dec4[1<<b][1])) << b) for b in range(4))
MUL16_9_UV = [(pull4(a, s), pull4(b, s)) for s in range(3) for a, b in [(1,1),(2,2),(3,3)]]

g16 = next(x for x in range(2, 4096) if (mul12(mul12(x, x), mul12(x, x)) ^ x ^ 1) == 0)
gp16 = [1, g16, mul12(g16, g16), mul12(mul12(g16, g16), g16)]
phi16 = [0]*16
for p in range(16):
    for b in range(4):
        if (p >> b) & 1: phi16[p] ^= gp16[b]

rhs_576 = [kmul(1<<i, 1<<j) | (kmul(ksq(1<<i), 1<<j) << 24) for i in range(24) for j in range(24)]

def solve_pool(uv, rhs):
    piv = {}
    for i in range(24):
        for j in range(24):
            rv = 0
            for k, (u, v) in enumerate(uv):
                if ((u>>i)&1) and ((v>>j)&1): rv |= (1 << k)
            rh = rhs[24*i + j]
            while rv:
                b = rv.bit_length() - 1
                if b in piv: rv ^= piv[b][0]; rh ^= piv[b][1]
                else: piv[b] = (rv, rh); break
            else:
                if rh != 0: return None, None, None
    # RREF upwards
    piv_cols = sorted(piv.keys())
    for b in piv_cols:
        rv, rh = piv[b]
        for b2 in piv_cols:
            if b2 < b and ((rv >> b2) & 1):
                rv ^= piv[b2][0]; rh ^= piv[b2][1]
        piv[b] = (rv, rh)
    w0 = [0] * len(uv)
    for b, (_, rh) in piv.items(): w0[b] = rh
    nnz = sum(1 for x in w0 if x)
    return len(piv), nnz, [(u, v, w) for (u, v), w in zip(uv, w0) if w]

# Test combinations of k_common WRON16_12 + (17 - k_common) MUL16_9(sq=True) AND different place orders!
t_gen = 0x1001
tp = [1]
for _ in range(5): tp.append(kmul(tp[-1], t_gen))
coord_of = inv_gf2_cols([kmul(phi16[1 << i], tp[j]) for j in range(6) for i in range(4)], 24)
def eval_p16(packed24, p, sq=False):
    cs = [(packed24 >> (4*j)) & 15 for j in range(6)]
    if p == 16: v = cs[5]
    else:
        v = 0
        for c in reversed(cs): v = mul16(v, p) ^ c
    return mul16(v, v) if sq else v
def pull24(m4, p, sq=False): return sum((dot(m4, eval_p16(coord_of[i], p, sq)) << i) for i in range(24))

best_nnz = 999; best_terms = None

# 1) Test k common WRON16_12 + (17-k) single MUL16_9(sq=True) for k = 10..17!
print("\n=== Testing k common WRON16_12 + (17-k) single MUL16_9(sq=True) ===")
for k in range(10, 18):
    # Put p=16 (inf) in the single places if k < 17, OR in common places!
    for inf_in_common in (False, True):
        if inf_in_common:
            common = [16] + list(range(k - 1))
            single = list(range(k - 1, 16))
        else:
            common = list(range(k))
            single = list(range(k, 17))
        # Order: put single FIRST, then common (so free vars fall in common -> drops WRON terms!), AND vice versa!
        for rev_ord in (False, True):
            uv_c = [(pull24(u, p, False), pull24(v, p, False)) for p in common for u, v, _ in WRON16_12]
            uv_s = [(pull24(u, p, True), pull24(v, p, False)) for p in single for u, v in MUL16_9_UV]
            uv = (uv_s + uv_c) if rev_ord else (uv_c + uv_s)
            rk, nnz, terms = solve_pool(uv, rhs_576)
            if rk is not None:
                print(f"  k={k:2d} inf_c={int(inf_in_common)} rev={int(rev_ord)}: M={len(uv):3d}, rank={rk:3d}, nnz={nnz:3d}!")
                if nnz < best_nnz: best_nnz, best_terms = nnz, terms

# 2) OH!! WAIT A SECOND!! WHAT ABOUT ADDING 1-BIT DERIVATIVE JET AT p=0 (OR p=1) SO WE ONLY NEED 10 COMMON + 5 SINGLE?!
#    Wait: for GF(2^24) = GF(16)[t]/(m_6(t)), deg(Z*n) = 10 -> 11 vals, deg(Z^2*n) = 15 -> 16 vals!
#    Wait: WHY did k=17 (204 forms) give rank=175, nnz=172?!
#    LOOK! What happens when we test k=11 common + 6 single = 186? Let's see from the loop above!
# 3) Also test 12 different t_gen (different m_6(t) polynomials!) on the winning config!
print("\n=== Testing different m_6(t) generators on 17-place WRON16_12 (M=204) and k=11..15 ===")
tested_m6 = set()
for cand in range(0x1001, 0x1040):
    tp = [1]
    for _ in range(6): tp.append(kmul(tp[-1], cand))
    co = inv_gf2_cols([kmul(phi16[1 << i], tp[j]) for j in range(6) for i in range(4)], 24)
    if co is None: continue
    # Minimal polynomial m_6(t) signature = coord of t^6
    m6_sig = sum((dot(1<<b, tp[6]) << b) for b in range(24))
    # Just use tp[6] coords
    coord_of = co
    uv = [(pull24(u, p, False), pull24(v, p, False)) for p in range(17) for u, v, _ in WRON16_12]
    rk, nnz, terms = solve_pool(uv, rhs_576)
    if rk is not None and (nnz < best_nnz or len(tested_m6) < 8):
        print(f"  t_gen={hex(cand)}: M=204 rank={rk} nnz={nnz}")
        if nnz < best_nnz: best_nnz, best_terms = nnz, terms
    tested_m6.add(cand)
    if len(tested_m6) >= 12: break

# Verify best_terms 576/576!
for i in range(24):
    for j in range(24):
        g = 0
        for u, v, w in best_terms:
            if ((u>>i)&1) and ((v>>j)&1): g ^= w
        assert g == rhs_576[24*i + j]
print(f"\n>>> [VERIFIED 576/576!!] BEST GF(2^24) WRONSKIAN = {best_nnz} (vs #47's 186 = -{186-best_nnz} T/call!!)")
with open(r"D:\tri-model-blitz\00-alphaevolve-arena\council_dqi\scripts_neon\gf24_wron_best2.txt", "w") as f:
    f.write(f"{best_nnz}\n")
    for u, v, w in best_terms: f.write(f"{u} {v} {w}\n")
