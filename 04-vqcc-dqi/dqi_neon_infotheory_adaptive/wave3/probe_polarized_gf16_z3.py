# SPDX-License-Identifier: Apache-2.0
"""Algebraic probe: minimum (mc(Qg), mc(Qu), dim_Qu_orbit) for polarized R=5 GF(16) multiplication!

Checks:
1. Exact properties of Neon #8's CROSS_GF16_5 (mc(Qu), mc(Qg), orbit dim of Qu(u0+p*u1), MC of Qu(u0+p*u1)).
2. Z3 SAT search for polarized GF(16) R=5 witnesses with:
   - mc(Qg) <= 2 or 3 (i.e. Qg spanned by <= 2 or 3 rank-1 quadratic forms!)
   - mc(Qu) <= 2 or 3
   - smaller dim span{Qu(u0 + p*u1) : p in GF(16)} (< 16!)
3. Exact polarized GF(4) R=2 check (mc(Qu)=1, mc(Qg)=1, cross=2) and polarized GF(8) R=? check!
"""
import functools, sys, time
from pathlib import Path
import numpy as np

sys.path.insert(0, "/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_neon_elliptic_sub300b")
import polarized_gf16_kernels as pg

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
            if p not in piv:
                piv[p] = r; break
            r ^= piv[p]
    return len(piv)

# 1. Inspect Neon #8's CROSS_GF16_5
print("=== 1. Inspecting CROSS_GF16_5 ===")
# Build quadratic forms (as 6-bit vectors over pairs (i<j) in 0..3)
PAIRS4 = [(i, j) for i in range(4) for j in range(i+1, 4)]
def wedge4(u, v):
    m = 0
    for idx, (i, j) in enumerate(PAIRS4):
        if (((u>>i)&1) & ((v>>j)&1)) ^ (((u>>j)&1) & ((v>>i)&1)):
            m |= 1 << idx
    return m

qu_out = [0]*4
qg_out = [0]*4
for a, b, c, d, w in pg.CROSS_GF16_5:
    qu_r = wedge4(a, c)
    qg_r = wedge4(b, d)
    print(f"  term a={a:x} b={b:x} c={c:x} d={d:x} w={w:x} | wedge_u={qu_r:06b} wedge_g={qg_r:06b}")
    for o in range(4):
        if (w >> o) & 1:
            qu_out[o] ^= qu_r
            qg_out[o] ^= qg_r
print("  qu_out:", [f"{x:06b}" for x in qu_out], "rank:", gf2_rank_int(qu_out))
print("  qg_out:", [f"{x:06b}" for x in qg_out], "rank:", gf2_rank_int(qg_out))

# Check quadratic forms rank for Qg_o (2-form in 4 vars has Pfaffian = bit0*bit5 ^ bit1*bit4 ^ bit2*bit3 -> rank 2 if pf==0 else rank 4!)
def pfaff4(m):
    # pairs: 0=(0,1), 1=(0,2), 2=(0,3), 3=(1,2), 4=(1,3), 5=(2,3)
    return (((m>>0)&1)&((m>>5)&1)) ^ (((m>>1)&1)&((m>>4)&1)) ^ (((m>>2)&1)&((m>>3)&1))
print("  qu_out pfaffians (0=rank2/1AND, 1=rank4/2AND):", [pfaff4(x) for x in qu_out])
print("  qg_out pfaffians (0=rank2/1AND, 1=rank4/2AND):", [pfaff4(x) for x in qg_out])

# Check how many DISTINCT simple 2-forms span qu_out and qg_out!
# A 2D subspace of Lambda^2(GF(2)^4) spanned by 2 simple 2-forms has at most 3 nonzero elements (each simple or sum of 2).
# Check exact linear span of qu_out and qg_out:
def min_simple_span(forms):
    # Find all nonzero elements in span(forms)
    span = set()
    for mask in range(1, 1 << len(forms)):
        v = 0
        for i in range(len(forms)):
            if (mask >> i) & 1: v ^= forms[i]
        if v: span.add(v)
    simples = [m for m in range(1, 64) if pfaff4(m) == 0]
    rk = gf2_rank_int(forms)
    # Check if forms lie in span of k simple 2-forms (k = rk, rk+1)
    # Every simple 2-form is a 1-AND quadratic form!
    if rk == 0: return 0
    # Wait: mc(forms) is min k such that forms subset span(k simple 2-forms)!
    # Check k = rk first:
    from itertools import combinations
    for k in range(rk, 6):
        if k <= 3:
            for comb in combinations(simples, k):
                # check if all forms in span(comb)
                sp = {0}
                for x in comb:
                    sp = sp | {y ^ x for y in sp}
                if all(f in sp for f in forms):
                    return k
    return rk

print("  min ANDs (exact MC) of Qu:", min_simple_span(qu_out), "Qg:", min_simple_span(qg_out))

# Check dim span{Qu(u0 + p*u1) : p in GF(16)} as a function of a 4-output quadratic map!
# First build ALL 16 matrices M_p for p in GF(16) acting on u1
PAIRS8 = [(i, j) for i in range(8) for j in range(i+1, 8)]
P8_IDX = {p: k for k, p in enumerate(PAIRS8)}

def orbit_dim_of_forms(forms):
    # Evaluate forms(u0 + p*u1) for all p in 0..15 -> each output bit at each p gives a 28-bit quadratic vector in (u0, u1)
    rows = []
    for p in range(16):
        # 8-bit linear map: bit i of x = (u0 + p*u1) is mask_i in 0..255
        bmask = [0]*4
        for j in range(4):
            # u0 bit j contributes to bit j
            bmask[j] |= 1 << j
            # u1 bit j contributes mul16(p, 1<<j)
            mp = mul16(p, 1 << j)
            for i in range(4):
                if (mp >> i) & 1:
                    bmask[i] |= 1 << (4 + j)
        # For each pair (i<j) in 0..3, wedge of bmask[i] and bmask[j] in 8 vars
        pair_w = [0]*6
        for pidx, (i, j) in enumerate(PAIRS4):
            mi, mj = bmask[i], bmask[j]
            w = 0
            for idx8, (r, s) in enumerate(PAIRS8):
                if (((mi>>r)&1)&((mj>>s)&1)) ^ (((mi>>s)&1)&((mj>>r)&1)):
                    w |= 1 << idx8
            pair_w[pidx] = w
        for f in forms:
            v = 0
            for pidx in range(6):
                if (f >> pidx) & 1: v ^= pair_w[pidx]
            rows.append(v)
    return gf2_rank_int(rows)

print("  orbit_dim(CROSS_GF16_5 Qu):", orbit_dim_of_forms(qu_out))
print("  orbit_dim(CROSS_GF16_5 Qg):", orbit_dim_of_forms(qg_out))

# Check what orbit_dim a SINGLE quadratic form f in 1..63 can have!
odims = {}
for f in range(1, 64):
    d = orbit_dim_of_forms([f])
    odims.setdefault(d, []).append(f)
print("\n=== Single-form orbit_dim distribution in GF(16) ===")
for d in sorted(odims):
    print(f"  orbit_dim={d:2d}: {len(odims[d]):2d} forms, sample={[f'{x:06b}(pf={pfaff4(x)})' for x in odims[d][:4]]}")

# 2. Check GF(8) polarized cross-rank R!
# In GF(8), 3 outputs of 3x3 cross matrices (every nonzero combo has rank 3).
# Each polarized term has cross rank <= 2. Can R = 3 work for GF(8)?!
# Wait: 3 terms x rank 2 -> span of 3 rank-2 matrices CAN contain rank-3 matrices!
# Check with Z3 right now!
import z3
def xor_all(lst):
    if not lst: return z3.BoolVal(False)
    return functools.reduce(z3.Xor, lst)

def mul8(a, b):
    r = 0
    for i in range(3):
        if (b >> i) & 1: r ^= a << i
    for i in range(4, 2, -1):
        if (r >> i) & 1: r ^= 11 << (i - 3)
    return r

def solve_polarized_gf8(R):
    s = z3.Solver(); s.set("timeout", 10000)
    A = [[z3.Bool(f"a_{r}_{i}") for i in range(3)] for r in range(R)]
    B = [[z3.Bool(f"b_{r}_{i}") for i in range(3)] for r in range(R)]
    C = [[z3.Bool(f"c_{r}_{i}") for i in range(3)] for r in range(R)]
    D = [[z3.Bool(f"d_{r}_{i}") for i in range(3)] for r in range(R)]
    W = [[z3.Bool(f"w_{r}_{o}") for o in range(3)] for r in range(R)]
    for o in range(3):
        for i in range(3):
            for j in range(3):
                tgt = bool((mul8(1<<i, 1<<j) >> o) & 1)
                terms = [z3.And(W[r][o], z3.Xor(z3.And(A[r][i], D[r][j]), z3.And(C[r][i], B[r][j]))) for r in range(R)]
                s.add(xor_all(terms) == tgt)
    res = s.check()
    print(f"\nGF(8) polarized cross-rank R={R}: {res}")
    if res == z3.sat:
        m = s.model()
        terms = []
        for r in range(R):
            av = sum((1<<i) for i in range(3) if z3.is_true(m[A[r][i]]))
            bv = sum((1<<i) for i in range(3) if z3.is_true(m[B[r][i]]))
            cv = sum((1<<i) for i in range(3) if z3.is_true(m[C[r][i]]))
            dv = sum((1<<i) for i in range(3) if z3.is_true(m[D[r][i]]))
            wv = sum((1<<o) for o in range(3) if z3.is_true(m[W[r][o]]))
            terms.append((av, bv, cv, dv, wv))
            print(f"  r={r}: a={av} b={bv} c={cv} d={dv} w={wv}")
        return terms
    return None

for R in (3, 4):
    if solve_polarized_gf8(R): break

# 3. NOW THE MILLION-DOLLAR Z3 TEST:
# In GF(16) with R = 5 polarized terms, can dim(Qg) <= 3 or <= 2?!
# Notice: dim(Qg) <= K means there exist (4 - K) independent nonzero linear combinations of Qg_0..Qg_3 that vanish!
# Even simpler: directly assert rank(Qg) <= K by introducing K basis 2-forms E_0..E_{K-1} (6 bits each)
# and coefficients alpha_{o,k} so Qg_o == sum_k alpha_{o,k} * E_k!
# And EVEN BETTER: assert E_k are SIMPLE (pfaff4(E_k) == 0 -> literally mc(Qg) <= K!!)!
def solve_gf16_r5_low_qg(max_mc_qg, max_mc_qu=4, timeout_ms=25000):
    t0 = time.monotonic()
    s = z3.Solver(); s.set("timeout", timeout_ms)
    R = 5
    A = [[z3.Bool(f"a_{r}_{i}") for i in range(4)] for r in range(R)]
    B = [[z3.Bool(f"b_{r}_{i}") for i in range(4)] for r in range(R)]
    C = [[z3.Bool(f"c_{r}_{i}") for i in range(4)] for r in range(R)]
    D = [[z3.Bool(f"d_{r}_{i}") for i in range(4)] for r in range(R)]
    W = [[z3.Bool(f"w_{r}_{o}") for o in range(4)] for r in range(R)]
    # Symmetry break: W[:, 0..3] has rank 4, fix W[0..3] = I_4? Careful: W can be any 5x4 rank-4 matrix,
    # up to reordering terms W[0..3] = I_4 and W[4] = arbitrary (nonzero)! Wait: ANY 5x4 rank-4 matrix over GF(2)
    # has 4 linearly independent rows, which up to GL(4) on outputs? Wait: outputs are FIXED to mul16,
    # so we CANNOT apply GL(4) on outputs, only permute rows r=0..4!
    # Wait: WE CAN apply an invertible linear map on outputs ONLY AFTER, no — mul16 is fixed, wait:
    # We CAN fix row ordering or leave W free (only 20 bools!).
    # Cross constraint: sum_r W[r][o] * (A[r][i]*D[r][j] ^ C[r][i]*B[r][j]) == mul16(1<<i, 1<<j)[o]
    for o in range(4):
        for i in range(4):
            for j in range(4):
                tgt = bool((mul16(1<<i, 1<<j) >> o) & 1)
                terms = [z3.And(W[r][o], z3.Xor(z3.And(A[r][i], D[r][j]), z3.And(C[r][i], B[r][j]))) for r in range(R)]
                s.add(xor_all(terms) == tgt)

    # Qg_o[pidx] = sum_r W[r][o] * (B[r][i]*D[r][j] ^ B[r][j]*D[r][i])
    Qg = [[None]*6 for _ in range(4)]
    Qu = [[None]*6 for _ in range(4)]
    for o in range(4):
        for pidx, (i, j) in enumerate(PAIRS4):
            Qg[o][pidx] = xor_all([z3.And(W[r][o], z3.Xor(z3.And(B[r][i], D[r][j]), z3.And(B[r][j], D[r][i]))) for r in range(R)])
            Qu[o][pidx] = xor_all([z3.And(W[r][o], z3.Xor(z3.And(A[r][i], C[r][j]), z3.And(A[r][j], C[r][i]))) for r in range(R)])

    # Constrain mc(Qg) <= max_mc_qg using simple 2-forms E_k = p_k ^ q_k!
    if max_mc_qg < 4:
        P_g = [[z3.Bool(f"pg_{k}_{i}") for i in range(4)] for k in range(max_mc_qg)]
        Q_g = [[z3.Bool(f"qg_{k}_{i}") for i in range(4)] for k in range(max_mc_qg)]
        Al_g = [[z3.Bool(f"alg_{o}_{k}") for k in range(max_mc_qg)] for o in range(4)]
        E_g = [[z3.Xor(z3.And(P_g[k][i], Q_g[k][j]), z3.And(P_g[k][j], Q_g[k][i])) for (i, j) in PAIRS4] for k in range(max_mc_qg)]
        for o in range(4):
            for pidx in range(6):
                s.add(Qg[o][pidx] == xor_all([z3.And(Al_g[o][k], E_g[k][pidx]) for k in range(max_mc_qg)]))

    if max_mc_qu < 4:
        P_u = [[z3.Bool(f"pu_{k}_{i}") for i in range(4)] for k in range(max_mc_qu)]
        Q_u = [[z3.Bool(f"qu_{k}_{i}") for i in range(4)] for k in range(max_mc_qu)]
        Al_u = [[z3.Bool(f"alu_{o}_{k}") for k in range(max_mc_qu)] for o in range(4)]
        E_u = [[z3.Xor(z3.And(P_u[k][i], Q_u[k][j]), z3.And(P_u[k][j], Q_u[k][i])) for (i, j) in PAIRS4] for k in range(max_mc_qu)]
        for o in range(4):
            for pidx in range(6):
                s.add(Qu[o][pidx] == xor_all([z3.And(Al_u[o][k], E_u[k][pidx]) for k in range(max_mc_qu)]))

    res = s.check()
    dt = time.monotonic() - t0
    print(f"GF(16) R=5 with mc(Qg)<={max_mc_qg}, mc(Qu)<={max_mc_qu}: {res} ({dt:.2f}s)", flush=True)
    if res == z3.sat:
        m = s.model()
        terms = []
        qu_f = [0]*4; qg_f = [0]*4
        for r in range(R):
            av = sum((1<<i) for i in range(4) if z3.is_true(m[A[r][i]]))
            bv = sum((1<<i) for i in range(4) if z3.is_true(m[B[r][i]]))
            cv = sum((1<<i) for i in range(4) if z3.is_true(m[C[r][i]]))
            dv = sum((1<<i) for i in range(4) if z3.is_true(m[D[r][i]]))
            wv = sum((1<<o) for o in range(4) if z3.is_true(m[W[r][o]]))
            terms.append((av, bv, cv, dv, wv))
            for o in range(4):
                if (wv >> o) & 1:
                    qu_f[o] ^= wedge4(av, cv)
                    qg_f[o] ^= wedge4(bv, dv)
        print("  FOUND WITNESS:", terms)
        print("  mc(Qu)=", min_simple_span(qu_f), "mc(Qg)=", min_simple_span(qg_f), "orbit_dim(Qu)=", orbit_dim_of_forms(qu_f), "orbit_dim(Qg)=", orbit_dim_of_forms(qg_f))
        return terms
    return None

print("\n=== 3. Z3 Search for Low-MC GF(16) R=5 Polarized Witnesses ===")
for mcg, mcu in [(3, 4), (2, 4), (3, 3), (2, 3)]:
    solve_gf16_r5_low_qg(mcg, mcu, timeout_ms=20000)
