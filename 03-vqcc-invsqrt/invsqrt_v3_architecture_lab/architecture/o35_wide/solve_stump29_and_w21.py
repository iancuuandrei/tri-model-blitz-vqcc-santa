#!/usr/bin/env python3
"""1. Solve 29-bit POST_Q2_STUMP in milliseconds using the 7-dim nullspace of e2_orig!
2. Test our 13.0-T 2-clean-ancilla decomposition for BOTH w21 (=q26) and q17 (=v[2]):
     f = Q10 ^ v5 & B ^ (~v6) & A ^ ((~v6)&(~v5)) & C
   where:
     B = Q11 ^ Q10 (41 cares)
     A = Q01 ^ Q10 ^ B (49 cares)
     C = Q00 ^ Q10 ^ A (57 cares)
   AND test whether C has a 2-independent-hidden-AND (h0(x), h1(x), no h0*h1) circuit!
"""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import sys, time, random, json
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "src"
C58 = Path(__file__).resolve().parents[1] / "council58"
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "vendor"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "neon58_main" / "exp"))

import core, scale, idle, folded, exception as E
from prefix import solve
from rare import cols
from find_w21_circuit import bitvecs, eval_aff, quad_solve_min_rank, factor_quadratic, verify_factored, search_func, eval_poly_from_best

# ==================== 1. Solve 29-bit POST_Q2_STUMP ====================
print("=== 1. Solving 29-bit POST_Q2_STUMP ===", flush=True)
x255 = np.arange(1, 256, dtype=np.int64)
k_route, q_in, P, D_in, k_orig = E.adjust_pre_div2(x255)
h_cor = folded.correction()
u255 = 2 * P + h_cor[(P >> 7) + 2048]
y255, r255 = idle.adjusted(q_in, u255, k_route)
v255 = q_in - 128
post29 = cols(y255, 25) + cols(v255, 2) + cols(r255, 2)
X29 = np.column_stack([np.ones(255, dtype=np.int64)] + post29)

def map30_to_29(m):
    assert ((m >> 28) & 1) == 0
    return (m & ((1 << 28) - 1)) | ((m >> 29) << 28)

Q1_29 = tuple(map30_to_29(m) for m in scale.POST_Q1)
L0_bo_29 = map30_to_29(scale.POST_Q2_STUMP[0])
L0_mo_29 = map30_to_29(scale.POST_Q2_STUMP[2])
q1_v = scale._mask_eval(X29, Q1_29[0]) ^ (scale._mask_eval(X29, Q1_29[1]) & scale._mask_eval(X29, Q1_29[2]))
surv = np.flatnonzero(q1_v == 1)
tgt = (k_orig[surv] >= 8).astype(np.uint8)
Xs = X29[surv].astype(np.uint8)
M = len(surv)
row_ints = [sum(int(Xs[i, j]) << j for j in range(30)) for i in range(M)]
col_ints = [sum(int(Xs[i, j]) << i for i in range(M)) for j in range(30)]
tgt_int = sum(int(tgt[i]) << i for i in range(M))

def evM(m):
    r = 0
    while m:
        lsb = m & -m
        r ^= col_ints[lsb.bit_length() - 1]
        m ^= lsb
    return r

def ns_rows(mask_rows):
    basis = {}
    for i in range(M):
        if not ((mask_rows >> i) & 1): continue
        r = row_ints[i]
        while r:
            p = r.bit_length() - 1
            if p not in basis: basis[p] = r; break
            r ^= basis[p]
    pivs = sorted(basis.keys())
    for p in pivs:
        for q in pivs:
            if q > p and ((basis[q] >> p) & 1): basis[q] ^= basis[p]
    free = [j for j in range(30) if j not in basis]
    vecs = []
    for f in free:
        v = 1 << f
        for p, r in basis.items():
            if (r >> f) & 1: v |= 1 << p
        vecs.append(v)
    return vecs

err_bo = evM(L0_bo_29) ^ tgt_int
w2_m = ns_rows(err_bo)[0] ^ 1
w2_val = evM(w2_m)
e2_orig = (err_bo ^ evM(L0_mo_29)) & w2_val
ns2 = ns_rows(e2_orig)
print(f"  e2_orig weight={e2_orig.bit_count()}, nullspace dim={len(ns2)} ({(1<<len(ns2))-1} non-zero hyperplanes!)", flush=True)
stump29 = None
sub_cols = [c & w2_val for c in col_ints]
for mask in range(1, 1 << len(ns2)):
    u = 0
    for bi, bv in enumerate(ns2):
        if (mask >> bi) & 1: u ^= bv
    if u <= 1: continue
    la_m = u ^ 1
    la_val = evM(la_m) & w2_val
    assert (e2_orig & ~la_val) == 0
    lb_m = solve([c & la_val for c in sub_cols], e2_orig & la_val)
    if lb_m is not None:
        a0, a1, a2 = w2_m >> 1, la_m >> 1, lb_m >> 1
        if a0 and a1 and a2 and (a0 ^ a1) and (a0 ^ a2) and (a1 ^ a2) and (a0 ^ a1 ^ a2):
            stump29 = (L0_bo_29, w2_m, L0_mo_29, la_m, lb_m)
            print(f"  INSTANT HIT!! mask={mask}, |w2&la|={la_val.bit_count()}, stump29={stump29}", flush=True)
            break

if stump29 is None:
    print("  Checking 1-bit tweaks of L0_mo_29 on w2_val...", flush=True)
    rng = random.Random(7)
    for step in range(2000):
        # Try random tweaks of L0_mo_29 that keep |e2| <= 24
        l0c = L0_mo_29
        if step > 0:
            j = rng.randrange(30)
            l0c ^= (1 << j)
            if step > 30:
                l0c ^= (1 << rng.randrange(30))
        e2 = (err_bo ^ evM(l0c)) & w2_val
        if e2.bit_count() > 25: continue
        ns2 = ns_rows(e2)
        for mask in range(1, min(256, 1 << len(ns2))):
            u = 0
            for bi, bv in enumerate(ns2):
                if (mask >> bi) & 1: u ^= bv
            if u <= 1: continue
            la_m = u ^ 1
            la_val = evM(la_m) & w2_val
            lb_m = solve([c & la_val for c in sub_cols], e2 & la_val)
            if lb_m is not None:
                a0, a1, a2 = w2_m >> 1, la_m >> 1, lb_m >> 1
                if a0 and a1 and a2 and (a0 ^ a1) and (a0 ^ a2) and (a1 ^ a2) and (a0 ^ a1 ^ a2):
                    stump29 = (L0_bo_29, w2_m, l0c, la_m, lb_m)
                    print(f"  FOUND ON TWEAK step={step}! |e2|={e2.bit_count()}, |w2&la|={la_val.bit_count()}, stump29={stump29}", flush=True)
                    break
        if stump29: break

if stump29:
    m0, w2c, l0m, la_m, lb_m = stump29
    q2_v = scale._mask_eval(X29, m0) ^ (scale._mask_eval(X29, w2c) & (scale._mask_eval(X29, l0m) ^ (scale._mask_eval(X29, la_m) & scale._mask_eval(X29, lb_m))))
    assert np.array_equal(q1_v & q2_v, (k_orig >= 8).astype(np.int64))
    print("  100% VERIFIED 29-BIT POST_Q2_STUMP ON ALL 255 INPUTS!!", flush=True)

# ==================== 2. Check exact duality & 13-T decomposition of w21 and q17 ====================
print("\n=== 2. Testing 13-T 2-clean-ancilla decomposition for w21 (and q17!) ===", flush=True)
base_db = np.load(C58 / "base.npy", mmap_mode="r")
w21_tab = {}; q17_tab = {}
for lo in range(0, len(base_db), 500000):
    sl = slice(lo, min(lo + 500000, len(base_db)))
    d0 = base_db[sl]
    q = d0["q"].astype(np.int64); v = q - 128
    u = d0["u"].astype(np.int64) ^ d0["f"].astype(np.int64)
    y, _ = idle.main(q, u)
    k21 = v | (((y >> 19) & 1) << 7)
    for z in np.unique((k21 << 1) | ((y >> 20) & 1)).tolist():
        w21_tab[z >> 1] = z & 1
    k17 = ((y >> 18) & 0x7F) | (((v >> 1) & 1) << 7)
    for z in np.unique((k17 << 1) | ((v >> 2) & 1)).tolist():
        q17_tab[z >> 1] = z & 1

# Verify if w21_tab and q17_tab are LITERALLY identical!
same_keys = (set(w21_tab.keys()) == set(q17_tab.keys()))
diff_vals = sum(w21_tab[k] != q17_tab[k] for k in w21_tab) if same_keys else -1
print(f"  w21 vs q17 exact equality: same_keys={same_keys}, diff_vals={diff_vals}/{len(w21_tab)}", flush=True)
# Check with complementing bit 7 or all bits if not identical:
if not same_keys or diff_vals not in (0, len(w21_tab)):
    for xor_in in range(256):
        if all((k ^ xor_in) in q17_tab for k in w21_tab):
            dv = sum(w21_tab[k] != q17_tab[k ^ xor_in] for k in w21_tab)
            if dv in (0, len(w21_tab)):
                print(f"  EXACT AFFINE EQUIVALENCE FOUND!! q17(x ^ {bin(xor_in)}) == w21(x) ^ {int(dv > 0)}!!", flush=True)
                break

# Now decompose w21 as:
#   w21 = Q10 ^ (v5 & B) ^ ((~v6) & A) ^ (((~v6)&(~v5)) & C)
# Step A: Q10 on (v6=1, v5=0, 44 cares, 6 vars: v0..v4, w20)
pts = np.array(sorted(w21_tab.keys()), dtype=np.int64)
y = np.array([w21_tab[p] for p in pts], dtype=np.int64)
def sub_q(b6, b5):
    m = (((pts >> 6) & 1) == b6) & (((pts >> 5) & 1) == b5)
    p = (pts[m] & 31) | (((pts[m] >> 7) & 1) << 5)  # 6 vars: bits 0..4 = v0..v4, bit 5 = w20
    return p, y[m]

p10, y10 = sub_q(1, 0)
p11, y11 = sub_q(1, 1)
p01, y01 = sub_q(0, 1)
p00, y00 = sub_q(0, 0)

# Q10: rank 1, 0 hidden ANDs!
best_q10 = search_func("Q10", p10, y10, 6, n_hidden=0, budget_s=2.0, seed=1)
print("  Q10:", best_q10[:3], flush=True)

# B = Q11 ^ Q10 (41 cares, n=6)
q10_on_11, _ = eval_poly_from_best(best_q10, 6, p11)
best_B = search_func("B=Q11^Q10", p11, y11 ^ q10_on_11, 6, n_hidden=1, budget_s=3.0, seed=1, want_tot=2)
if best_B is None or best_B[0] > 2:
    for sd in range(2, 8):
        r = search_func(f"B_s{sd}", p11, y11 ^ q10_on_11, 6, n_hidden=1, budget_s=2.0, seed=sd, want_tot=2)
        if r and (best_B is None or r[0] < best_B[0]):
            best_B = r
            if best_B[0] <= 2: break
print("  B = Q11^Q10:", best_B[:3] if best_B else None, flush=True)

# A = Q01 ^ Q10 ^ B (49 cares, n=6)
q10_on_01, _ = eval_poly_from_best(best_q10, 6, p01)
B_on_01, _ = eval_poly_from_best(best_B, 6, p01)
yA = y01 ^ q10_on_01 ^ B_on_01
best_A = None
for sd in range(1, 8):
    r = search_func(f"A_s{sd}", p01, yA, 6, n_hidden=1, budget_s=2.0, seed=sd, want_tot=2)
    if r and (best_A is None or r[0] < best_A[0]):
        best_A = r
        if best_A[0] <= 2: break
if best_A is None:
    best_A = search_func("A_d2", p01, yA, 6, n_hidden=2, budget_s=3.0, seed=1, want_tot=3)
print("  A = Q01^Q10^B:", best_A[:3] if best_A else None, flush=True)

# C = Q00 ^ Q10 ^ A (57 cares, n=6)!
q10_on_00, _ = eval_poly_from_best(best_q10, 6, p00)
A_on_00, _ = eval_poly_from_best(best_A, 6, p00)
yC = y00 ^ q10_on_00 ^ A_on_00
print("  Searching C = Q00^Q10^A (57 cares, n=6)...", flush=True)
# Check BOTH: (i) octant split of C (O000, O001), AND (ii) 2-independent-hidden-AND C (h0(x), h1(x), no h0*h1)!
# First check if C_0 (v4=0, 30 cares, n=5) and C_1 (v4=1, 27 cares, n=5) are d=1, rk=1!
m4_0 = ((p00 >> 4) & 1) == 0
p000 = (p00[m4_0] & 15) | (((p00[m4_0] >> 5) & 1) << 4)
yC0 = yC[m4_0]
m4_1 = ~m4_0
p001 = (p00[m4_1] & 15) | (((p00[m4_1] >> 5) & 1) << 4)
yC1 = yC[m4_1]
best_C0 = search_func("C0(v4=0)", p000, yC0, 5, n_hidden=1, budget_s=2.0, seed=1, want_tot=2)
best_C1 = search_func("C1(v4=1)", p001, yC1, 5, n_hidden=1, budget_s=2.0, seed=1, want_tot=2)
print("  C0 (v4=0, 30 cares):", best_C0[:3] if best_C0 else None, flush=True)
print("  C1 (v4=1, 27 cares):", best_C1[:3] if best_C1 else None, flush=True)
# Also check C_full with 2 hidden ANDs (h0(x), h1(x), NO h0*h1 cross term — OR arbitrary 2 hidden ANDs)!
best_C2 = None
for sd in (1, 2, 3):
    r = search_func(f"C_d2_s{sd}", p00, yC, 6, n_hidden=2, budget_s=3.5, beam_w=12, seed=sd, want_tot=3)
    if r and (best_C2 is None or r[0] < best_C2[0]):
        best_C2 = r
        if best_C2[0] <= 3: break
print("  C_full (d=2):", best_C2[:3] if best_C2 else None, flush=True)

# ALSO test the symmetric variant: w21 = Q10 ^ (~v6) & (Q01^Q10) ^ (v6 & v5) & (Q11^Q10) ^ ((~v6)&(~v5)) & (Q00^Q01)
#Wait: check Q00 ^ Q01 directly! Maybe Q00^Q01 has fewer products than C!
# Wait: also check if Q01^Q10 (49 cares, KNOWN d=1, rk=1!) + B = Q11^Q10 (KNOWN d=1, rk=1!) works!
# Note: above, B = Q11^Q10, A = Q01^Q10^B. If A wasn't d=1, rk=1, we can swap roles of v5 and (~v6):
#   w21 = Q10 ^ (~v6) & A2 ^ v5 & B2 ^ ((~v6)&(~v5)) & C2
#   where A2 = Q01 ^ Q10 (KNOWN d=1, rk=1!), B2 = Q11 ^ Q10? No, at (0,1) both ~v6 and v5 are 1!
#   So if we choose A2 = Q01 ^ Q10 (d=1, rk=1!), then at (0,1) we get Q01 ALREADY, so we mask B2 by (v6 & v5) OR
#   at (0,1) we get Q10 ^ A2 ^ B2 = Q01 => B2 = 0 on (0,1)? No, B2 is on v5, so (0,1) gets B2 -> A2 = Q01 ^ Q11!
#   OR mask with (~v5) instead of v5:
#     w21 = Q11 ^ (~v5) & (Q10^Q11) ^ (~v6) & (Q01^Q11) ^ ((~v6)&(~v5)) & (Q00^Q10^Q01^Q11)!!
#   WAIT A SECOND!! CHECK THAT!!
#   Check all 4 quadrants of: w21 = Q11 ^ (~v5)&(Q10^Q11) ^ (~v6)&(Q01^Q11) ^ ((~v6)&(~v5))&(Q00^Q10^Q01^Q11):
#     (1,1): Q11
#     (1,0): Q11 ^ Q10 ^ Q11 = Q10
#     (0,1): Q11 ^ Q01 ^ Q11 = Q01
#     (0,0): Q11 ^ Q10^Q11 ^ Q01^Q11 ^ Q00^Q10^Q01^Q11 = Q00!!
#   Let's also check Q00^Q10 directly with d=2!
best_C_raw = None
for sd in (10, 11, 12):
    r = search_func(f"Q00^Q10_d2_s{sd}", p00, y00 ^ q10_on_00, 6, n_hidden=2, budget_s=3.5, beam_w=12, seed=sd, want_tot=3)
    if r and (best_C_raw is None or r[0] < best_C_raw[0]):
        best_C_raw = r
        if best_C_raw[0] <= 3: break
print("  Q00^Q10 (d=2):", best_C_raw[:3] if best_C_raw else None, flush=True)

def pack(r, n):
    if r is None: return None
    tot, depth, rk, gates, bsol, dd, pairs = r
    const, lin, prods = factor_quadratic(bsol, dd, pairs)
    return dict(tot=tot, depth=depth, rank=rk, gates=gates, const=const, lin=lin, prods=prods, n=n)

out = dict(
    Q1_29=list(Q1_29),
    POST_Q2_STUMP_29=list(stump29) if stump29 else None,
    w21_decomp=dict(
        Q10=pack(best_q10, 6), B=pack(best_B, 6), A=pack(best_A, 6),
        C0=pack(best_C0, 5), C1=pack(best_C1, 5), C2=pack(best_C2, 6), C_raw=pack(best_C_raw, 6)
    )
)
(OUT / "stump29_and_w21.json").write_text(json.dumps(out, indent=2) + "\n")
print("Saved stump29_and_w21.json!", flush=True)
