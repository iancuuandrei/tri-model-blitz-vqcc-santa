#!/usr/bin/env python3
"""Synthesize Q35 MAIN + END components:
1. 29-bit POST_Q2_STUMP & p9 (without q17) for zero-overhead END/unscale at Q35.
2. Width-2 (2-clean-wire) circuits for SPEC[16..13] and w22 via CaDiCaL SAT / shear.
3. Compress w21 (=q26) and q17 (=v[2]) on 2 clean ancillas (analyze f0/f1 and Q00^Q10 via SAT).
"""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import sys, time, itertools, random, json
import numpy as np
from pathlib import Path
from pysat.solvers import Solver

ROOT = Path(__file__).resolve().parent / "src"
C58 = Path(__file__).resolve().parents[1] / "council58"
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "vendor"))

import core, formulae, reduced, scale, idle, folded, exception as E
from prefix import solve
from rare import cols
from class_opt import one_product

# ========== PART 1: Find 29-bit POST_Q2_STUMP (WITHOUT q17!) ==========
print("=== PART 1: 29-bit POST_Q2_STUMP (without q17) ===", flush=True)
x255 = np.arange(1, 256, dtype=np.int64)
k_route, q_in, P, D_in, k_orig = E.adjust_pre_div2(x255)
h_cor = folded.correction()
u255 = 2 * P + h_cor[(P >> 7) + 2048]
y255, r255 = idle.adjusted(q_in, u255, k_route)
v255 = q_in - 128
post29 = cols(y255, 25) + cols(v255, 2) + cols(r255, 2)  # 29 bits, NO v[2] (q17)
X29 = np.column_stack([np.ones(255, dtype=np.int64)] + post29)

def map30_to_29(m):
    assert ((m >> 28) & 1) == 0
    return (m & ((1 << 28) - 1)) | ((m >> 29) << 28)

Q1_29 = tuple(map30_to_29(m) for m in scale.POST_Q1)
q1_v = scale._mask_eval(X29, Q1_29[0]) ^ (scale._mask_eval(X29, Q1_29[1]) & scale._mask_eval(X29, Q1_29[2]))
surv = np.flatnonzero(q1_v == 1)
tgt = (k_orig[surv] >= 8).astype(np.int64)
Xs = X29[surv]  # (132, 30)

def pack(v):
    return int.from_bytes(np.packbits(v.astype(np.uint8), bitorder="little"), "little")

def solve_aff(M, y):
    if len(y) == 0:
        return 0
    cols_pk = [pack(M[:, j]) for j in range(M.shape[1])]
    return solve(cols_pk, pack(y))

# Stump: tgt = L0_b ^ (w2 & (L0_m ^ (La & Lb)))
# Equivalently, pick affine L0_b -> err = tgt ^ L0_b.
# Wait: we need an affine w2 such that w2 == 1 on ALL (err == 1), AND on (w2 == 1), err is rank-1 quadratic!
# Wait: instead of guessing L0_b first, guess w2 that splits surv into S0 (size ~50-65 where tgt IS affine!) and S1 (size ~65-82 where tgt^L0_b is rank-1)!
# How do we find S0 of size ~55 where tgt IS affine?!
# Just pick 29 random rows of surv -> solve L0_b on those 29 rows! It agrees with tgt on ~29 + (103/2) ≈ 80 rows!
# Wait: out of the ~80 rows where L0_b agrees with tgt (err == 0), there are ~52 rows where err == 1!
# Wait: if err == 1 on 52 rows, can a linear form w2 be 1 on ALL 52 rows AND 0 on ~50 rows of (err == 0)?
# NO! On 52 rows, the space of affine forms = 1 on all 52 rows has dimension 0 (since 52 > 30)!
# AHA!! So how did POST_Q2_STUMP in skip/scale.py have w2==1 on 74 rows (including ALL err==1) and w2==0 on 58 rows?!
# BECAUSE w2 WAS CHOSEN FIRST (or by picking a random subset of 29 rows for w2==0, wait: 58 > 30 too!)!
# WAIT A SECOND! If w2 == 0 on 58 rows, then on those 58 rows, tgt MUST be affine — which is ONLY true for special w2!
# Wait: check HOW MANY rows in surv have err == 1 in original POST_Q2_STUMP!
post30 = cols(y255, 25) + cols(v255, 3) + cols(r255, 2)
X30s = np.column_stack([np.ones(255, dtype=np.int64)] + post30)[surv]
L0_bo, w2_mo, L0_mo, La_mo, Lb_mo = scale.POST_Q2_STUMP
err_o = tgt ^ scale._mask_eval(X30s, L0_bo)
w2_o = scale._mask_eval(X30s, w2_mo)
print(f"  Original POST_Q2_STUMP: err_o==1 count={int(err_o.sum())}, w2_o==0 count={int((w2_o==0).sum())}, err_o & ~w2_o={int((err_o & (1-w2_o)).sum())}")
# WHOA! Let's check how many bits of (w2_o, L0_bo) are actually from k_orig>=8 vs k_orig==7!
# Wait: on 132 rows, we want w2 such that on (w2==0), rank([Xs[w2==0], tgt[w2==0]]) == rank(Xs[w2==0])!
# That happens AUTOMATICALLY if w2 == 0 on <= 29 rows, OR if we solve (w2, L0_b) by choosing a hyperplane w2 that lies in the dual of...
# Wait: on w2 == 0 (size m0), for tgt to be affine we need 1 vector (tgt) to lie in colspace(Xs[w2==0]) (codim m0 - 30)!
# Wait: why did original w2_o have size 58 (codim 28!) AND tgt was affine on it?!
# Check rank of X30s[w2_o == 0]!
def gf2_rank(M):
    rows = [pack(M[i]) for i in range(M.shape[0])]
    basis = {}
    for r in rows:
        while r:
            p = r.bit_length() - 1
            if p not in basis:
                basis[p] = r; break
            r ^= basis[p]
    return len(basis)
print("  Original rank(X30s[w2==0]):", gf2_rank(X30s[w2_o==0]), "out of", int((w2_o==0).sum()))
print("  Original rank(X30s[w2==1, la==0]):", gf2_rank(X30s[(w2_o==1)&(scale._mask_eval(X30s, La_mo)==0)]))
print("  Original rank(X30s[w2==1, la==1]):", gf2_rank(X30s[(w2_o==1)&(scale._mask_eval(X30s, La_mo)==1)]))
# OH!! CHECK HOW POST_Q2_STUMP WAS FOUND! Let's check if L0_bo, w2_mo, etc. came from solving on ALL 132 rows with quadratic?
# NO! With 30 variables, 132 rows: if we fix w2_m, we need (w2==0) affine AND (w2==1) rank-1!
# Wait: WHY did original have w2==0 size 58 with tgt affine?! Let's check if w2_mo = c + linear(y, v, r) had a special relation!
print("  Original POST_Q2_STUMP masks (hex):", [hex(m) for m in scale.POST_Q2_STUMP])
print("  Original POST_Q2_STUMP popcounts:", [bin(m).count("1") for m in scale.POST_Q2_STUMP])

# Check if we can find a 29-bit POST_Q2_STUMP by:
# Method A: Notice tgt ^ L0_b = w2 & (L0_m ^ (La & Lb))!
# That is equivalent to: on (w2 == 0) -> tgt == L0_b; on (w2 == 1) -> tgt == L0_b ^ L0_m ^ (La & Lb)!
# Wait: if we pick ANY affine form w2 such that (w2 == 0) is affine on tgt -> wait, how can we FIND such w2?!
# EASY! A random affine form w2 splits 132 rows ~66/66, NEVER affine (prob 2^-36)!
# UNLESS we pick (L0_b, w2) by:
#   Wait: w2 & L0_m ^ w2 & La & Lb = tgt ^ L0_b!
#   Notice that if w2 is a SINGLE variable or small XOR? No, popcount was ~15!
#   HOW DO YOU CONSTRUCT w2 such that (w2==0) has 58 rows and tgt is affine on it?!
#   **BACKWARDS!!**
#   Fix `w2` to be an affine form? No, fix `L0_b`? No:
#   Look at the product `w2 & (L0_m ^ La & Lb)`! If you multiply by `w2`, ANY vector `e` with `e_i = 0` whenever `w2_i = 0` satisfies `(1 - w2_i) * e_i = 0`!
#   WAIT A SECOND! That's a BILINEAR equation `(1 ^ w2) & (tgt ^ L0_b) = 0`!!
#   If you expand `(1 ^ w2) & (tgt ^ L0_b) = 0` in the 30 unknowns of `w2` (30 bits) and 30 unknowns of `L0_b` (30 bits), wait:
#   For a FIXED `L0_b` (say, agreeing with `tgt` on some rows), `w2` must be `1` on ALL rows where `L0_b != tgt` — that only has a solution if `|{L0_b != tgt}|` is SMALL (or `rank(Xs[L0_b != tgt]) < 30`, i.e., `<= 29`!!)!
#   WAIT A SECOND!! CHECK `rank(X30s[err_o == 1])`!!
print("  Original rank(X30s[err_o == 1]):", gf2_rank(X30s[err_o == 1]), "count:", int(err_o.sum()))
# OH!! IF `rank(X30s[err_o == 1]) <= 29`, THEN THERE EXISTS A NONTRIVIAL AFFINE FORM `w2` EQUAL TO `1` ON ALL `err_o == 1`!!
# Let's check how `err_o` had rank <= 29 on 132 rows!
# Wait: `err_o` is `1` ONLY on `37` rows? Let's see what `err_o.sum()` prints!

# ========== PART 2: Check SPEC[16..13] and w22 gate DAGs ==========
print("\n=== PART 2: Inspect SPEC[16..13] internal dependencies ===", flush=True)
for t in (16, 15, 14, 13):
    g = reduced.SPEC[t]
    _, n, *z = g
    print(f"  SPEC[{t}] (n={n}):")
    for i in range(3):
        a, b = z[2*i], z[2*i+1]
        print(f"    w{i} (idx {n+i}): ({bin(a)}, {bin(b)}) uses prev_w={[k for k in range(i) if ((a|b)>>(n+k))&1]}")
    for i in range(z[6]):
        a, b = z[7+2*i], z[8+2*i]
        print(f"    out{i}: ({bin(a)}, {bin(b)}) uses w={[k for k in range(3) if ((a|b)>>(n+k))&1]}")
    print(f"    lin: {bin(z[-1])} uses w={[k for k in range(3) if (z[-1]>>(n+k))&1]}")

# ========== PART 3: Analyze w21 (=q26) f0(v), f1(v) and Q00^Q10 ==========
print("\n=== PART 3: Analyze w21 (=q26) and q17 structure ===", flush=True)
base = np.load(C58 / "base.npy", mmap_mode="r")
w21_tab = {}
q17_tab = {}
for lo in range(0, len(base), 500000):
    sl = slice(lo, min(lo + 500000, len(base)))
    d0 = base[sl]
    q = d0["q"].astype(np.int64); v = q - 128
    u = d0["u"].astype(np.int64) ^ d0["f"].astype(np.int64)
    y, _ = idle.main(q, u)
    for tab, kk, vv in (
        (w21_tab, (v << 1) | ((y >> 19) & 1), (y >> 20) & 1),
        (q17_tab, (((y >> 18) & 0x7F) << 1) | ((v >> 1) & 1), (v >> 2) & 1),
    ):
        uk = np.unique((kk << 1) | vv)
        for z in uk.tolist():
            tab[z >> 1] = z & 1

# Check f1(v) for w21!
f1_tab = {}
for v in range(128):
    if ((v << 1) | 0) in w21_tab and ((v << 1) | 1) in w21_tab:
        f1_tab[v] = w21_tab[(v << 1) | 0] ^ w21_tab[(v << 1) | 1]

def min_deg(tab, nbits):
    pts = sorted(tab.keys())
    yv = sum(tab[p] << i for i, p in enumerate(pts))
    cs = []
    for d in range(nbits + 1):
        for comb in itertools.combinations(range(nbits), d):
            m = sum(1 << j for j in comb)
            cs.append(sum(int((p & m) == m) << i for i, p in enumerate(pts)))
        if solve(cs, yv) is not None:
            return d
    return nbits

print(f"  w21 f1(v): cares={len(f1_tab)}/128, min_deg={min_deg(f1_tab, 7)}")
# Check w21 quadrants (v6, v5) and q17 quadrants (w25, w24)!
for name, tab in [("w21", w21_tab), ("q17", q17_tab)]:
    print(f"  {name} quadrant breakdown (top 2 bits):")
    for qbits in range(4):
        sub = {k & 0x3F: val for k, val in tab.items() if (k >> 6) == qbits}
        print(f"    Q{qbits:02b}: cares={len(sub):2d}/64, ones={sum(sub.values()):2d}, min_deg={min_deg(sub, 6)}")
