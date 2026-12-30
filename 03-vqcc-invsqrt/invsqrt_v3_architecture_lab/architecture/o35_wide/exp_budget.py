#!/usr/bin/env python3
"""Check:
1. q17 after q19 with extra live bits (q15, w18, w17).
2. 29-bit POST_Q2_STUMP search without q17!
3. Exact ANF & min-width / shear / 2-ancilla circuits for SPEC[16..13] and w22!
4. Compress w21 (=q26) and q17 on 2 clean ancillas (and check PySAT/CaDiCaL availability!).
"""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import sys, itertools, random
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "src"
C58 = Path(__file__).resolve().parents[1] / "council58"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "vendor"))

import core, formulae, reduced, scale, idle, folded, exception as E
from prefix import solve
from rare import cols

try:
    import pysat
    from pysat.solvers import Solver
    print("PySAT available! version:", pysat.__version__)
except Exception as ex:
    print("PySAT not available:", ex)

base = np.load(C58 / "base.npy", mmap_mode="r")
N = len(base)

# 1. Check q17 after q19 with (q15, q16, q18, q19, w18..21, w23..25) and with w17 too
print("\n=== 1. q17 after q19 (without w22) with extra live bits ===")
tab1 = {}
tab2 = {}
for lo in range(0, N, 500000):
    sl = slice(lo, min(lo + 500000, N))
    d0 = base[sl]
    q = d0["q"].astype(np.int64)
    v = q - 128
    u = d0["u"].astype(np.int64) ^ d0["f"].astype(np.int64)
    y, _ = idle.main(q, u)
    q15 = v & 1; q16 = (v >> 1) & 1; q17 = (v >> 2) & 1; q18 = (v >> 3) & 1; q19 = (v >> 4) & 1
    w18_21 = (y >> 17) & 0xF
    w17_21 = (y >> 16) & 0x1F
    w23_25 = (y >> 22) & 0x7
    k1 = (q19 << 9) | (q18 << 8) | (w23_25 << 5) | (w18_21 << 1) | q16
    k2 = (k1 << 1) | q15
    for tab, kk in ((tab1, k1), (tab2, k2)):
        uk = np.unique((kk << 1) | q17)
        for z in uk.tolist():
            k, val = z >> 1, z & 1
            if k in tab and tab[k] != val: tab[k] = -1
            elif k not in tab: tab[k] = val
print("  q17(q16, q18, q19, w18..21, w23..25): cares=", len(tab1), "conflicts=", sum(v == -1 for v in tab1.values()))
print("  q17(q15, q16, q18, q19, w18..21, w23..25): cares=", len(tab2), "conflicts=", sum(v == -1 for v in tab2.values()))

# 2. Search for 29-bit POST_Q2_STUMP (WITHOUT q17 = bit 27 of post30!)
print("\n=== 2. Search for 29-bit POST_Q2_STUMP (no q17) ===")
x255 = np.arange(1, 256, dtype=np.int64)
k_route, q_in, P, D_in, k_orig = E.adjust_pre_div2(x255)
h_cor = folded.correction()
u255 = 2 * P + h_cor[(P >> 7) + 2048]
y255, r255 = idle.adjusted(q_in, u255, k_route)
v255 = q_in - 128
post30 = cols(y255, 25) + cols(v255, 3) + cols(r255, 2)
post29 = cols(y255, 25) + cols(v255, 2) + cols(r255, 2)  # drops index 27 (v[2] = q17)
X30 = np.column_stack([np.ones(255, dtype=np.int64)] + post30)
X29 = np.column_stack([np.ones(255, dtype=np.int64)] + post29)

# Original POST_Q1 already doesn't use bit 27! Map its masks from 30-bit to 29-bit!
def map30_to_29(m):
    # bit 0 = const, bits 1..25 = y[0..24], bits 26..27 = v[0..1], bit 28 = v[2] (DROP), bits 29..30 = r[0..1]
    assert ((m >> 28) & 1) == 0
    lo = m & ((1 << 28) - 1)
    hi = (m >> 29) << 28
    return lo | hi

Q1_29 = tuple(map30_to_29(m) for m in scale.POST_Q1)
q1_v = scale._mask_eval(X29, Q1_29[0]) ^ (scale._mask_eval(X29, Q1_29[1]) & scale._mask_eval(X29, Q1_29[2]))
surv = np.flatnonzero(q1_v == 1)
tgt = (k_orig[surv] >= 8).astype(np.int64)
print(f"  Q1_29 survivors: {len(surv)} ({int(tgt.sum())} k>=8, {len(surv)-int(tgt.sum())} k==7)")

# Stump form: f(x) = L0_base(x) ^ (w2(x) & (L0_m(x) ^ (La(x) & Lb(x))))
# On w2 == 0: f(x) = L0_base(x) must be AFFINE!
# On w2 == 1: f(x) ^ L0_base(x) = L0_m(x) ^ (La(x) & Lb(x)) must be RANK-1 QUADRATIC!
# Pick a random affine form w2 (or linear combination) such that on w2==0, tgt is affine (easy if <=30 rows or in nullspace!),
# Wait: even simpler! Solve affine L0_base on a random subset S0 of 29 rows? No:
# For any affine form L0_base, let E = {i in surv : L0_base(x_i) != tgt_i}.
# We need w2(x_i) == 1 on ALL i in E, AND on W1 = {i in surv : w2(x_i) == 1}, (tgt ^ L0_base) is rank-1 quadratic (i.e., has a linear split A such that A==0 -> affine and A==1 -> affine)!
# That means: we just need TWO affine forms w2 and La (or w2, Lb) partitioning surv!
# Specifically: on w2 == 0 -> tgt == L0_base (affine).
# On w2 == 1 and La == 0 -> tgt ^ L0_base == L0_m (affine).
# On w2 == 1 and La == 1 -> tgt ^ L0_base == L0_m ^ Lb (affine).
# Since len(surv) = 132 and dim(X29) = 30, ANY subset of size <= 30 is almost always affine!
# Wait: 132 / 2 = 66, 66 / 2 = 33 -> random hyperplane w2 has ~66 on w2==0 (too big for affine!) UNLESS w2 is biased to be 0 on <= 30 rows!
# How to pick w2 == 0 on ~25-35 rows? Solve X29 @ c = target_w2 where target_w2 has 0 on ~28 chosen rows? No, X29 has rank 30 on 132 rows -> you can specify w2 on ANY 29 rows!
# Even better: check how POST_Q2_STUMP in skip/scale.py works!
L0_b, w2_m, L0_m, La_m, Lb_m = scale.POST_Q2_STUMP
X30s = X30[surv]
w2_orig = scale._mask_eval(X30s, w2_m)
la_orig = scale._mask_eval(X30s, La_m)
lb_orig = scale._mask_eval(X30s, Lb_m)
print(f"  Original POST_Q2_STUMP counts on 132 surv: w2==0: {int((w2_orig==0).sum())}, w2==1: {int((w2_orig==1).sum())}, w2&la: {int(((w2_orig==1)&(la_orig==1)).sum())}, w2&~la: {int(((w2_orig==1)&(la_orig==0)).sum())}")

# Notice: we just pick w2_new such that w2_new==0 on ~35-55 rows where tgt IS affine!
# Method: pick a random subset S of 29 rows of surv, solve L0_base on S -> let E = {i: L0_base(i) != tgt(i)}.
# Wait: we want w2 == 1 on ALL E (and 0 on as many non-E as possible!), i.e. w2 vanishes on a subset of non-E!
# Even simpler: check if a small tweak of w2_orig (removing bit 28) OR searching pairs (L0_base, w2) works!
Xs = X29[surv]
def pack_col(v):
    return int.from_bytes(np.packbits(v.astype(np.uint8), bitorder="little"), "little")

def try_solve_affine(sub_idx, y_vec):
    if len(sub_idx) == 0:
        return 0
    M = Xs[sub_idx]
    cols_pk = [pack_col(M[:, j]) for j in range(M.shape[1])]
    return solve(cols_pk, pack_col(y_vec))

# Search for 29-bit POST_Q2_STUMP!
# Recall: if (w2==0) has <= 29 rows, L0_base is guaranteed to exist; if (w2==1) has ~100 rows, we need rank-1 on those 100 rows ->
# wait: on 100 rows, random La splits 50/50 -> not affine! How did original POST_Q2_STUMP get 132 -> 64 / 68?!
# Let's print the exact distribution of (w2, la, lb, tgt) on original POST_Q2_STUMP!
print("  Original w2==0: k>=8:", int(tgt[w2_orig==0].sum()), "/", int((w2_orig==0).sum()))
print("  Original w2==1: k>=8:", int(tgt[w2_orig==1].sum()), "/", int((w2_orig==1).sum()))
print("  Original (w2=1, la=0): k>=8:", int(tgt[(w2_orig==1)&(la_orig==0)].sum()), "/", int(((w2_orig==1)&(la_orig==0)).sum()))
print("  Original (w2=1, la=1): k>=8:", int(tgt[(w2_orig==1)&(la_orig==1)].sum()), "/", int(((w2_orig==1)&(la_orig==1)).sum()))
print("  Original (w2=1, lb=0): k>=8:", int(tgt[(w2_orig==1)&(lb_orig==0)].sum()), "/", int(((w2_orig==1)&(lb_orig==0)).sum()))
print("  Original (w2=1, lb=1): k>=8:", int(tgt[(w2_orig==1)&(lb_orig==1)].sum()), "/", int(((w2_orig==1)&(lb_orig==1)).sum()))

# OH! Check how many rows have k>=8 (63) vs k==7 (69)!
# On k>=8 (63 rows), w2_orig==0 has how many? If w2==0 contains ONLY k>=8 (or ONLY k==7), then tgt is CONSTANT (trivially affine!) on w2==0!!
# LET'S CHECK THAT!
print("  Original L0_base on w2==0 is constant?", np.unique(scale._mask_eval(X30s[w2_orig==0], L0_b)))
print("  Original L0_m on w2==1,la==0:", np.unique(scale._mask_eval(X30s[(w2_orig==1)&(la_orig==0)], L0_m)))

# Search random low-weight or exact affine forms w2 that vanish on a large PURE subset (all k>=8 or all k==7),
# OR pure subset on (w2==1, la==0)!
# Notice: on 63 rows (k>=8), X29 has rank 30 -> nullspace has dim 0 (63 > 30), wait: 63 rows in F2^30!
# Wait: for a linear form w2 to be 0 on ALL k==7 (69 rows)? No, rank is 30!
# Wait: how many rows of k>=8 can a linear form vanish on? At most ~45-50!
# Better: test 2000 random subsets of 29 rows from k==7 (so w2==0 on >= 29 rows of k==7, or affine on 29 rows of surv!),
# Wait: look at the output above first!

# 3. Analyze SPEC[16..13] exact truth tables via K.Sim!
print("\n=== 3. Exact truth tables of SPEC[16..13] ===")
for t in (16, 15, 14, 13):
    g = reduced.SPEC[t]
    n = g[1]
    c = core.Tape(36)
    ins = list(range(n))
    piv = n
    c.free = [25, 26, 27]
    reduced.rotate(c, ins, piv, g)
    s = core.K.Sim(1 << n, 36)
    idx = np.arange(1 << n, dtype=np.int64)
    s.set_word(ins, idx)
    s.run(c.ops)
    tt = s.q[piv].astype(int)
    # Compute exact ANF of tt on n bits!
    anf = tt.copy()
    for b in range(n):
        step = 1 << b
        for i in range(0, 1 << n, 2 * step):
            anf[i + step : i + 2 * step] ^= anf[i : i + step]
    max_deg = max((i.bit_count() for i, v in enumerate(anf) if v), default=0)
    print(f"  SPEC[{t}]: n={n}, g_and_out={g[7]}, total_T_3w={c.toffolis_exp():.1f}, ANF_deg={max_deg}, wt={int(tt.sum())}/{1<<n}")
