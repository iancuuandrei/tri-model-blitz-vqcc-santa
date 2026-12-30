"""Falsification probes on key13 END:
Part A: q18 (restore18, 6.5 T) deferred HMR sign repayment across later cuts (q18..q21, w22).
Part B: unscale (9.5 T + 0.5 T) k=9 / k=8 / k=7 decomposition on key13's exact 255 rows.
"""
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import sys
import numpy as np
from itertools import combinations

KEY13 = r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_astra_ultra_research_sub55k\work\key13"
sys.path.insert(0, KEY13)

from folded import correction
from exception import adjust_pre_div2
from idle import adjusted
from scale import POST_Q1, POST_Q2_STUMP, _fi_from_masks, projection, cols, _mask_eval

def gf2_rank(M):
    A = M.copy().astype(np.uint8)
    r = 0
    rows, cols_n = A.shape
    for c in range(cols_n):
        piv = -1
        for i in range(r, rows):
            if A[i, c]:
                piv = i; break
        if piv < 0: continue
        if piv != r:
            A[[r, piv]] = A[[piv, r]]
        for i in range(rows):
            if i != r and A[i, c]:
                A[i] ^= A[r]
        r += 1
    return r

def in_colspan(M, y_vec):
    r0 = gf2_rank(M)
    r1 = gf2_rank(np.column_stack([M, y_vec]))
    return r0 == r1

def quad_matrix(cols_list):
    n = len(cols_list)
    N = len(cols_list[0])
    out = [np.ones(N, dtype=np.int64)] + list(cols_list)
    names = ["1"] + [f"v{i}" for i in range(n)]
    for i, j in combinations(range(n), 2):
        out.append(cols_list[i] & cols_list[j])
        names.append(f"v{i}*v{j}")
    return np.column_stack(out), names

# ============================================================================
# PART A: q18 exact care set & deferred HMR quadratic check
# ============================================================================
print("=== PART A: q18 (restore18) deferred HMR sign check ===")
v = np.repeat(np.arange(128, dtype=np.int64), 256)
u = np.tile(np.arange(-128, 128, dtype=np.int64) * 4096, 128)
d = 257 + 2 * v
use = (u <= (1 << 27) // (d - 1) + 16) & (u + 4095 >= -(1 << 27) // (d + 1) - 16)
v, d, u = v[use], d[use], u[use]
bits = {f"q{15+i}": (v >> i) & 1 for i in range(7)}
acc = (1 << 27) + u
for t in range(18, 10, -1):
    bits[f"w{t+9}"] = (acc >= 0).astype(np.int64)
    acc -= np.where(acc >= 0, d << t, -(d << t))

# Deduplicate the 11-bit tuples (q17..q21, w20..w25)
var_names = ["q17", "q18", "q19", "q20", "q21", "w20", "w21", "w22", "w23", "w24", "w25"]
arr = np.column_stack([bits[k] for k in var_names])
uniq = np.unique(arr, axis=0)
print(f"Distinct reachable states of (q17..q21, w20..w25): {len(uniq)}")
S = {nm: uniq[:, i] for i, nm in enumerate(var_names)}

# Evaluate restore18's m0, m1, b = m0 ^ m1 on the reachable states!
# inputs of q18: q17, w20, w21, w22, w23, w24, w25
x = [S[k] for k in ["q17", "w20", "w21", "w22", "w23", "w24", "w25"]]
m0 = (x[0] ^ x[1] ^ x[3] ^ x[5]) & x[4]
m1 = (x[0] ^ x[1] ^ x[2] ^ x[4] ^ x[6] ^ m0) & (x[5] ^ x[6])
b_val = m0 ^ m1
# Also check m0 * (x[5] ^ x[6]) specifically (the cubic part of b!)
cubic_part = m0 & (x[5] ^ x[6])

# Cuts available after restore18 in endpoint.py -> reduced.py:
# Cut 1 (after q18, before q19): q17, q18, w20, w21, w22, w23, w24, w25 (8 wires)
# Cut 2 (after q19, before q20): q17, q18, q19, w20, w21, w23, w24, w25 (w22 measured!)
# Cut 3 (after q20 & q21, before HMR(w24, w23)): q17, q18, q19, q20, q21, w20, w21, w23, w24 (9 wires!)
# Cut 4 (split across Cut 1 + Cut 2 + Cut 3 + w22*(q17..q21, w20, w21) at reduced.py!):
#   Wait: at reduced.py line 70 (w22 frame_side), w22 is the pivot toggle, so ANY linear function of
#   (q17..q21, w20, w21) multiplied by w22 is FREE via CZ(pivot, wire) on both sides!
cuts = {
    "Cut0 (at restore18: q17,w20..25)": ["q17", "w20", "w21", "w22", "w23", "w24", "w25"],
    "Cut1 (after q18: q17,q18,w20..25)": ["q17", "q18", "w20", "w21", "w22", "w23", "w24", "w25"],
    "Cut2 (after q19: q17..19,w20,21,23..25)": ["q17", "q18", "q19", "w20", "w21", "w23", "w24", "w25"],
    "Cut3 (after q20,q21: q17..21,w20,21,23,24)": ["q17", "q18", "q19", "q20", "q21", "w20", "w21", "w23", "w24"],
}
for name, ws in cuts.items():
    Q, _ = quad_matrix([S[w] for w in ws])
    print(f"  {name}: b quad? {in_colspan(Q, b_val)} | cubic_part quad? {in_colspan(Q, cubic_part)}")

# Combined span of ALL quadratic terms across Cut1 + Cut2 + Cut3 + w22*(q17..q21, w20, w21)!
all_quad_cols = [np.ones(len(uniq), dtype=np.int64)]
seen_pairs = set()
for name, ws in cuts.items():
    for w in ws:
        if (w,) not in seen_pairs:
            seen_pairs.add((w,))
            all_quad_cols.append(S[w])
    for w1, w2 in combinations(ws, 2):
        k_p = tuple(sorted((w1, w2)))
        if k_p not in seen_pairs:
            seen_pairs.add(k_p)
            all_quad_cols.append(S[w1] & S[w2])
# Plus w22 * (q17..q21, w20, w21) at reduced.py frame_side!
for w in ["q17", "q18", "q19", "q20", "q21", "w20", "w21"]:
    k_p = tuple(sorted(("w22", w)))
    if k_p not in seen_pairs:
        seen_pairs.add(k_p)
        all_quad_cols.append(S["w22"] & S[w])

Q_all = np.column_stack(all_quad_cols)
print(f"  COMBINED Cut0+1+2+3+reduced(w22) ({Q_all.shape[1]} quad cols, rank={gf2_rank(Q_all)}/{len(uniq)}):")
print(f"    restore18's b in combined quad span?          {in_colspan(Q_all, b_val)}")
print(f"    restore18's cubic_part in combined quad span? {in_colspan(Q_all, cubic_part)}")
print(f"    q18 itself in combined quad span?             {in_colspan(Q_all, S['q18'])}")
# Wait: also check if q18's ALL 11 variables together (if w22 were still live at Cut3) make b quadratic!
Q_full11, _ = quad_matrix([S[w] for w in var_names])
print(f"    ALL 11 vars quad span rank = {gf2_rank(Q_full11)}/{len(uniq)}, b in span? {in_colspan(Q_full11, b_val)}")

# Check if we can include q16, q15? No, q18 care set doesn't depend on q15, q16!
# Wait: what about checking ACTUAL domain reachable states of (q17..q21, w20..w25)?
# Let's check how many states of (q17..q21, w20..w25) actually occur, and if ANY (q17,w20..25) has fewer states!
x7_uniq = np.unique(np.column_stack([S[k] for k in ["q17", "w20", "w21", "w22", "w23", "w24", "w25"]]), axis=0)
print(f"  Distinct 7-bit inputs to q18: {len(x7_uniq)} (vs {len(uniq)} 11-bit tuples)")

# ALSO check: can we restore q18 using a DIFFERENT (m0, m1, m2') whose b IS in Q_all?!
# Wait: Q_all has rank R out of 95! Let's see how close R is to 95!

# ============================================================================
# PART B: unscale k=9 / k=8 / k=7 decomposition on key13's 255 rows
# ============================================================================
print("\n=== PART B: unscale k=9 / k=8 / k=7 decomposition on key13 ===")
x255 = np.arange(1, 256, dtype=np.int64)
k_r, q_in, P, D_in, k_orig = adjust_pre_div2(x255)
h_cor = correction()
u255 = 2 * P + h_cor[(P >> 7) + 2048]
y255, r255 = adjusted(q_in, u255, k_r)
v255 = q_in - 128
post = cols(y255, 25) + cols(v255, 3) + cols(r255, 2)
X_post = np.column_stack([np.ones(255, dtype=np.int64)] + post)

q1_val = projection(post, _fi_from_masks(len(post), POST_Q1))
e1_mask = (q1_val == 1)
print(f"e1 rows: {e1_mask.sum()} (k=7: {((k_orig==7)&e1_mask).sum()}, k=8: {((k_orig==8)&e1_mask).sum()}, k=9: {((k_orig==9)&e1_mask).sum()})")

m_e1_79 = e1_mask & (k_orig != 8) # 69 of k=7 + 12 of k=9 = 81 rows!
m_e1_78 = e1_mask & (k_orig != 9) # 69 of k=7 + 51 of k=8 = 120 rows!
print(f"1) Is [k==9] affine on e1 (132 rows)? {in_colspan(X_post[e1_mask], (k_orig[e1_mask]==9).astype(np.int64))}")
print(f"2) Is [k==9] affine on e1\\{{k==8}} (81 rows: k=7 vs k=9)? {in_colspan(X_post[m_e1_79], (k_orig[m_e1_79]==9).astype(np.int64))}")
print(f"3) Is [k==9] affine on e (255 rows)? {in_colspan(X_post, (k_orig==9).astype(np.int64))}")
print(f"4) Is [k==8] affine on e1\\{{k==9}} (120 rows: k=7 vs k=8)? {in_colspan(X_post[m_e1_78], (k_orig[m_e1_78]==8).astype(np.int64))}")
print(f"5) Affine rank on e1\\{{k==8}} (81 rows): {gf2_rank(X_post[m_e1_79])}")

# Check if [k==9] is rank-1 quadratic on e1 (132 rows) or on e (255 rows) using class_opt.one_product!
from class_opt import one_product
try:
    p9_e1 = one_product([w[e1_mask] for w in post], (k_orig[e1_mask] == 9).astype(int))
    print(f"6) [k==9] rank-1 quadratic on e1 (132 rows)? FOUND! len={len(p9_e1[1])}")
except Exception as ex:
    print(f"6) [k==9] rank-1 quadratic on e1 (132 rows)? NOT FOUND ({ex})")
try:
    p9_79 = one_product([w[m_e1_79] for w in post], (k_orig[m_e1_79] == 9).astype(int))
    print(f"7) [k==9] rank-1 quadratic on e1\\{{k==8}} (81 rows)? FOUND! len={len(p9_79[1])}")
except Exception as ex:
    print(f"7) [k==9] rank-1 quadratic on e1\\{{k==8}} (81 rows)? NOT FOUND ({ex})")
try:
    p9_all = one_product([w for w in post], (k_orig == 9).astype(int))
    print(f"8) [k==9] rank-1 quadratic on ALL e (255 rows)? FOUND! len={len(p9_all[1])}")
except Exception as ex:
    print(f"8) [k==9] rank-1 quadratic on ALL e (255 rows)? NOT FOUND ({ex})")
try:
    p8_78 = one_product([w[m_e1_78] for w in post], (k_orig[m_e1_78] == 8).astype(int))
    print(f"9) [k==8] rank-1 quadratic on e1\\{{k==9}} (120 rows)? FOUND! len={len(p8_78[1])}")
except Exception as ex:
    print(f"9) [k==8] rank-1 quadratic on e1\\{{k==9}} (120 rows)? NOT FOUND ({ex})")
