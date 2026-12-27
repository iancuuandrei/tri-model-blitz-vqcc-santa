# SPDX-License-Identifier: Apache-2.0
"""1) Find asymmetric PRE_FI for FOLD_K (<=58 zeros in Half 1 -> <=109 rows on 25-bit pre -> Q_h1(rank=2) = 3.0 T instead of 4.0 T, saving -1.00 T in FOLD_K!!).
2) Check if Half 0 still has a 3.0 T (or 2.0 T!) split tree.
"""
import numpy as np, random, time, subprocess
from exception import adjust_pre_div2
from rare import cols

x = np.arange(1, 256, dtype=np.int64)
k_route, q_in, P, D_in, k_orig = adjust_pre_div2(x)
v = q_in - 128
pre = cols(D_in & ((1 << 18) - 1), 18) + cols(v, 7)  # 25 cols
n = len(pre) # 25
one255 = (1 << 255) - 1
C = [one255] + [sum(1 << i for i, b in enumerate(col) if int(b)) for col in pre]

def eval_lin(mask):
    res = 0; m = mask
    while m:
        lsb = m & -m; res ^= C[lsb.bit_length() - 1]; m ^= lsb
    return res

ones9 = [int(i) for i in np.flatnonzero(k_orig == 9)]
ones8 = [int(i) for i in np.flatnonzero(k_orig == 8)]
zeros7 = [int(i) for i in np.flatnonzero(k_orig == 7)]
ones9_m = sum(1 << i for i in ones9)
ones8_m = sum(1 << i for i in ones8)
zeros7_m = sum(1 << i for i in zeros7)

# Precompute 14-dim affine nullspace of ones9 (L == 1 on ones9) on 25-bit pre:
C9 = [sum((1 << ri) for ri, idx in enumerate(ones9) if (cf >> idx) & 1) for cf in C]
piv9 = {}; nulls9 = []
for j in range(n + 1):
    w = C9[j]; m = 1 << j
    while w:
        p = w.bit_length() - 1
        if p not in piv9: piv9[p] = (w, m); break
        w ^= piv9[p][0]; m ^= piv9[p][1]
    else:
        nulls9.append(m)
zz = (1 << len(ones9)) - 1; sol9 = 0
while zz:
    p = zz.bit_length() - 1; zz ^= piv9[p][0]; sol9 ^= piv9[p][1]
base9_7 = eval_lin(sol9) & zeros7_m
nv9_7 = [(eval_lin(nm) & zeros7_m, nm) for nm in nulls9]
print(f"[FOLD_K] pre bits={n}, k==9 nullspace dim={len(nulls9)}", flush=True)

# Search PRE_FI = L0 ^ (A & B) with PRE_FI == 1 on ones8 (51), 0 on ones9 (12), minimizing zeros7 in Half 1!
# 63 rows vs 52 linear vars (L0:26, B:26) -> Wait: how did scale.py's PRE_FI solve 63 eqs with 52 linear vars?!
# Let's check! In scale.py, PRE_FI = (5883394, 2961105, 1054504) -> check rank of C63!
rows63 = ones8 + ones9
C63 = [sum((1 << ri) for ri, idx in enumerate(rows63) if (cf >> idx) & 1) for cf in C]
t63 = (1 << len(ones8)) - 1

# Check existing PRE_FI first!
L0_0, A_0, B_0 = 5883394, 2961105, 1054504
fi0 = eval_lin(L0_0) ^ (eval_lin(A_0) & eval_lin(B_0))
assert (fi0 & ones8_m) == ones8_m and (fi0 & ones9_m) == 0
print(f"Existing PRE_FI: z1={(fi0 & zeros7_m).bit_count()} (H1 rows={51+(fi0 & zeros7_m).bit_count()}), z0={(zeros7_m & ~fi0).bit_count()}", flush=True)

# Write C++ fast search for PRE_FI with minimal z1 (Wait: 63 eqs vs 52 vars has prob ~2^-11 per random A -> ~2000 random A's per hit -> C++ finds 500 hits/sec!!)!
# Quick Python test first (how many hits in 20,000 random A's?):
rng = random.Random(77)
t0 = time.time()
base_piv = {}
for j in range(n + 1):
    w = C63[j]; m = 1 << j
    while w:
        p = w.bit_length() - 1
        if p not in base_piv: base_piv[p] = (w, m); break
        w ^= base_piv[p][0]; m ^= base_piv[p][1]
print(f"rank(C63) = {len(base_piv)} / {n+1}", flush=True)

# Dump pre_k8_9.txt for C++ fast PRE_FI search!
out_dir = r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_q36_end_main_sub59k\research"
with open(out_dir + r"\pre_data.txt", "w") as f:
    f.write(f"{n}\n")
    for cf in C:
        f.write("".join("1" if (cf >> i) & 1 else "0" for i in range(255)) + "\n")
    f.write("".join("1" if int(k) == 8 else ("2" if int(k) == 9 else "0") for k in k_orig) + "\n")
print("wrote pre_data.txt")
