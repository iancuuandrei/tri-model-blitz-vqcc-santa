# SPDX-License-Identifier: Apache-2.0
"""Build pre_h1_99.txt for C++ Bilinear SA (rank=2 on 99 rows of 25-bit pre!) AND solve Half 0 (3 T!)."""
import numpy as np, time
from exception import adjust_pre_div2
from rare import cols
from prefix import solve

x = np.arange(1, 256, dtype=np.int64)
k_route, q_in, P, D_in, k_orig = adjust_pre_div2(x)
v = q_in - 128
pre = cols(D_in & ((1 << 18) - 1), 18) + cols(v, 7)
n = len(pre) # 25
one255 = (1 << 255) - 1
C = [one255] + [sum(1 << i for i, b in enumerate(col) if int(b)) for col in pre]

def eval_lin(m):
    res = 0
    while m: l = m & -m; res ^= C[l.bit_length() - 1]; m ^= l
    return res

L0, A, B = 15321202, 19371777, 10496864
fi = eval_lin(L0) ^ (eval_lin(A) & eval_lin(B))
ones8_m = sum(1 << int(i) for i in np.flatnonzero(k_orig == 8))
ones9_m = sum(1 << int(i) for i in np.flatnonzero(k_orig == 9))
zeros7_m = one255 ^ ones8_m ^ ones9_m
assert (fi & ones8_m) == ones8_m and (fi & ones9_m) == 0

h1_rows = [i for i in range(255) if (fi >> i) & 1]
h0_z = zeros7_m & ~fi
print(f"H1 rows = {len(h1_rows)} (51 ones + {len(h1_rows)-51} zeros), H0 zeros = {h0_z.bit_count()}", flush=True)

# Write pre_h1_99.txt padded to 31 cols (5 zero cols) and 255 rows (zero padded) for /tmp/sa_post_rank!
with open(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_q36_end_main_sub59k\research\pre_h1_99.txt", "w") as f:
    for j in range(31):
        if j < len(C):
            cf = C[j]
            s = "".join("1" if (cf >> i) & 1 else "0" for i in h1_rows) + "0" * (255 - len(h1_rows))
        else:
            s = "0" * 255
        f.write(s + "\n")
    s = "".join("1" if (ones8_m >> i) & 1 else "0" for i in h1_rows) + "0" * (255 - len(h1_rows))
    f.write(s + "\n")

# Solve Half 0 (12 ones vs 144 zeros on 25-bit pre): find w2_0 (1 on ones9) + w3_01 splitting surviving rows into 2 affine halves!
ones9 = [int(i) for i in np.flatnonzero(k_orig == 9)]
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
base9 = eval_lin(sol9) & h0_z
nv9 = [(eval_lin(nm) & h0_z, nm) for nm in nulls9]
cur_q = base9; cur_m = sol9
best_h0 = []
for g in range(1, 1 << len(nv9)):
    bit = (g & -g).bit_length() - 1
    cur_q ^= nv9[bit][0]; cur_m ^= nv9[bit][1]
    c = cur_q.bit_count()
    if c <= 44:
        best_h0.append((c, cur_m, cur_q))
best_h0.sort()
print(f"H0 hyperplanes <=44: {len(best_h0)} (min zeros = {best_h0[0][0] if best_h0 else None})", flush=True)

# Check if top w2_0 has a w3_01 giving 2 affine halves (total Half 0 = 3 T)!
import random
rng = random.Random(1)
for c0, w2_0, q0 in best_h0[:10]:
    act_rows = [i for i in range(255) if ((ones9_m | q0) >> i) & 1]
    # Try random hyperplanes w3_01 splitting act_rows into two halves of <=25 rows each!
    for tr in range(2000):
        w3 = rng.randrange(1, 1 << (n + 1))
        w3_v = eval_lin(w3)
        r0 = [i for i in act_rows if not ((w3_v >> i) & 1)]
        r1 = [i for i in act_rows if ((w3_v >> i) & 1)]
        if len(r0) > 26 or len(r1) > 26: continue
        ok_both = True
        for rs in (r0, r1):
            if not rs: continue
            Cs = [sum((1 << ri) for ri, idx in enumerate(rs) if (cf >> idx) & 1) for cf in C]
            ts = sum((1 << ri) for ri, idx in enumerate(rs) if (ones9_m >> idx) & 1)
            if solve(Cs, ts) is None: ok_both = False; break
        if ok_both:
            print(f">>> H0 (3 T) SOLVED!! w2_0={w2_0} (zeros={c0}), w3_01={w3} (split {len(r0)}/{len(r1)})", flush=True)
            break
    else:
        continue
    break
