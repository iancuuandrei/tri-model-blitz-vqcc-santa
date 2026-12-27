"""Check exact GF(2) linear invariants on pre & post for k>=8, k==8, k==9, and inspect PRE_Q1."""
import sys
sys.path.insert(0, r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_q36_end_main_sub59k\src_v2")
import numpy as np
from scale import _pack, _fi_from_masks, projection
from rare import cols
from exception import adjust_pre_div2
from folded import correction
from numeric import main

x = np.arange(1, 256, dtype=np.int64)
k_route, q_in, P, D_in, k_orig = adjust_pre_div2(x)
h_cor = correction()
u = 2 * P + h_cor[(P >> 7) + 2048]
y, r = main(q_in, u)
v = q_in - 128
pre = cols(D_in & ((1 << 18) - 1), 18) + cols(v, 7)
post = cols(y, 25) + cols(v, 3) + cols(r, 2)

def check_invariants(name, bits, mask_rows):
    rows = np.flatnonzero(mask_rows)
    n = len(bits)
    # Find nullspace of [1, b_0, ..., b_{n-1}] on rows
    one = (1 << len(rows)) - 1
    pks = [one] + [_pack(b[rows]) for b in bits]
    basis = {}
    nulls = []
    for j, w in enumerate(pks):
        m = 1 << j
        while w:
            p = w.bit_length() - 1
            if p not in basis:
                basis[p] = (w, m)
                break
            a, b = basis[p]
            w ^= a; m ^= b
        else:
            nulls.append(m)
    print(f"{name:22s}: rows={len(rows):3d}, cols={n+1:2d}, rank={len(basis):2d}, linear_invariants={len(nulls)}")
    if nulls:
        # Check how many non-rows each invariant kills!
        zeros = np.flatnonzero(~mask_rows)
        one_z = (1 << len(zeros)) - 1
        pks_z = [one_z] + [_pack(b[zeros]) for b in bits]
        for idx, nm in enumerate(nulls):
            # nm is identically 0 on rows; flip bit 0 to make it 1 on rows -> 1 ^ nm
            m1 = nm ^ 1
            val_z = 0
            for j in range(n + 1):
                if (m1 >> j) & 1:
                    val_z ^= pks_z[j]
            print(f"   inv[{idx}]: mask={m1} (wt={m1.bit_count()}), survives on {val_z.bit_count()}/{len(zeros)} zeros")

for nm, bs in [("pre (25b)", pre), ("post (30b)", post)]:
    check_invariants(nm + " k>=8", bs, k_orig >= 8)
    check_invariants(nm + " k==8", bs, k_orig == 8)
    check_invariants(nm + " k==9", bs, k_orig == 9)

# Check PRE_Q1 = (51969542, 58702737, 12011416)
q1 = _fi_from_masks(len(pre), (51969542, 58702737, 12011416))
v1 = projection(pre, q1)
print(f"\nPRE_Q1 check: min on k>=8 = {int(v1[k_orig>=8].min())}, sum on k==7 = {int(v1[k_orig==7].sum())}/192, total rows={int(v1.sum())}")
# Also check POST_Q1_new = (443198815, 367959586, 1252170154)
pq1 = _fi_from_masks(len(post), (443198815, 367959586, 1252170154))
pv1 = projection(post, pq1)
print(f"POST_Q1_new check: min on k>=8 = {int(pv1[k_orig>=8].min())}, sum on k==7 = {int(pv1[k_orig==7].sum())}/192, total rows={int(pv1.sum())}")
