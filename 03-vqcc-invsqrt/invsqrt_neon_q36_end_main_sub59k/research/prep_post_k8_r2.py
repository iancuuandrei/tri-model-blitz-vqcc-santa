"""Fix post_k9_255.cols, dump post_k8_107.cols & pre_k8_101.cols for rank-2 SA!"""
import sys
sys.path.insert(0, r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_q36_end_main_sub59k\src_v2")
import numpy as np
from scale import _fi_from_masks, projection
from rare import cols
from exception import adjust_pre_div2
from folded import correction
from numeric import main

x = np.arange(1, 256, dtype=np.int64)
k_route, q_in, P, D_in, k_orig = adjust_pre_div2(x)
u = 2 * P + correction()[(P >> 7) + 2048]
y, r = main(q_in, u)
v = q_in - 128
pre = cols(D_in & ((1 << 18) - 1), 18) + cols(v, 7)
post = cols(y, 25) + cols(v, 3) + cols(r, 2)

base = r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_q36_end_main_sub59k\research"
def dump_cols(path, bits, rows, target):
    m = len(rows)
    with open(path, "w") as f:
        f.write("1" * m + "\n")
        for j in range(30):
            if j < len(bits):
                f.write("".join("1" if int(bits[j][i]) else "0" for i in rows) + "\n")
            else:
                f.write("0" * m + "\n")
        f.write("".join("1" if int(target[i]) else "0" for i in rows) + "\n")

# 1. Fixed post_k9_255.cols
dump_cols(base + r"\post_k9_255.cols", post, np.arange(255), (k_route == 9).astype(np.int64))
print("Fixed post_k9_255.cols (k_route==9 count =", int((k_route == 9).sum()), ")")

# 2. Verify & dump POST_Q1_8 = (1247539125, 1065818353, 12131520)
POST_Q1_8 = (1247539125, 1065818353, 12131520)
pv = projection(post, _fi_from_masks(len(post), POST_Q1_8))
assert np.all(pv[k_orig == 8] == 1), "POST_Q1_8 not 1 on all k==8!"
prows = np.flatnonzero(pv == 1)
print(f"POST_Q1_8 verified: surviving rows = {len(prows)} (k==8: {int((k_orig[prows]==8).sum())}, other: {int((k_orig[prows]!=8).sum())})")
dump_cols(base + r"\post_k8_107.cols", post, prows, (k_orig == 8).astype(np.int64))

# 3. Verify & dump PRE_Q1_8 = (5556667, 6737920, 27420984)
PRE_Q1_8 = (5556667, 6737920, 27420984)
rv = projection(pre, _fi_from_masks(len(pre), PRE_Q1_8))
assert np.all(rv[k_orig == 8] == 1), "PRE_Q1_8 not 1 on all k==8!"
rrows = np.flatnonzero(rv == 1)
print(f"PRE_Q1_8 verified: surviving rows = {len(rrows)} (k==8: {int((k_orig[rrows]==8).sum())}, other: {int((k_orig[rrows]!=8).sum())})")
dump_cols(base + r"\pre_k8_101.cols", pre, rrows, (k_orig == 8).astype(np.int64))
