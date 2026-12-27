"""Dump H0 (57 rows) and H1 (56 rows) datasets for rank-1 quadratic solve -> FOLD_K 14 -> 13 T!"""
import sys
sys.path.insert(0, r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_q36_end_main_sub59k\src_v2")
import numpy as np
from scale import _fi_from_masks, projection, _mask_eval
from rare import cols
from exception import adjust_pre_div2
from folded import correction
from numeric import main

x = np.arange(1, 256, dtype=np.int64)
k_route, q_in, P, D_in, k_orig = adjust_pre_div2(x)
u = 2 * P + correction()[(P >> 7) + 2048]
v = q_in - 128
pre = cols(D_in & ((1 << 18) - 1), 18) + cols(v, 7)
X = np.column_stack([np.ones(255, dtype=np.int64)] + pre)
tgt = (k_orig >= 8).astype(np.int64)

PRE_FI_NEW = (62387338, 51757129, 4259736)
hi = projection(pre, _fi_from_masks(len(pre), PRE_FI_NEW))
assert np.array_equal(hi[:63], (k_orig[:63] != 9).astype(np.int64))

base = r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_q36_end_main_sub59k\research"
def dump_cols(path, rows, y_vec):
    m = len(rows)
    with open(path, "w") as f:
        f.write("1" * m + "\n")
        for j in range(30):
            if j < len(pre):
                f.write("".join("1" if int(pre[j][i]) else "0" for i in rows) + "\n")
            else:
                f.write("0" * m + "\n")
        f.write("".join("1" if int(y_vec[i]) else "0" for i in rows) + "\n")

# Half 0: hi == 0, w2_0 = 5146053 -> 57 rows!
rows_h0 = np.flatnonzero(hi == 0)
w2_0 = 5146053
m0 = _mask_eval(X[rows_h0], w2_0)
assert not np.any(tgt[rows_h0][m0 == 0]), "H0 zero leaf non-zero!"
rows_h0_s1 = rows_h0[m0 == 1]
print(f"H0 S1: {len(rows_h0_s1)} rows (ones={int(tgt[rows_h0_s1].sum())})")
dump_cols(base + r"\foldk_h0_57.cols", rows_h0_s1, tgt)

# Half 1: hi == 1, L0 = 56611432, w2_1 = 66233041 -> 56 rows!
rows_h1 = np.flatnonzero(hi == 1)
L0 = 56611432
w2_1 = 66233041
l0_v = _mask_eval(X, L0)
m1 = _mask_eval(X[rows_h1], w2_1)
assert np.array_equal(l0_v[rows_h1][m1 == 0], tgt[rows_h1][m1 == 0]), "H1 affine leaf mismatch!"
rows_h1_s1 = rows_h1[m1 == 1]
# On S1, we want L0 ^ (w2_1 & Q_h1) == tgt  <==>  Q_h1 == (tgt ^ L0) on S1!
print(f"H1 S1: {len(rows_h1_s1)} rows (diff_ones={int((tgt ^ l0_v)[rows_h1_s1].sum())})")
dump_cols(base + r"\foldk_h1_56.cols", rows_h1_s1, tgt ^ l0_v)

# Also backup candidate: L0 = 10990896, w2_1 = 52625697 -> 58 rows!
L0b, w2_1b = 10990896, 52625697
l0_vb = _mask_eval(X, L0b)
m1b = _mask_eval(X[rows_h1], w2_1b)
assert np.array_equal(l0_vb[rows_h1][m1b == 0], tgt[rows_h1][m1b == 0])
rows_h1_s1b = rows_h1[m1b == 1]
print(f"H1 S1b: {len(rows_h1_s1b)} rows (diff_ones={int((tgt ^ l0_vb)[rows_h1_s1b].sum())})")
dump_cols(base + r"\foldk_h1_58.cols", rows_h1_s1b, tgt ^ l0_vb)
