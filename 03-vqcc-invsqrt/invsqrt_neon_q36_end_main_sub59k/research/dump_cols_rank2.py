"""Dump column-format datasets for /tmp/sa_post_rank and search for Q1/Q2 & k==9 3-mask cubes."""
import sys
sys.path.insert(0, r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_q36_end_main_sub59k\src_v2")
import numpy as np
from scale import _pack, _fi_from_masks, projection, POST_Q1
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
tgt_ge8 = (k_orig >= 8).astype(np.int64)

def dump_cols(path, bits, rows, target):
    """Write 31 lines (const + 30 bit cols, zero-padded if len(bits)<30) + 1 target line."""
    m = len(rows)
    with open(path, "w") as f:
        f.write("1" * m + "\n")
        for j in range(30):
            if j < len(bits):
                f.write("".join("1" if int(bits[j][i]) else "0" for i in rows) + "\n")
            else:
                f.write("0" * m + "\n")
        f.write("".join("1" if int(target[i]) else "0" for i in rows) + "\n")

base = r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_q36_end_main_sub59k\research"

# 1. H1 from PRE_FI_NEW (102 rows on 25 vars)
fi_new = _fi_from_masks(len(pre), (62387338, 51757129, 4259736))
hi_new = projection(pre, fi_new)
rows_h1 = np.flatnonzero(hi_new == 1)
dump_cols(base + r"\pre_h1_102.cols", pre, rows_h1, tgt_ge8)
print(f"Dumped pre_h1_102.cols: {len(rows_h1)} rows")

# 2. Current POST_Q1 surviving rows (131 rows on 30 vars)
q1_v = projection(post, _fi_from_masks(len(post), POST_Q1))
rows_post = np.flatnonzero(q1_v == 1)
dump_cols(base + r"\post_cur_131.cols", post, rows_post, tgt_ge8)
print(f"Dumped post_cur_131.cols: {len(rows_post)} rows")

# 3. Full post_255.cols and pre_255.cols (for C++ Q1 search)
dump_cols(base + r"\post_255.cols", post, np.arange(255), tgt_ge8)
dump_cols(base + r"\pre_255.cols", pre, np.arange(255), tgt_ge8)
print("Dumped post_255.cols and pre_255.cols")
