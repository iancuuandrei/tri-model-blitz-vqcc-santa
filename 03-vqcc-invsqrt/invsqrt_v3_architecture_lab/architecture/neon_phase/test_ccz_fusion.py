"""Fast check of bilinear CCZ fusion between unscale's m_t0 (0.5 T) and restore18's g_18 (0.5 T)."""
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import sys, numpy as np
KEY13 = r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_astra_ultra_research_sub55k\work\key13"
sys.path.insert(0, KEY13)

from folded import correction
from exception import adjust_pre_div2
from idle import adjusted
from scale import POST_Q1, POST_Q2_STUMP, _fi_from_masks, projection, cols, _mask_eval
from prefix import solve

x255 = np.arange(1, 256, dtype=np.int64)
k_r, q_in, P, D_in, k_orig = adjust_pre_div2(x255)
h_cor = correction()
u255 = 2 * P + h_cor[(P >> 7) + 2048]
y255, r255 = adjusted(q_in, u255, k_r)
v255 = q_in - 128
post = cols(y255, 25) + cols(v255, 3) + cols(r255, 2)
X = np.column_stack([np.ones(255, dtype=np.int64)] + post) # 255 x 31
# signals = word[0..24] + v[0..2] + rest[0..1]
# Note: q17 = v[2] = post[27]; w20..w25 = word[19..24] = post[19..24]!

q1_val = projection(post, _fi_from_masks(len(post), POST_Q1))
e1 = (q1_val == 1)
y_tgt = (k_orig >= 8).astype(np.int64)

L0_b, w2_m, L0_m, La_m, Lb_m = POST_Q2_STUMP
w2_v = _mask_eval(X, w2_m)
print(f"Existing POST_Q2_STUMP on e1 (132 rows):")
print(f"  w2==0 rows: {((w2_v==0)&e1).sum()} (pos: {((w2_v==0)&e1&(y_tgt==1)).sum()}, neg: {((w2_v==0)&e1&(y_tgt==0)).sum()})")
print(f"  w2==1 rows: {((w2_v==1)&e1).sum()} (pos: {((w2_v==1)&e1&(y_tgt==1)).sum()}, neg: {((w2_v==1)&e1&(y_tgt==0)).sum()})")
# Check if L0_b matches y_tgt on w2==0 & e1
L0b_v = _mask_eval(X, L0_b)
print(f"  matches on w2==0: {np.array_equal(L0b_v[(w2_v==0)&e1], y_tgt[(w2_v==0)&e1])}")

# Check restore18's 3 factors in post coordinates:
# xs = [q17, w20, w21, w22, w23, w24, w25] -> post indices [27, 19, 20, 21, 22, 23, 24]
# m0 = (0^1^3^5) & 4 = (q17 ^ w20 ^ w22 ^ w24) & w23
# R1 = 5^6 = w24 ^ w25
idx_map = [27, 19, 20, 21, 22, 23, 24]
A_r = post[27] ^ post[19] ^ post[21] ^ post[23]
B_r = post[22]
R_r = post[23] ^ post[24]

def pack(arr):
    v = 0
    for i, b in enumerate(arr):
        if int(b) & 1: v |= (1 << i)
    return v

e1_pk = pack(e1)
y_pk = pack(y_tgt)
col_pks = [pack(X[:, c]) for c in range(31)]

# Check if with EXISTING w2 (61 rows on w2==0, 71 rows on w2==1!), ANY product of 2 elements from span{A_r, B_r, R_r}
# makes (y_tgt ^ L0_b) affine on {w2 == 1} & e1!
sub_r = [A_r, B_r, R_r, A_r^B_r, A_r^R_r, B_r^R_r, A_r^B_r^R_r]
m_w1 = pack((w2_v == 1) & e1)
diff_pk = pack((y_tgt ^ L0b_v) & ((w2_v == 1) & e1))
hits = 0
for i in range(7):
    for j in range(i+1, 7):
        prod_pk = pack(sub_r[i] & sub_r[j])
        ans = solve([c & m_w1 for c in col_pks] + [prod_pk & m_w1], diff_pk)
        if ans is not None:
            hits += 1
            print(f"*** HIT on existing w2! pair=({i},{j}) ans={ans} ***")
print(f"Existing w2 tested against all 21 pairs from restore18: hits={hits}")

# Also check if ANY of the 7 elements of span{A_r, B_r, R_r} can BE w2 (making y_tgt affine on {w2==0} or {w2==1} of e1)!
for i, s_v in enumerate(sub_r):
    for side in (0, 1):
        m_side = pack((s_v == side) & e1)
        ans = solve([c & m_side for c in col_pks], y_pk & m_side)
        if ans is not None:
            print(f"*** HIT w2 in restore18 span! i={i} side={side} ***")
print("Checked all 7 restore18 forms as w2: done.")
