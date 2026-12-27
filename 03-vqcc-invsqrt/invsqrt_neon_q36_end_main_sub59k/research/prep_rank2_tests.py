"""Test rank-2 quadratic cuts for FOLD_K (H1 and Q1&Q2) and END.class (POST_Q1&Q2)."""
import sys
sys.path.insert(0, r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_q36_end_main_sub59k\src_v2")
import numpy as np
from scale import _pack, _mask_eval, _fi_from_masks, projection, POST_Q1
from rare import cols
from exception import adjust_pre_div2
from folded import correction
from numeric import main
from prefix import solve

x = np.arange(1, 256, dtype=np.int64)
k_route, q_in, P, D_in, k_orig = adjust_pre_div2(x)
h_cor = correction()
u = 2 * P + h_cor[(P >> 7) + 2048]
y, r = main(q_in, u)
v = q_in - 128

pre = cols(D_in & ((1 << 18) - 1), 18) + cols(v, 7)
post = cols(y, 25) + cols(v, 3) + cols(r, 2)
tgt_ge8 = (k_orig >= 8).astype(np.int64)
tgt_eq9 = (k_orig == 9).astype(np.int64)
tgt_eq8 = (k_orig == 8).astype(np.int64)

# 1. Check if [k != 9] on k>=8 (63 rows) is affine on pre or post
for name, bits, y_sub in [
    ("pre [k!=9] on k>=8", [b[:63] for b in pre], (k_orig[:63] != 9).astype(np.int64)),
    ("post [k!=9] on k>=8", [b[:63] for b in post], (k_route[:63] != 9).astype(np.int64)),
]:
    one = (1 << len(y_sub)) - 1
    ans = solve([one] + [_pack(b) for b in bits], _pack(y_sub))
    print(f"Affine check {name}: {'AFFINE!' if ans is not None else 'not affine'}")

# 2. Check PRE_FI from task-1000: (62387338, 51757129, 4259736)
PRE_FI_NEW = (62387338, 51757129, 4259736)
fi = _fi_from_masks(len(pre), PRE_FI_NEW)
hi = projection(pre, fi)
assert np.array_equal(hi[:63], (k_orig[:63] != 9).astype(np.int64)), "fi mismatch on k>=8!"
rows1 = np.flatnonzero(hi == 1)
rows0 = np.flatnonzero(hi == 0)
print(f"PRE_FI_NEW: H1 rows={len(rows1)} (ones={int(tgt_ge8[rows1].sum())}, zeros={len(rows1)-int(tgt_ge8[rows1].sum())}), "
      f"H0 rows={len(rows0)} (ones={int(tgt_ge8[rows0].sum())}, zeros={len(rows0)-int(tgt_ge8[rows0].sum())})")

# Dump H1 dataset for /tmp/sa_post_rank
def dump_ds(path, bits, rows, target):
    with open(path, "w") as f:
        f.write(f"{len(rows)} {len(bits)}\n")
        for idx in rows:
            m = 0
            for j, b in enumerate(bits):
                if int(b[idx]):
                    m |= 1 << j
            f.write(f"{m} {int(target[idx])}\n")

base = r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_q36_end_main_sub59k\research"
dump_ds(base + r"\pre_h1_102.txt", pre, rows1, tgt_ge8)

# Check Half 0 (rows0): find linear masks == 1 on all 12 k==9 rows and minimize surviving zeros!
X0 = np.column_stack([np.ones(len(rows0), dtype=np.int64)] + [b[rows0] for b in pre])
y0 = tgt_ge8[rows0]
X0_ones = X0[y0 == 1]
X0_zeros = X0[y0 == 0]
# Basis of linear forms that are constant 0 on X0_ones, plus particular solution == 1 on X0_ones
# Solve X0_ones * m = 1 over GF(2)
nvar = X0.shape[1]
cols_pk = [_pack(X0_ones[:, j]) for j in range(nvar)]
basis = {}
nulls = []
for j, w in enumerate(cols_pk):
    m = 1 << j
    while w:
        p = w.bit_length() - 1
        if p not in basis:
            basis[p] = (w, m)
            break
        a, b = basis[p]
        w ^= a
        m ^= b
    else:
        nulls.append(m)
part = 0
z = (1 << len(X0_ones)) - 1
while z:
    p = z.bit_length() - 1
    a, b = basis[p]
    part ^= b
    z ^= a
print(f"H0 linear masks == 1 on all 12 k==9: dim={len(nulls)} ({1<<len(nulls)} masks)")
# Evaluate all masks on X0_zeros
z_vecs = np.array([_pack(X0_zeros[:, j]) for j in range(nvar)], dtype=object)
def eval_pk(m):
    acc = 0
    mm = m
    while mm:
        lsb = mm & -mm
        acc ^= z_vecs[lsb.bit_length() - 1]
        mm ^= lsb
    return acc
part_v = eval_pk(part)
null_vs = [eval_pk(nm) for nm in nulls]
best_z = (999, 0)
# Gray code over 2^len(nulls)
cur_v = part_v
cur_m = part
for g in range(1 << len(nulls)):
    bc = cur_v.bit_count()
    if bc < best_z[0]:
        best_z = (bc, cur_m)
    if g + 1 < (1 << len(nulls)):
        bit = ((g + 1) & -(g + 1)).bit_length() - 1
        cur_v ^= null_vs[bit]
        cur_m ^= nulls[bit]
print(f"H0 best linear mask w2_0: surviving zeros={best_z[0]} (total Q0 rows={12 + best_z[0]}), mask={best_z[1]}")

# Also check if 255-row [k==9] has a 2-mask filter L9a & L9b with very few zeros!
X_all = np.column_stack([np.ones(255, dtype=np.int64)] + pre)
X_all_zeros = X_all[tgt_eq9 == 0]
z_all = [_pack(X_all_zeros[:, j]) for j in range(nvar)]
def eval_all(m):
    acc = 0
    mm = m
    while mm:
        lsb = mm & -mm
        acc ^= z_all[lsb.bit_length() - 1]
        mm ^= lsb
    return acc
# Collect all masks with <= 105 zeros out of 243
all_pv = eval_all(part)
all_nvs = [eval_all(nm) for nm in nulls]
good = []
cur_v = all_pv
cur_m = part
for g in range(1 << len(nulls)):
    bc = cur_v.bit_count()
    if bc <= 102:
        good.append((bc, cur_m, cur_v))
    if g + 1 < (1 << len(nulls)):
        bit = ((g + 1) & -(g + 1)).bit_length() - 1
        cur_v ^= all_nvs[bit]
        cur_m ^= nulls[bit]
good.sort()
print(f"All-255 [k==9]: {len(good)} linear masks with <=102 zeros (best single={good[0][0] if good else None})")
best_pair = (999, 0, 0)
top = good[:250]
for i in range(len(top)):
    vi = top[i][2]
    for j in range(i + 1, len(top)):
        bc = (vi & top[j][2]).bit_count()
        if bc < best_pair[0]:
            best_pair = (bc, top[i][1], top[j][1])
print(f"All-255 [k==9] best pair L9a & L9b: surviving zeros={best_pair[0]} (total rows={12 + best_pair[0]})")

# 3. Dump current POST_Q1 surviving rows (131 rows on 30 vars) AND full post_255.txt + pre_255.txt
q1_v = projection(post, _fi_from_masks(len(post), POST_Q1))
rows_post_cur = np.flatnonzero(q1_v == 1)
print(f"Current POST_Q1 surviving rows: {len(rows_post_cur)}")
dump_ds(base + r"\post_cur_131.txt", post, rows_post_cur, tgt_ge8)
dump_ds(base + r"\post_255.txt", post, np.arange(255), tgt_ge8)
dump_ds(base + r"\pre_255.txt", pre, np.arange(255), tgt_ge8)
