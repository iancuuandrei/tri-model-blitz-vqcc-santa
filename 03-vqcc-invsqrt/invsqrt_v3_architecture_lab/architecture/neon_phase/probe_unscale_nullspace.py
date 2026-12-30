"""Probe unscale's 255 rows (k=7:192, k=8:51, k=9:12) using k=9's exact 19-dim
affine nullspace to test if k=9 or k=8 admits a cheaper rank-1/stump factorization!
"""
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import sys, time, random
import numpy as np

KEY13 = r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_astra_ultra_research_sub55k\work\key13"
sys.path.insert(0, KEY13)

from folded import correction
from exception import adjust_pre_div2
from idle import adjusted
from scale import POST_Q1, _fi_from_masks, projection, cols
from prefix import solve

t0 = time.time()
x255 = np.arange(1, 256, dtype=np.int64)
k_r, q_in, P, D_in, k_orig = adjust_pre_div2(x255)
h_cor = correction()
u255 = 2 * P + h_cor[(P >> 7) + 2048]
y255, r255 = adjusted(q_in, u255, k_r)
v255 = q_in - 128
post = cols(y255, 25) + cols(v255, 3) + cols(r255, 2)
X = np.column_stack([np.ones(255, dtype=np.int64)] + post) # 255 x 31

def pack_arr(arr):
    v = 0
    for i, b in enumerate(arr):
        if int(b) & 1: v |= (1 << i)
    return v

# Compute exact 19-dim nullspace of X[k==9] (12 x 31 over GF(2))
M9 = X[k_orig == 9].astype(np.uint8).copy() # 12 x 31
piv_cols = []
r = 0
for c in range(31):
    piv = -1
    for i in range(r, 12):
        if M9[i, c]: piv = i; break
    if piv < 0: continue
    if piv != r: M9[[r, piv]] = M9[[piv, r]]
    for i in range(12):
        if i != r and M9[i, c]: M9[i] ^= M9[r]
    piv_cols.append(c)
    r += 1
free_cols = [c for c in range(31) if c not in piv_cols]
assert len(free_cols) == 19
# Basis of 19 affine masks (31-bit ints) that evaluate to 0 on ALL 12 rows of k==9!
null_masks = []
null_evals = []
col_pks = [pack_arr(X[:, c]) for c in range(31)]
for fc in free_cols:
    mask = 1 << fc
    ev = col_pks[fc]
    for row_i, pc in enumerate(piv_cols):
        if M9[row_i, fc]:
            mask |= (1 << pc)
            ev ^= col_pks[pc]
    null_masks.append(mask)
    null_evals.append(ev)

m_k9 = pack_arr(k_orig == 9)
m_k8 = pack_arr(k_orig == 8)
m_k7 = pack_arr(k_orig == 7)
q1_val = projection(post, _fi_from_masks(len(post), POST_Q1))
m_e1 = pack_arr(q1_val == 1)
assert all((ev & m_k9) == 0 for ev in null_evals)
print(f"Verified 19-dim nullspace of k==9 (0 on all 12 rows of k==9).")

# Test 1: Find L in nullspace of k==9 maximizing hits on e1 & k7 (69 rows), or e1 & (k7|k8) (120 rows), or ALL k7|k8 (243 rows)!
# Wait: if L=0 on k9, then (1^L)=1 on k9 and (1^L)=0 wherever L=1!
# So we want L to be 1 on AS MANY negative rows as possible, leaving <= ~25 negative rows where L==0!
# Then check if [k==9] is AFFINE on {L==0} -> if YES, [k==9] = (1^L) & L_b is RANK-1 QUADRATIC!!

def search_k9_rank1(neg_mask, name, n_trials=20000):
    rng = random.Random(42)
    best_rem = 999
    hit = None
    # Also check single basis + pairs first, then random combinations in 2^19!
    # Wait: 2^19 = 524,288 — we can evaluate ALL 524,288 using Gray code in 0.2 seconds!!
    ev = 0
    mask = 0
    rem_cands = []
    for i in range(1, 1 << 19):
        bit = (i & -i).bit_length() - 1
        ev ^= null_evals[bit]
        mask ^= null_masks[bit]
        rem = (neg_mask & ~ev).bit_count()
        if rem < best_rem:
            best_rem = rem
        if rem <= 24:
            rem_cands.append((rem, mask, ev))
    print(f"  [{name}] Exhaustive 2^19 scan: min surviving neg rows = {best_rem}, candidates with rem<=24: {len(rem_cands)}")
    rem_cands.sort()
    # Test affine separability on {ev == 0} & (m_k9 | neg_mask) for top candidates!
    tot_mask = m_k9 | neg_mask
    for rem, m_L, ev_L in rem_cands[:200]:
        sub = tot_mask & ~ev_L
        ans = solve([c & sub for c in col_pks], m_k9 & sub)
        if ans is not None:
            hit = (rem, m_L, ans)
            break
    if hit:
        print(f"  *** FOUND RANK-1 [k==9] on {name}! rem={hit[0]}, L={hit[1]}, Lb={hit[2]} ***")
    else:
        print(f"  [{name}] No rank-1 found in top {min(200, len(rem_cands))} low-rem candidates (tested rem up to {rem_cands[min(199,len(rem_cands)-1)][0] if rem_cands else 'none'}).")
    return hit

search_k9_rank1(m_e1 & m_k7, "e1 \\ {k==8} (69 neg vs 12 pos)")
search_k9_rank1(m_e1 & (m_k7 | m_k8), "e1 (120 neg vs 12 pos)")
search_k9_rank1(m_k7 | m_k8, "ALL e (243 neg vs 12 pos)")
print(f"Done in {time.time()-t0:.2f}s")
