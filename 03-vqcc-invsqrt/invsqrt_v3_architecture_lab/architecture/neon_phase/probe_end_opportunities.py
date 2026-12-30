"""Fast falsification probes across key13 END:
1. j=8 at k=9 -> d[0] combined with 0-T alias on j=11 (exact search over all 2048 free alias patterns).
2. unscale (k=7,8,9) affine/shared-intermediate/p2-reuse structure on key13's exact 255 rows.
3. Exact per-gate audit of key13 END.
"""
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import sys
import numpy as np

KEY13 = r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_astra_ultra_research_sub55k\work\key13"
sys.path.insert(0, KEY13)

from angles import fit
from oracle import words
from numeric import reference
from exception import offset, adjust_pre_div2
from router import observable
from folded import correction
from idle import adjusted
from scale import POST_Q1, POST_Q2_STUMP, _mask_eval, _fi_from_masks, projection, cols

cfg = fit()
margin0 = cfg["margin"]
angles = np.array(cfg["angles"], dtype=np.uint64)

# ============================================================================
# PROBE 1: j=8 at k=9 -> d[0] + ALL 2048 free alias patterns on j=11!
# ============================================================================
print("=== PROBE 1: j=8 at k=9 -> d[0] + free 0-T alias on j=11 ===")
x12 = np.arange(4, 16, dtype=np.int64)
k12, q12, p12, u12, y12, _ = words(x12, "root")
assert np.all(k12 == 9)
w0 = observable(y12, k12)
# Remove the existing key13 alias from j=11 to get the bare j=11
existing_extra = ((y12 >> 4) ^ (y12 >> 7) ^ (y12 >> 1) ^ (y12 >> 3)) & 1
w_no_alias = w0 ^ (existing_extra << 11)
# Replace j=8 with d[0] = (y >> 3) & 1
w_j8_no_alias = (w_no_alias & ~(np.int64(1) << 8)) | (((y12 >> 3) & 1) << 8)

target12, tol12 = reference(x12)

def eval_12(w):
    ph = np.zeros(len(x12), dtype=np.uint64)
    for i in range(36):
        bit = ((w >> i) & 1).astype(np.uint64)
        ph += (angles[i] if i < 33 else np.uint64(1 << (28 + i))) * bit
    ph += offset(x12).astype(np.uint64) << 61
    err = (ph - target12).view(np.int64)
    return err, tol12 - np.abs(err)

err_base, sl_base = eval_12(w_j8_no_alias)
err_flip, sl_flip = eval_12(w_j8_no_alias ^ (np.int64(1) << 11))

print("Required j=11 toggle per x=4..15 (under j=8 -> d[0], ZERO angle changes):")
req_mask = 0
forced_mask = 0
for i in range(12):
    ok0 = sl_base[i] > margin0
    ok1 = sl_flip[i] > margin0
    status = "BOTH" if (ok0 and ok1) else ("MUST_0" if ok0 else ("MUST_1" if ok1 else "IMPOSSIBLE"))
    if ok0 and not ok1:
        forced_mask |= (1 << i)
    elif ok1 and not ok0:
        forced_mask |= (1 << i)
        req_mask |= (1 << i)
    print(f"  x={x12[i]:2d}: sl(alias=0)={sl_base[i]:14d}  sl(alias=1)={sl_flip[i]:14d}  -> {status}")

# Build the exact 12-row entry (first) and exit (unfirst) parity spaces on k=9 (a=1, b=0)!
# In first() at k=9 (a=1, b=0, b'=1):
# Before first(): u=Y0, v=Y1, x=Y2, y=Y3 (in group g=0..5, offset 4*g)
# 1) cx(u,x); cx(v,y) -> x=Y0^Y2, y=Y1^Y3
# 2) ccx(b', x, u) -> u_after = Y0 ^ b'*(Y0^Y2) = Y2 (at k=9); difference = b'*(Y0^Y2) = Y0^Y2 (at k=8 also Y0^Y2! Wait: b'=1 at k=8 too!)
#    So cswap(a, u, v) has difference a*(u^v) = 0 at k=8 (a=0) and u^v = Y2^Y1 at k=9 (a=1)!
#    And (a^b)*y: before ccx(a^b', y, v): v=Y1; after: v'=Y1^(a^b')*(Y1^Y3). At k=8 (a=0,b=0): a^b'=1 -> v'=Y3. At k=9 (a=1,b=0): a^b'=0 -> v'=Y1.
#    Adding cx(v, alias) before and xor(alias, v, y) after adds (v ^ v' ^ y) = (1 ^ a ^ b') * y = (a ^ b) * y!
#    At k=8: a^b = 0 -> 0! At k=9: a^b = 1 -> y = Y1^Y3!
#    Plus initial cx(a, alias) adds a (0 at k=8, 1 at k=9)!
# And in unfirst() at k=9 (a=1, b=0, h=1) and k=8 (a=0, b=0, h=1):
# At entry to unfirst() (after switch()):
#   For k=8 (a=0, b=0): u=Y0, v=Y1, x=Y0^Y2, y=Y1^Y3
#   For k=9 (a=1, b=0): u=Y3, v=Y0, x=Y0^Y2, y=Y1^Y3
# Wait: unfirst() does per group:
#   1) cswap(a, u, v): cz(h, u) before & after adds h * a * (u ^ v) = 0 at k=8, (Y3^Y0) at k=9!
#   2) ccx(a^b, y, v): cz(h, v) before & after adds h * (a^b) * y = 0 at k=8, (Y1^Y3) at k=9!
#   3) ccx(b, x, u): b=0 at k=8 and k=9 -> 0 at both!
#   Plus static cz(h, a) adds h * a = 0 at k=8, 1 at k=9!
def pack12(arr):
    v = 0
    for i in range(12):
        if int(arr[i]) & 1:
            v |= (1 << i)
    return v

in_gens = [("a", pack12(np.ones(12, dtype=int)))]
for g in range(6):
    y0 = (y12 >> (4*g + 0)) & 1
    y1 = (y12 >> (4*g + 1)) & 1
    y2 = (y12 >> (4*g + 2)) & 1
    y3 = (y12 >> (4*g + 3)) & 1
    # cswap(a, u, v) in first(): u=Y2, v=Y1 at k=9 -> u^v = Y1^Y2
    in_gens.append((f"first_cswap_g{g}", pack12(y1 ^ y2)))
    # second_ctrl in first(): (a^b)*(Y1^Y3) -> Y1^Y3
    in_gens.append((f"first_sec_g{g}", pack12(y1 ^ y3)))

out_gens = [("h*a", pack12(np.ones(12, dtype=int)))]
for g in range(6):
    y0 = (y12 >> (4*g + 0)) & 1
    y1 = (y12 >> (4*g + 1)) & 1
    y2 = (y12 >> (4*g + 2)) & 1
    y3 = (y12 >> (4*g + 3)) & 1
    # cswap(a, u, v) in unfirst(): u=Y3, v=Y0 at k=9 -> u^v = Y0^Y3
    out_gens.append((f"unfirst_cswap_g{g}", pack12(y0 ^ y3)))
    # ccx(a^b, y, v) in unfirst(): (a^b)*y = Y1^Y3
    out_gens.append((f"unfirst_sec_g{g}", pack12(y1 ^ y3)))

def span_set(gens):
    # Return dict: bitmask12 -> shortest generator subset
    best = {0: ()}
    for idx, (nm, vec) in enumerate(gens):
        for k_v, comb in list(best.items()):
            nv = k_v ^ vec
            nc = comb + (nm,)
            if nv not in best or len(nc) < len(best[nv]):
                best[nv] = nc
    return best

sp_in = span_set(in_gens)
sp_out = span_set(out_gens)
common = set(sp_in) & set(sp_out)
print(f"\n|span(in)|={len(sp_in)}, |span(out)|={len(sp_out)}, |common|={len(common)}")

hits = []
for m in sorted(common):
    if (m & forced_mask) == req_mask:
        # Compute exact min slack on x=4..15
        bits = np.array([(m >> i) & 1 for i in range(12)], dtype=np.int64)
        _, sl = eval_12(w_j8_no_alias ^ (bits << 11))
        msl = int(sl.min())
        if msl > margin0:
            hits.append((len(sp_in[m]) + len(sp_out[m]), -msl, m, sp_in[m], sp_out[m], msl))

hits.sort()
print(f"VALID FREE 0-T ALIAS HITS FOR j=8->d[0]: {len(hits)}")
for h in hits[:8]:
    cost_ops, _, m, cin, cout, msl = h
    toggled = [int(x12[i]) for i in range(12) if (m >> i) & 1]
    print(f"  ops={cost_ops:2d} min_slack={msl:14d} ({msl/margin0:.0f}x) toggled_x={toggled}")
    print(f"    IN : {cin}")
    print(f"    OUT: {cout}")

# ============================================================================
# PROBE 2: unscale (255 rows of k>=7) on key13!
# ============================================================================
print("\n=== PROBE 2: unscale 255 rows (k=7,8,9) ===")
x255 = np.arange(1, 256, dtype=np.int64)
k_r, q_in, P, D_in, k_orig = adjust_pre_div2(x255)
h_cor = correction()
u255 = 2 * P + h_cor[(P >> 7) + 2048]
y255, r255 = adjusted(q_in, u255, k_r)
v255 = q_in - 128
post = cols(y255, 25) + cols(v255, 3) + cols(r255, 2)
X_post = np.column_stack([np.ones(255, dtype=np.int64)] + post) # 255 x 31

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

m_ge8 = (k_orig >= 8)
m_eq8 = (k_orig == 8)
m_eq9 = (k_orig == 9)
print(f"Counts: k>=7: {len(x255)}, k>=8: {m_ge8.sum()}, k==8: {m_eq8.sum()}, k==9: {m_eq9.sum()}")
print(f"Affine rank (31 cols) on k>=8 (63 rows): {gf2_rank(X_post[m_ge8])}")
print(f"Affine rank (31 cols) on k==8 (51 rows): {gf2_rank(X_post[m_eq8])}")
print(f"Affine rank (31 cols) on k==9 (12 rows): {gf2_rank(X_post[m_eq9])}")
print(f"Is p2=[k==9] affine on k>=8 (63 rows)? {in_colspan(X_post[m_ge8], m_eq9[m_ge8].astype(np.int64))}")

# Check if p2=[k==9] is affine in (X_post, t1_stump, t0_stump) on k>=8!
L0_b, w2_m, L0_m, La_m, Lb_m = POST_Q2_STUMP
t1_val = _mask_eval(X_post, L0_m) ^ (_mask_eval(X_post, La_m) & _mask_eval(X_post, Lb_m))
t0_val = _mask_eval(X_post, L0_b) ^ (_mask_eval(X_post, w2_m) & t1_val)
q1_val = projection(post, _fi_from_masks(len(post), POST_Q1))
print(f"Check POST_Q1 & t0 == [k>=8]: {np.array_equal(q1_val & t0_val, m_ge8.astype(int))}")
print(f"Is p2=[k==9] affine in (X_post, t1) on k>=8? {in_colspan(np.column_stack([X_post, t1_val])[m_ge8], m_eq9[m_ge8].astype(np.int64))}")
print(f"Is p2=[k==9] affine in (X_post, t0) on k>=8? {in_colspan(np.column_stack([X_post, t0_val])[m_ge8], m_eq9[m_ge8].astype(np.int64))}")
print(f"Is p2=[k==9] affine in (X_post, t1, t0) on k>=8? {in_colspan(np.column_stack([X_post, t1_val, t0_val])[m_ge8], m_eq9[m_ge8].astype(np.int64))}")
# Check if q1's product alone helps p2 on k>=8 (q1 is 1 on all k>=8, so q1 itself is constant 1; what about its factors?)
L0_1, A1, B1 = POST_Q1
q1_prod = _mask_eval(X_post, A1) & _mask_eval(X_post, B1)
print(f"Is p2=[k==9] affine in (X_post, q1_prod) on k>=8? {in_colspan(np.column_stack([X_post, q1_prod])[m_ge8], m_eq9[m_ge8].astype(np.int64))}")

# Check if ANY single affine hyperplane L1 on k>=7 makes g=[k>=8] affine on {L1==0}
# Equivalently, check on k==8 vs k==7, or check if there is a vector in nullspace of X_post[m_ge8]
# Wait: rank is 31 on 63 rows, so NO affine form vanishes on all 63 rows!
# What about affine forms vanishing on k==9 (12 rows)? Dimension of nullspace = 31 - rank(X_post[m_eq9])!
# What about affine forms vanishing on k==8 (51 rows)?
print(f"Nullspace dim of X_post on k==8: {31 - gf2_rank(X_post[m_eq8])}")
print(f"Nullspace dim of X_post on k==9: {31 - gf2_rank(X_post[m_eq9])}")
