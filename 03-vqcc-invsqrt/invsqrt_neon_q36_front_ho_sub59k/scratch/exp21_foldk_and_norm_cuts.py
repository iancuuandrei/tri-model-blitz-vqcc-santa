"""Scratch Exp 21:
  Part A: Can we ELIMINATE `special_x4` (-2.00 T in FOLD_K!) by testing ALL 2-bit / 3-bit CODEs on D[0..2]
          for (k=7, 8, 9) in work_cr?
  Part B: Can we SLASH `FOLD_K` `eval_split_tree_into` (8.0 T -> 5-6 T = -2 to -3 T!) by searching for:
          - a 2-T Half 0 (1 hyperplane w2_0 leaving <= 25 points of k=7 -> linearly separable, 0 w3_01 AND!)
          - a 3-T Half 1 (zero-leaf hyperplane w2_1 on Half 1!)
          - OR a smaller balanced PRE_FI witness!
  Part C: Check `RECOVER` (`carry_pair` = 8.5 T) — can we synthesize a <= 6-7 T `RECOVER` circuit?
"""
import sys, random
from pathlib import Path
import numpy as np

WCR = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_q36_front_ho_sub59k\work_cr")
sys.path.insert(0, str(WCR))

from numeric import M, main as main_cr, reference
from folded import correction
from router import observable
from exception import offset
from norm_root import SMALL_N

# ==============================================================================
# PART A: TEST ALL CODE=(c7, c8, c9) IN {0..7}^3 (DISTINCT!) TO KILL `special_x4` (-2.00 T!)
# ==============================================================================
print("=== PART A: SEARCH FOR ZERO-PATCH PRE-DIV2 CODE (KILL special_x4 -> -2.00 T!) ===")
x255 = np.arange(1, 256, dtype=np.int64)
k0, _, q0, dr0 = M.norm_root(x255)
q_in = q0.copy(); dr_in = dr0.copy(); k_r = k0.copy()
_, _, q3, dr3 = M.norm_root(np.array(SMALL_N, dtype=np.int64))
for j in range(1, 4):
    k_r[j-1] = 8; q_in[j-1] = q3[j-1]; dr_in[j-1] = dr3[j-1]
s1, _ = M.div1(q_in, dr_in)
D_raw = M.div2_dividend(s1, np.zeros_like(k_r))
h_cor = correction()
tv255, tt255 = reference(x255)
# Load current angles from angles.py!
from angles import fit as angles_fit
af = angles_fit()
deltas = np.array(af['delta'], dtype=np.int64)
# Note: offset(x) WITHOUT x=4 patch: x=1->7, x=2->4, x=3->3, else 0!
off_no4 = np.where(x255 == 1, 7, np.where(x255 == 2, 4, np.where(x255 == 3, 3, 0)))

# Test all (c8, c9) in {1..7}^2 with c8 != c9 (c7 = 0 so k=7 is untouched -> ALL x>=64 100% IDENTICAL!!):
good_codes = []
for c8 in range(1, 8):
    for c9 in range(1, 8):
        if c8 == c9: continue
        code = np.array([0, c8, c9], dtype=np.int64)
        D_in = D_raw ^ code[np.maximum(0, k_r - 7)]
        z, _ = M.div2(q_in, D_in)
        _, P = M.quotient(z)
        u = 2 * P + h_cor[(P >> 7) + 2048]
        # Check no overflow and sign preservation on ALL x=1..255!
        if np.any((u >= 524288) | (u < -524288) | ((u ^ P) < 0)):
            continue
        # Check distinctness of (q_in, D_in) across x=1..255!
        if len(set(zip(q_in.tolist(), D_in.tolist()))) != 255:
            continue
        y, r = main_cr(q_in, u)
        if np.any((y < (1 << 25)) | (y >= (1 << 26))):
            continue
        # Check distinctness of (y, q&7, r&3) across x=1..255 (needed for POST classifier)!
        if len(set(zip(y.tolist(), (q_in & 7).tolist(), (r & 3).tolist()))) != 255:
            continue
        w = observable(y, k_r)
        # Check EXACT error against reference WITH EXISTING ANGLES (zero angle change!!)!
        phase = (w.astype(np.uint64) << 28) + (off_no4.astype(np.uint64) << 61)
        for j, dj in enumerate(deltas):
            phase += (((w >> j) & 1) * dj).astype(np.uint64)
        err = np.abs((phase - tv255).view(np.int64))
        slack = tt255 - err
        min_sl = int(slack.min())
        max_rat = float(np.max(err / tt255))
        if min_sl >= af['margin']:
            good_codes.append((min_sl, max_rat, (0, c8, c9), (c8.bit_count(), c9.bit_count())))
            print(f"  JACKPOT ZERO-PATCH CODE=(0,{c8},{c9})! min_slack_255={min_sl} (>= {af['margin']}!) max_ratio={max_rat:.6f} (0 angle change!)")
        elif min_sl > 0:
            print(f"  passing CODE=(0,{c8},{c9}): min_slack_255={min_sl} max_ratio={max_rat:.6f}")

if not good_codes:
    print("  No 3-bit code passed with existing angles — checking individual x=1..63 failures for c8,c9 in 1..7!")
    for c8 in range(1, 8):
        for c9 in range(1, 8):
            if c8 == c9: continue
            code = np.array([0, c8, c9], dtype=np.int64)
            D_in = D_raw ^ code[np.maximum(0, k_r - 7)]
            z, _ = M.div2(q_in, D_in); _, P = M.quotient(z)
            u = 2 * P + h_cor[(P >> 7) + 2048]
            ov = np.flatnonzero((u >= 524288) | (u < -524288) | ((u ^ P) < 0))
            if len(ov): continue
            y, r = main_cr(q_in, u)
            w = observable(y, k_r)
            phase = (w.astype(np.uint64) << 28) + (off_no4.astype(np.uint64) << 61)
            for j, dj in enumerate(deltas):
                phase += (((w >> j) & 1) * dj).astype(np.uint64)
            err = np.abs((phase - tv255).view(np.int64))
            bad = np.flatnonzero(err >= tt255)
            if len(bad) <= 2:
                print(f"    near CODE=(0,{c8},{c9}): bad_x={(bad+1).tolist()}, max_rat={float(np.max(err/tt255)):.5f}")

# ==============================================================================
# PART B: SEARCH FOR SMALLER `FOLD_K` SPLIT TREE (TARGET <= 5-6 T INSTEAD OF 8 T!)
# ==============================================================================
print("\n=== PART B: SEARCH FOR 2-T HALF-0 / 3-T HALF-1 ON CURRENT work_cr PRE DATA ===")
from scale import cols, _pack, _mask_eval, _fi_from_masks, projection, PRE_FI
from exception import adjust_pre_div2
kr, qi, P_, D_in, k_orig = adjust_pre_div2(x255)
v_in = qi - 128
pre = cols(D_in & ((1 << 18) - 1), 18) + cols(v_in, 7)
X_mat = np.column_stack([np.ones(255, dtype=np.int64)] + pre)  # 255 x 26
fi = _fi_from_masks(len(pre), PRE_FI)
hi = projection(pre, fi)
target = (k_orig >= 8).astype(np.int64)

# Check Half 0 (hi == 0: 12 rows of k==9, 114 rows of k==7):
# Find ALL linear forms vanishing on all 12 rows of k==9 (nullspace of X_k9 has dim >= 14)!
Xh0, yh0 = X_mat[hi == 0], target[hi == 0]
Xk9 = Xh0[yh0 == 1]   # 12 x 26
Xk7_0 = Xh0[yh0 == 0] # 114 x 26
print(f"  Half 0: {len(Xk9)} positive (k==9), {len(Xk7_0)} negative (k==7)")

# Compute exact GF(2) nullspace of Xk9 (all masks m such that Xk9 @ m == 0 mod 2):
def gf2_nullspace(M):
    R = [sum(int(M[i, j]) << j for j in range(M.shape[1])) for i in range(M.shape[0])]
    nb = M.shape[1]
    piv = {}
    for r in R:
        while r:
            p = r.bit_length() - 1
            if p not in piv: piv[p] = r; break
            r ^= piv[p]
    # Back-substitute to RREF
    for p in sorted(piv.keys()):
        for q in sorted(piv.keys()):
            if q > p and ((piv[q] >> p) & 1):
                piv[q] ^= piv[p]
    free = [j for j in range(nb) if j not in piv]
    ns = []
    for f in free:
        vec = 1 << f
        for p, row in piv.items():
            if (row >> f) & 1:
                vec |= 1 << p
        ns.append(vec)
    return ns

ns9 = gf2_nullspace(Xk9)
print(f"  Nullspace dim of Xk9: {len(ns9)} (search space 2^{len(ns9)} = {1<<len(ns9)})")
# Wait: remember we want w2_0 = 1 on ALL k==9 (`w2_0` = 1 ^ (nullspace vector)!)
# So `l2_0 = 1 ^ (Xk7_0 @ null_vec)` -> we want `l2_0 == 1` on as FEW rows of Xk7_0 as possible!
# That means we want `Xk7_0 @ null_vec == 1` on as MANY rows of Xk7_0 as possible (max Hamming weight of Xk7_0 @ v)!
# Pack Xk7_0 columns!
n7_0 = len(Xk7_0)
ns_evals = []
for v in ns9:
    ev = _mask_eval(Xk7_0, v)
    ns_evals.append(int.from_bytes(np.packbits(ev.astype(np.uint8), bitorder='little'), 'little'))
# Enumerate ALL 2^len(ns9) combinations using Gray code!
from prefix import solve as gf2_solve
best_rem = 999; best_mask = 0; two_t_hits = []
cur_ev = 0; cur_m = 0
for step in range(1, 1 << len(ns9)):
    b = (step & -step).bit_length() - 1
    cur_ev ^= ns_evals[b]
    cur_m ^= ns9[b]
    # Remaining k==7 rows where l2_0 == 1 (i.e. null_vec == 0):
    rem = n7_0 - cur_ev.bit_count()
    if rem < best_rem:
        best_rem = rem; best_mask = cur_m ^ 1
    if rem <= 22:
        # Check if linearly separable from Xk9!! (1-AND Half 0 -> 2 T total instead of 3 T!!)
        l2 = _mask_eval(Xh0, cur_m ^ 1)
        Xq, yq = Xh0[l2 == 1], yh0[l2 == 1]
        cols_pk = [_pack(Xq[:, j]) for j in range(Xq.shape[1])]
        ans = gf2_solve(cols_pk, _pack(yq))
        if ans is not None:
            two_t_hits.append((rem, cur_m ^ 1, ans))
            if len(two_t_hits) <= 3:
                print(f"  *** 2-T HALF-0 HIT!! rem_k7={rem}, w2_0={cur_m^1}, lin_sep={ans} (SAVES -1.00 T IN FOLD_K!!) ***")
print(f"  Half 0 scan complete: min rem_k7={best_rem}, total 2-T hits={len(two_t_hits)}")

# Also check Half 1 (hi == 1: 51 rows of k==8, 78 rows of k==7) for a ZERO-LEAF (3-T Half 1 -> -1.00 T!!):
Xh1, yh1 = X_mat[hi == 1], target[hi == 1]
Xk8 = Xh1[yh1 == 1]   # 51 x 26
Xk7_1 = Xh1[yh1 == 0] # 78 x 26
ns8 = gf2_nullspace(Xk8)
print(f"  Half 1: {len(Xk8)} positive (k==8), {len(Xk7_1)} negative (k==7), nullspace(Xk8) dim = {len(ns8)}")
if ns8:
    for v in ns8:
        ev = _mask_eval(Xk7_1, v)
        print(f"    ns8 vec hits {int(np.sum(ev))}/{len(Xk7_1)} of k7_1")
# ALSO check if a DIFFERENT rank-1 witness `fi` (separating k==8 from k==9 on x=1..63!) gives a 2-T Half 0 OR 3-T Half 1!
