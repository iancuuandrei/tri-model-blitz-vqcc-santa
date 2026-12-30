# SPDX-License-Identifier: Apache-2.0
"""Step 3 prep: Analyze exact algebraic structure of LIFT (gamma from (c0,c1,Z1..Z7))
and RECOVER (c1 from (T_new, L_new, U0))!"""
import os, sys
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "architecture" / "council58"))
sys.path.insert(0, str(ROOT / "architecture" / "council58" / "engine"))
sys.path.insert(0, str(ROOT / "architecture" / "neon58_short"))
import short_audit as SA

t, sq, c3 = SA.formula(0)
c3c = np.minimum(c3, 60)
H = (sq + c3c + 1) >> 1
Z = [None, (t < 0).astype(np.int64)] + [((~t) >> (14 - i)) & 1 for i in range(2, 15)]

# Compute D_hi / 256 = sum_{i+j<=8} (Z[i]^Z[j]) << (8 - i - j)
# Depends ONLY on Z[1..7] = T[7..13]!
D_hi = np.zeros_like(t)
for i in range(1, 8):
    for j in range(i + 1, 8):
        if i + j <= 8:
            D_hi += (Z[i] ^ Z[j]) << (8 - i - j)

# Check ALL 2^20 values of P = 64*T + L:
all_T = np.repeat(t, 64)
all_L = np.tile(np.arange(64, dtype=np.int64), len(t))
all_H = np.repeat(H, 64)
all_delta = (all_L + all_H) >> 6
all_gamma = 64 - all_delta
all_Dhi = np.repeat(D_hi, 64)

# For each of the 128 buckets of top 7 bits of T (Z1..Z7 = (T+8192)>>7):
top7 = (all_T + 8192) >> 7
diff = all_gamma - all_Dhi  # = c_low in [0..5]
mn = np.full(128, 10**9); mx = np.full(128, -10**9)
np.minimum.at(mn, top7, diff); np.maximum.at(mx, top7, diff)
print("=== Per-bucket (Z1..Z7) min & max of c_low = gamma - D_hi/256 (ALL 2^20 P!) ===")
print("  min(c_low) per bucket range:", mn.min(), mn.max())
print("  max(c_low) per bucket range:", mx.min(), mx.max())
print("  max span (mx - mn) across all 128 buckets:", (mx - mn).max())
print("  buckets with span == 3:", int(np.sum((mx - mn) == 3)), "span == 2:", int(np.sum((mx - mn) == 2)), "span <= 1:", int(np.sum((mx - mn) <= 1)))

# WAIT A SECOND!! Look at mn[top7] (the lower bound of c_low for each Z1..Z7)!
# If we have a simple algebraic predictor p_low(Z1..Z7) such that
#   0 <= gamma - (D_hi/256 + p_low(Z1..Z7)) <= 3   FOR ALL 2^20 INPUTS P!!
# THEN:
#   let rem = gamma - (D_hi/256 + p_low) in {0, 1, 2, 3} (ONLY 2 BITS!!)
#   Because rem in {0, 1, 2, 3}, rem IS LITERALLY:
#     rem = (gamma - (D_hi/256 + p_low)) mod 4 = ((c0 + 2*c1) - (D_hi/256 + p_low)) mod 4!!
#   AND THEREFORE:
#     gamma = (D_hi/256 + p_low) + ((c0 + 2*c1 - (D_hi/256 + p_low)) mod 4)!!
#   WHICH MEANS YOU JUST REPLACE THE LOW 2 BITS OF (D_hi/256 + p_low) BY (c0, c1) AND ADD 4 IF (c0,c1) < low2(D_hi/256 + p_low)!!
# OH!! MY!! GOD!! CHECK IF mn[0..127] IS A SUPER SIMPLE FUNCTION OF Z1..Z7 (E.G. CONSTANT 2 OR LINEAR IN Z1..Z7)!!
print("\nExact mn[0..127] (min c_low per top7 bucket):")
for r in range(8):
    print(f"  top7={16*r:3d}..{16*r+15:3d}: mn={mn[16*r:16*r+16].tolist()}")
    print(f"               mx={mx[16*r:16*r+16].tolist()}")

# Check if a TINY predictor p_low(Z1..Z7) satisfies mn <= p_low and mx <= p_low + 3 for ALL 128 buckets!
# Necessary condition: mx - mn <= 3 (ALREADY TRUE: max span = 3!!).
# Even simpler: check if p_low = constant works? No, mn goes from -1 to 3? Let's check!
# Check on LEGAL DOMAIN p0.npy too!
db = np.load(ROOT / "architecture" / "council58" / "p0.npy", mmap_mode="r")
p = db["p"].astype(np.int64); pt = p >> 6; pL = p & 63
pH = H[pt + 8192]; p_delta = (pL + pH) >> 6; p_gamma = 64 - p_delta
p_Dhi = D_hi[pt + 8192]; p_top7 = (pt + 8192) >> 7
p_diff = p_gamma - p_Dhi
mn_l = np.full(128, 10**9); mx_l = np.full(128, -10**9)
np.minimum.at(mn_l, p_top7, p_diff); np.maximum.at(mx_l, p_top7, p_diff)
print("\n=== ON LEGAL DOMAIN (3,133,452 inputs) ===")
print("  min(c_low):", mn_l.min(), "max(c_low):", mx_l.max(), "max span:", (mx_l - mn_l).max())
print("  Can CONSTANT p_low work on legal domain? Need mx_l.max() - mn_l.min() <= 3 -> actual:", mx_l.max() - mn_l.min())

# Check: what is the simplest function p_low(top7) such that mn <= p_low <= mx and mx - p_low <= 3?
# Valid range for p_low[b] is [mx[b] - 3, mn[b]]!!
lo_req = mx - 3
hi_req = mn
assert np.all(lo_req <= hi_req), "No valid p_low exists!"
print("  Valid p_low[b] interval [mx-3, mn] on ALL 2^20: min(lo_req)=", lo_req.min(), "max(hi_req)=", hi_req.max())
# Check how many bits of top7 are needed to separate lo_req and hi_req!
# Note top7 = (s_flip << 6) | top6, where for t<0, s=1 (top7 in 0..63); for t>=0, s=0 (top7 in 64..127)!
# Express in terms of folded magnitude M6 = (mag >> 7) in 0..63 and sign s = (t < 0)!
b_arr = np.arange(128)
s_b = (b_arr < 64).astype(np.int64)
m6_b = np.where(b_arr < 64, 63 - b_arr, b_arr - 64)
# Check simple affine/threshold functions of (s_b, m6_b)!
for expr_name, pred in [
    ("const 2", np.full(128, 2)),
    ("1 + s",   1 + s_b),
    ("2 + (m6<32)?", 2 - ((m6_b >= 48) & (1 - s_b)).astype(np.int64) + ((m6_b >= 48) & s_b).astype(np.int64)),
    ("1 + s + (m6<32)", 1 + s_b + (m6_b < 32).astype(np.int64)),
    ("2 - (1-2s)*(m6>>5)", 2 - (1 - 2*s_b) * (m6_b >> 5)),
    ("2 - (1-2s)*(m6>=48)", 2 - (1 - 2*s_b) * (m6_b >= 48)),
    ("2 - (1-2s)*(m6>=40)", 2 - (1 - 2*s_b) * (m6_b >= 40)),
    ("1 + (m6<48) + s*(m6>=48)", 1 + (m6_b < 48).astype(np.int64) + s_b * (m6_b >= 48).astype(np.int64)),
    ("2 - (~s)*(m6>>5) + s*(m6>=48)", 2 - (1-s_b)*(m6_b>>5) + s_b*(m6_b>=48)),
]:
    bad_all = int(np.sum((pred < lo_req) | (pred > hi_req)))
    bad_leg = int(np.sum((pred < mx_l - 3) | (pred > mn_l)))
    print(f"  p_low = {expr_name:32s}: bad_all20={bad_all:3d}, bad_legal={bad_leg:3d}")

# Print exact [lo_req, hi_req] sorted by (s, m6) where constant 2 fails!
bad2 = np.flatnonzero((2 < lo_req) | (2 > hi_req))
print(f"\nBuckets where constant p_low=2 fails (count={len(bad2)}):")
for bi in bad2:
    print(f"  b={bi:3d} (s={s_b[bi]}, m6={m6_b[bi]:2d}): req=[{lo_req[bi]}, {hi_req[bi]}], actual=[{mn[bi]}, {mx[bi]}], leg=[{mn_l[bi]}, {mx_l[bi]}]")