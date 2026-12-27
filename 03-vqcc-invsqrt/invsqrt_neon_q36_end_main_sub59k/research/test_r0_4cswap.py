"""Test exact slack on x=4..15 (k=9) for 4 l-CSWAPs and 3 l-CSWAPs in router.py r=0!"""
import sys
sys.path.insert(0, r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_q36_end_main_sub59k\src_v2")
import numpy as np
from angles import fit
from exception import adjust_pre_div2, offset
from folded import correction
from numeric import main, reference
from router import observable as obs5

cur = fit()
d = np.array(cur['delta'], dtype=np.int64)
print(f"Global fit margin = {cur['margin']:,}, worst_x = {cur['worst_x']}, charge = {cur['charge']:.6f}")

x = np.arange(4, 16, dtype=np.int64)
k, q, p, _, _ = adjust_pre_div2(x)
y, _ = main(q, 2 * p + correction()[(p >> 7) + 2048])
target, tol = reference(x)
off = offset(x).astype(np.uint64) << 61

def check_obs(name, w):
    err = ((w.astype(np.uint64) << 28) + off - target).view(np.int64)
    A = (w[:, None] >> np.arange(33)) & 1
    slack = tol - np.abs(err + A @ d)
    print(f"{name:24s}: min_slack = {int(slack.min()):>15,} (global margin = {cur['margin']:,}, ratio = {slack.min()/cur['margin']:.1f}x) worst_x={int(x[slack.argmin()])}")

w5 = obs5(y, k)
check_obs("current (5 l-CSWAPs)", w5)

# 4 l-CSWAPs (i=5,4,3,2):
#   j=8  (g=2, r=0): d[0] = d0 = (y>>3)&1  (instead of d5 = (y>>23)&1)
#   j=12 (g=3, r=0): d[1] = d5 = (y>>23)&1 (instead of d0 = (y>>3)&1)
w4 = w5.copy()
d0 = (y >> 3) & 1
d5 = (y >> 23) & 1
w4 = (w4 & ~(1 << 8)) | (d0 << 8)
w4 = (w4 & ~(1 << 12)) | (d5 << 12)
check_obs("4 l-CSWAPs (j=8,12)", w4)

# 3 l-CSWAPs (i=5,4,3):
#   d becomes [d0, d1, d5, d2, d3, d4] when l=1!
#   g=2 (j=8):  mux(d[2], h:[d[2],d[0]]) -> at k=9: d0 (same as w4)
#   g=3 (j=12): mux(d[3], h:[d[3],d[1]]) -> at k=9: d1 = (y>>7)&1 (instead of d0)
#   g=4 (j=16): mux(d[4], h:[d[4],d[2]]) -> at k=9: d5 = (y>>23)&1 (instead of d1)
#   g=5 (j=20): mux(d[5], h:[d[5],d[3]]) -> at k=9: d2 = (y>>11)&1 (EXACT!)
#   Wait: g=1 (j=4) uses mux(4), g=2 (j=8) at l=1,h=0 needs d1!! With 3 CSWAPs, d[2]=d5 when l=1 -> WRONG for k=3,4!
#   AHA! So 3 CSWAPs breaks k=3,4 unless g=2 ALSO does an extra mux! Let's check 4 l-CSWAPs for ALL k=0..9!
print("\nVerifying 4 l-CSWAPs on ALL k=0..9 (x=1..2000)...")
x2 = np.arange(1, 2000, dtype=np.int64)
k2, q2, p2, _, _ = adjust_pre_div2(x2)
y2, _ = main(q2, 2 * p2 + correction()[(p2 >> 7) + 2048])
w5_2 = obs5(y2, k2)
w4_2 = w5_2.copy()
d0_2 = (y2 >> 3) & 1
d5_2 = (y2 >> 23) & 1
w4_2 = np.where(k2 == 9, (w4_2 & ~(1 << 8)) | (d0_2 << 8), w4_2)
w4_2 = np.where(k2 == 9, (w4_2 & ~(1 << 12)) | (d5_2 << 12), w4_2)
t2, tol2 = reference(x2)
err2 = ((w4_2.astype(np.uint64) << 28) + (offset(x2).astype(np.uint64) << 61) - t2).view(np.int64)
A2 = (w4_2[:, None] >> np.arange(33)) & 1
sl2 = tol2 - np.abs(err2 + A2 @ d)
print(f"x=1..1999 min_slack = {int(sl2.min()):,} at x={int(x2[sl2.argmin()])} (k={int(k2[sl2.argmin()])})")
