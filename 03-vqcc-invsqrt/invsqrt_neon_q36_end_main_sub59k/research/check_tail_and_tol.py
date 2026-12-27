# SPDX-License-Identifier: Apache-2.0
"""Check: 1) tol(x) at k=0 vs 2^28 (why 32-rot fails); 2) BM_TAIL j=6 low=1 / j=5 low=1 LP margins!"""
import numpy as np
from numeric import frontend, reference, main
from folded import correction
from exception import adjust, offset
from router import observable
from angles import WITNESS, fit

base = fit()
# Check tol(x) across k=0..9:
xs = np.array([1, 2, 3, 4, 15, 16, 63, 64, 183, 255, 256, 698, 1024, 65536, 1048576, 2000000, 3133452], dtype=np.int64)
t, tol = reference(xs)
k, q, p = adjust(xs, *frontend(xs))
print('=== tol(x) vs 2^(28+k) ===')
for xi, ki, toli in zip(xs, k, tol):
    lsb = 1 << (28 + int(ki))
    print(f'  x={int(xi):7d} k={int(ki)} tol={int(toli):>13d}  2^(28+k)={lsb:>13d}  tol/lsb={toli/lsb:.3f}')

# Check BM_TAIL with j=6 low=1 (saves 2 T!!), or j=6,7 skipping cin, on WITNESS + 100k sample!
def main_variant(q, u, j6_low=0, j7_no_cin=False):
    d = 2 * q + 1
    a = (1 << 27) + u
    h = a // (2 * d)
    v = a - (2 * h + 1) * d
    y = 2 * h + (v >= 0).astype(np.int64)
    ref = np.zeros_like(v)
    for j in range(1, 8):
        s = (v < 0).astype(np.int64)
        hi = (d >> (j - 1)) & 1
        low_b = (d >> max(0, j - 2)) & 1
        if j == 2: ref = s.copy()
        if j == 1: c = s
        elif j == 2: c = 1 - s
        elif j < 5: c = np.where(s == ref, low_b, hi)
        elif j == 5: c = hi | (s ^ ref ^ low_b)
        elif j == 6: c = hi
        else: c = (d >> 7) & 1 if not j7_no_cin else np.zeros_like(s)
        pos = 1 if (j == 7 or (j == 6 and j6_low)) else 0
        # signword(x, 10-j):
        val = v - (1 - 2 * s) * (((d >> (j + pos)) + c) << pos)
        b = 1 << (10 - j - 1)
        v = ((val + b) & (2 * b - 1)) - b
        y = y * 2 + (v >= 0).astype(np.int64)
    return y

rng = np.random.default_rng(123)
x_test = np.unique(np.r_[np.array(WITNESS, np.int64), np.arange(1, 2000, dtype=np.int64), rng.integers(1, 3133453, 80000)])
k_t, q_t, p_t = adjust(x_test, *frontend(x_test))
u_t = 2 * p_t + correction()[(p_t >> 7) + 2048]
t_t, tol_t = reference(x_test)
for nm, kw in [('baseline', {}), ('j6_low=1 (-2 T!)', dict(j6_low=1)), ('j7_no_cin (-2 T!)', dict(j7_no_cin=True))]:
    y_t = main_variant(q_t, u_t, **kw)
    w_t = observable(y_t, k_t)
    A_t = (w_t[:, None] >> np.arange(33)) & 1
    e_t = ((w_t.astype(np.uint64) << 28) + (offset(x_test).astype(np.uint64) << 61) - t_t).view(np.int64)
    slack = tol_t - np.abs(e_t + A_t @ np.array(base['delta'], dtype=np.int64))
    print(f'  {nm:20s}: min_slack (w/ #44 delta) = {int(slack.min()):>13d}, fails = {int(np.sum(slack <= 0))}')
