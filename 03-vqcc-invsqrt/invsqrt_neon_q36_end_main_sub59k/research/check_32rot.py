# SPDX-License-Identifier: Apache-2.0
"""Check 32-rot and 33-rot error budgets and BM_TAIL rounding potential."""
import numpy as np
from oracle import words
from numeric import reference, frontend, main
from router import observable
from exception import offset, adjust
from folded import correction
from scipy.optimize import linprog

N = 3133452
# Check exact error of y<<k vs target for k=0 (x >= 1048576) and all x
worst_abs = 0
worst_ratio = 0.0
worst_x = 0
# Also check ideal rounding of (2^34 + 2^7 * u) / d vs current main(q, u)
max_tail_err = 0
for i in range(0, N, 131072):
    x = np.arange(i+1, min(i+131072, N)+1, dtype=np.int64)
    k, q, p, u, y, r = words(x, 'root')
    d = 2*q + 1
    # Exact rounded y_ideal = round((2^34 + 128*u) / d)
    num = ((1<<27) + u) << 7
    y_ideal = (2*num + d) // (2*d)
    diff_y = y - y_ideal
    if np.abs(diff_y).max() > max_tail_err:
        max_tail_err = int(np.abs(diff_y).max())
    tar, tol = reference(x)
    for label, yy in [('curr', y), ('ideal', y_ideal)]:
        w = observable(yy, k)
        err = ((w.astype(np.uint64)<<28) + (offset(x).astype(np.uint64)<<61) - tar).view(np.int64)
        # Check residual error after subtracting (w & 1) << 28 (32-rot nominal)
        if i == 0 and label == 'curr':
            pass
    if i == 0:
        d_hist = {}
    for dv in np.unique(diff_y):
        d_hist[int(dv)] = d_hist.get(int(dv), 0) + int((diff_y == dv).sum())

print('diff_y = y_curr - y_ideal histogram:', sorted(d_hist.items()))
# Check worst ratio with ideal rounded y vs current y on k=0..10
for label in ['curr', 'ideal', 'ideal_even_round']:
    min_sl_33 = 1<<62
    min_sl_32 = 1<<62
    wx33 = wx32 = 0
    for i in range(0, N, 131072):
        x = np.arange(i+1, min(i+131072, N)+1, dtype=np.int64)
        k, q, p, u, y, r = words(x, 'root')
        d = 2*q + 1
        num = ((1<<27) + u) << 7
        if label == 'curr':
            yy = y
        elif label == 'ideal':
            yy = (2*num + d) // (2*d)
        else:
            # round to nearest multiple of 2 (eliminating bit 0 for k=0!)
            yy = ((num + d) // (2*d)) * 2
        tar, tol = reference(x)
        w = yy << k
        # 33-bit nominal (no LP shift yet, just pure error!)
        err33 = ((w.astype(np.uint64)<<28) + (offset(x).astype(np.uint64)<<61) - tar).view(np.int64)
        sl33 = tol - np.abs(err33)
        if int(sl33.min()) < min_sl_33:
            min_sl_33 = int(sl33.min()); wx33 = int(x[sl33.argmin()])
        w32 = w & ~1
        err32 = ((w32.astype(np.uint64)<<28) + (offset(x).astype(np.uint64)<<61) - tar).view(np.int64)
        sl32 = tol - np.abs(err32)
        if int(sl32.min()) < min_sl_32:
            min_sl_32 = int(sl32.min()); wx32 = int(x[sl32.argmin()])
    print(f'{label:18s}: uncalibrated 33-bit min_sl={min_sl_33:14d} (x={wx33:7d})  32-bit min_sl={min_sl_32:14d} (x={wx32:7d})')
