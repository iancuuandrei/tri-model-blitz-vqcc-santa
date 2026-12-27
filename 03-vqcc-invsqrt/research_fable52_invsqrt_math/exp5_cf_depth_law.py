# SPDX-License-Identifier: Apache-2.0
"""EXP 5 - Why three divisions: the periodic generalized continued fraction of sqrt(c^2 + delta).

    sqrt(n) = c + delta / (2c + delta / (2c + delta / (2c + ...)))        (n = c^2 + delta)

Each level is one division by (2c + small) ~ a division by the short odd divisor d, and it
contracts the error by |x*/(2c + x*)| ~ |eps|/4 with eps = delta/c^2, |eps| <~ 2^-(m).
So the number of short divisions needed for relative tolerance 2^-24 is a function of m only.
This script measures, on ALL 3,133,452 inputs and for m = 3..12:
   L_min(m)   = smallest truncation depth of 1/(c + delta/(2c + ...)) that meets the tolerance,
   cost model = sum over levels of (quotient digits needed at that level) x (m + 1) ANDs,
                + in-place root digits, i.e. the forward "rows x width" of the cheapest
                schoolbook realisation (no HO, no NORM/END), to show the plateau in m.
"""
import json
import time

import numpy as np

import lab

t0 = time.time()
x = lab.all_x()
k, n = lab.normalize(x)
nf = n.astype(np.float64)
exact = 1.0 / np.sqrt(nf)
out = {}
print(" m  max|eps|   L_min  worst err/tol by depth 1..5                      rows x width (fwd ANDs, model)")
for m in range(3, 13):
    if m <= 9:
        d, c, delta = lab.root_centre(n, m)
        cf = c.astype(np.float64)
        df = delta.astype(np.float64)
    else:  # c = centre of the root interval with m variable bits, on a half-integer grid
        sh = 2 * m - 20
        a = n << sh
        q = np.floor(np.sqrt(a.astype(np.float64))).astype(np.int64)
        q = np.where(q * q > a, q - 1, q)
        q = np.where((q + 1) * (q + 1) <= a, q + 1, q)
        cf = (2 * q + 1).astype(np.float64) / float(1 << (m - 9))
        df = nf - cf * cf
    eps = np.abs(df / (cf * cf)).max()
    errs = []
    Lmin = None
    for L in range(1, 6):
        t = np.zeros_like(nf)                 # depth-L truncation of the tail  t = sqrt(n) - c
        for _ in range(L - 1):
            t = df / (2 * cf + t)
        y = 1.0 / (cf + t)
        r = float(np.max(np.abs(y / exact - 1.0)) * 2.0**24)
        errs.append(r)
        if Lmin is None and r < 1.0:
            Lmin = L
    # schoolbook cost model: level l (l = 1 outermost) must be accurate to 2^-27 of the result;
    # its quotient is ~2^-(l-1)(m+1) of the leading term, so it needs 27 - (l-1)(m+1) digits.
    width = m + 1
    digits = [max(0, 27 - (l - 1) * (m + 1)) for l in range(1, (Lmin or 5) + 1)]
    root_ands = sum(range(2, m + 3))
    div_ands = sum(digits) * width
    out[m] = dict(max_eps=float(eps), L_min=Lmin, err_over_tol=errs, digits=digits,
                  root_ands=root_ands, div_ands=div_ands, total=root_ands + div_ands)
    print(f"{m:2d}  2^{np.log2(eps):6.2f}   {Lmin}    " + " ".join(f"{e:11.3e}" for e in errs)
          + f"   digits {digits} x {width} + root {root_ands} = {root_ands + div_ands}", flush=True)

json.dump(out, open(lab.HERE / "exp5_results.json", "w"), indent=1)
print("done", round(time.time() - t0, 1), "s")
