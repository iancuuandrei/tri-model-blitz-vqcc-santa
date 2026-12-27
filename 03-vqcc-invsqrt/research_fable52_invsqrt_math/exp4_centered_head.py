# SPDX-License-Identifier: Apache-2.0
"""EXP 4 - Centered d-only head (CH): the m + F = 29 field without storing head digits.

Record: MAIN divides N = 2^27 + N_reg by d with non-restoring +-1 digits.  Its 5 head digits are
functions of d; digits 6 and 7 (rows t = 13, 12 for m = 7) are data dependent, so the remainder
R_14 must be materialised on wires 14..23  ->  24-wire field (F_easy), although (y6, y7) = f(d, y8).

CH: take the head quotient as ONE integer that depends on d only,
        h(d) = round(2^(27 - t0) / d),      rho(d) = 2^(27 - t0) - h(d) d,   |rho| <= d/2,
and enter the regular rows at t0 - 1 with
        R_t0 = N - h(d) d 2^t0 = N_reg + rho(d) 2^t0        (one in-place add of a d-only constant).
If |N_reg| + |rho| 2^t0 <= d 2^t0 for every reachable input, R_t0 is a legal non-restoring
remainder, its sign sits on wire t0 + m + 2, and the field is F = t0 + m + 3 wires.
This script finds the smallest legal t0 on ALL inputs (ideal N +- 8 N-LSB of slack), checks that
the quotient equals the record-style quotient bit for bit, and reports F, the number of distinct
head values and the width profile of the modular head rows.
"""
import json
import time

import numpy as np

import lab

t0_ = time.time()
x = lab.all_x()
k, n = lab.normalize(x)
out = {}

for m in (7, 6, 5):
    d, c, delta = lab.root_centre(n, m)
    Nr = lab.ideal_numerator(n, c)
    N = np.rint(Nr).astype(np.int64)
    top = 25 - m
    N = np.minimum(N, (d << (top + 1)) - 1)
    y_std = lab.main_div(N, d, m, "v30")
    nreg = N - (1 << 27)
    print(f"m={m}: N_reg in [{int(nreg.min())}, {int(nreg.max())}]  ({int(np.abs(nreg).max()).bit_length() + 1} bits signed)", flush=True)
    res = {}
    for t0 in range(top - 3, top - 10, -1):
        D = 1 << (27 - t0)
        h = (2 * D + d) // (2 * d)                      # round(D / d)
        rho = D - h * d
        R = N - h * (d << t0)
        ok = bool(np.all(np.abs(R) + 8 <= (d << t0)))
        slack = int(((d << t0) - np.abs(R)).min())
        if not ok:
            res[t0] = dict(legal=False, min_slack=slack)
            print(f"   t0={t0:2d}  F={t0 + m + 3}: ILLEGAL (min slack {slack})")
            continue
        # continue with the regular rows t0-1 .. 0 and the same tail; rebuild the binary quotient
        s_top = (R < 0).astype(np.int64)
        yt = np.zeros_like(R)
        for t in range(t0 - 1, -1, -1):
            s = (R < 0).astype(np.int64)
            R = R - (1 - 2 * s) * (d << t)
            yt = (yt << 1) | (R >= 0)
        ref = None
        for j in range(1, m + 1):
            s = (R < 0).astype(np.int64)
            if j == 2:
                ref = s
            cin = lab.tail_carry("v30", j, s, ref, d)
            R = R - (1 - 2 * s) * ((d >> j) + cin)
            lim = 1 << (m + 2 - j)
            R = ((R + lim) & (2 * lim - 1)) - lim
            yt = (yt << 1) | (R >= 0)
        y_ch = ((h - s_top) << (t0 + m)) + yt
        same = float(np.mean(y_ch == y_std))
        maxdiff = int(np.abs(y_ch - y_std).max())
        # modular head rows: operand d 2^t reduced mod 2^F, rows t = top .. t0
        F = t0 + m + 3
        widths = [min(m + 2, F - t) for t in range(top, t0 - 1, -1)]
        nh = len(np.unique(h))
        res[t0] = dict(legal=True, F=F, min_slack=slack, quotient_equal=same, max_abs_diff=maxdiff,
                       head_values=nh, rho_range=[int(rho.min()), int(rho.max())],
                       stored_digits=t0 + m, head_row_widths=widths,
                       head_row_ands=int(sum(w - 1 for w in widths)))
        print(f"   t0={t0:2d}  F={F}: legal, min slack {slack:>9,}  y_CH == y_record on {same:.6f} of inputs "
              f"(max |diff| {maxdiff}), {nh} head values, rho in [{int(rho.min())},{int(rho.max())}], "
              f"modular head rows {widths} = {sum(w - 1 for w in widths)} ANDs", flush=True)
    out[f"m{m}"] = res

json.dump(out, open(lab.HERE / "exp4_results.json", "w"), indent=1)
print("done", round(time.time() - t0_, 1), "s")
