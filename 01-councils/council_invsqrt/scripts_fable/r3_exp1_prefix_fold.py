# SPDX-License-Identifier: Apache-2.0
"""ROUND 3 / Contender B - is a standard (#44-style, data-assisted) MAIN prefix enough?

#44 does not use a divisor-only head.  Its head rows are ordinary non-restoring rows whose sign
is inferred from the divisor and the TOP WIRE(S) of the narrow field (the remainder overflows the
field, but its sign is still a function of (d, a few visible top bits)).  That prefix costs
39 + 44.75 = 83.75 products in the certified circuit, against 280.5 / 947.75 for the generic
divisor-only head at m = 5 / 6.

For m = 4..7 (m = 4, 5, 6: Neon's real direct-division numerator; m = 7: ideal numerator), a
26-digit quotient and field width F, this script runs the true non-restoring rows on all inputs and
reports, for every head row whose remainder does not fit the field, the number of keys
(divisor, j visible top bits of R mod 2^F) on which the true sign takes both values, j = 0..6.
A row is "data-assisted" if some small j gives zero conflicts.
Also: ANF size of the divisor-only head digits, to show where the generic head price comes from.
"""
import gc
import importlib.util
import json
import time

import numpy as np

import fable_lib as fl

spec = importlib.util.spec_from_file_location("neon17", str(fl.HERE.parent / "scripts_neon" / "exp17_zero_coll_pascal_cert.py"))
neon = importlib.util.module_from_spec(spec)
spec.loader.exec_module(neon)
t0_ = time.time()
k, n = fl.norm_k_n()
CFG = {6: (5, 2, 19, 19, 5, 5), 5: (5, 2, 20, 20, 6, 5), 4: (5, 2, 21, 21, 8, 7)}
out = {}


def numerator(m):
    d = fl.root_d(n, m)
    a = d << (9 - m)
    if m == 7:
        N = np.rint(a.astype(np.float64) * float(1 << 27) / np.sqrt(n.astype(np.float64))).astype(np.int64)
        return d.astype(np.int64), np.minimum(N, (d.astype(np.int64) << 19) - 1)
    f1, f2, r1, r2, s_seg, du = CFG[m]
    delta = n - a * a
    D1 = neon.nr_div_tapered(-delta, d, 19 - 2 * m, r1, f1)
    P = neon.nr_div_tapered(D1, d, r1 - m - 3, r2, f2)
    C = neon.compute_zero_coll_ho(P, m, s_seg=s_seg, du_bits=du)["C_full"]
    return d.astype(np.int64), (1 << 27) + 2 * P.astype(np.int64) + C


def anf_size(tt):
    a = tt.copy().astype(np.int64)
    nb = int(np.log2(len(a)))
    for i in range(nb):
        a = a.reshape(-1, 2, 1 << i)
        a[:, 1, :] ^= a[:, 0, :]
        a = a.reshape(-1)
    idx = np.flatnonzero(a)
    deg = max([bin(int(i)).count("1") for i in idx], default=0)
    return int(len(idx)), int(deg)


for m in (7, 6, 5, 4):
    d, N = numerator(m)
    v = (d - 1) // 2 - (1 << m)
    top = 25 - m
    rec = {}
    for F in sorted({29 - m, 24, 25}):
        if F < 29 - m:
            continue
        R = N.copy()
        rows = []
        lim = 1 << (F - 1)
        for t in range(top, -1, -1):
            if int(np.abs(R).max()) < lim and int(R.min()) >= -lim:
                break
            s = (R < 0).astype(np.int64)
            Rf = R & ((1 << F) - 1)
            conf = []
            for j in range(0, 7):
                key = (v << j) + (Rf >> (F - j) if j else 0)
                cnt = np.bincount(key * 2 + s, minlength=(1 << (m + j + 1)))
                both = np.count_nonzero((cnt[0::2] > 0) & (cnt[1::2] > 0))
                conf.append(int(both))
                if both == 0:
                    break
            rows.append(dict(row=t, conflicts_by_visible_bits=conf))
            R = R - (1 - 2 * s) * (d << t)
        rec[f"F{F}"] = rows
        txt = "  ".join(f"t={r['row']}:{r['conflicts_by_visible_bits']}" for r in rows)
        print(f"m={m} F={F} (Q={3 + m + F + 2} with 3 scale wires): head rows needing inference -> {txt}", flush=True)
    # Astra's doubled L2 numerator with two parked scale bits: M = 4*floor((9/4 N - r)/4 + 1/2) + r
    if m < 7:
        r = ((k.astype(np.int64) >> 1) & 3)
        M = 4 * ((9 * N - 4 * r + 8) >> 4) + r
        topM = int(np.floor(np.log2(float(M.max()) / float(d.min())))) 
        while int(((d << (topM + 1)) - M).min()) <= 0:
            topM += 1
        for F in (30 - m, 31 - m):
            R = M.copy()
            rows = []
            lim = 1 << (F - 1)
            for t in range(topM, -1, -1):
                if int(np.abs(R).max()) < lim and int(R.min()) >= -lim:
                    break
                sg = (R < 0).astype(np.int64)
                Rf = R & ((1 << F) - 1)
                conf = []
                for j in range(0, 7):
                    key = (v << j) + (Rf >> (F - j) if j else 0)
                    cnt = np.bincount(key * 2 + sg, minlength=(1 << (m + j + 1)))
                    both = np.count_nonzero((cnt[0::2] > 0) & (cnt[1::2] > 0))
                    conf.append(int(both))
                    if both == 0:
                        break
                rows.append(dict(row=t, conflicts_by_visible_bits=conf))
                R = R - (1 - 2 * sg) * (d << t)
            rec[f"L2x2_F{F}"] = rows
            txt = "  ".join(f"t={q['row']}:{q['conflicts_by_visible_bits']}" for q in rows)
            print(f"m={m} doubled L2 numerator, F={F} (Q={2 + m + F + 2} with RPS-2): {txt}", flush=True)
        del M, r
    # divisor-only head digits (tight entry row t0 = 19 - m) and one row earlier
    for t0 in (26 - 2 * m, 27 - 2 * m):
        Dv = np.arange(1 << m, dtype=np.int64)
        dd = 2 * (Dv + (1 << m)) + 1
        H = (2 * (1 << (27 - t0)) + dd) // (2 * dd)
        H = H - int(H.min())
        sizes = [anf_size((H >> b) & 1) for b in range(int(H.max()).bit_length())]
        rec[f"anf_t0_{t0}"] = sizes
        print(f"m={m} divisor-only head at t0={t0} (F={t0 + m + 3}): {int(H.max()) + 1} values; "
              f"ANF (monomials, degree) per digit, low to high: {sizes}", flush=True)
    out[f"m{m}"] = rec
    del d, N, v
    gc.collect()
json.dump(out, open(fl.HERE / "r3_exp1_results.json", "w"), indent=1)
print("done", round(time.time() - t0_, 1), "s")
