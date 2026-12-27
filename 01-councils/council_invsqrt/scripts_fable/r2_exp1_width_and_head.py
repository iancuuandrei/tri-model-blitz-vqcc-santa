# SPDX-License-Identifier: Apache-2.0
"""ROUND 2 / widths - the nearest-integer (centred, divisor-only) MAIN head on the cheapest arithmetic.

Answers Astra's cross-examination and tests Neon's width law.  For m = 4..7 and for a 26- or
25-digit quotient (W), with the ideal rounded numerator N = round(2^27 c / sqrt(n)) (W = 25: N >> 1):
   t0     smallest legal entry row of the head  h(d) = round(K / (d 2^t0)),  R0 = N - h d 2^t0
   F      field width t0 + m + 3  (remainder window incl. sign + untouched dividend)
   rho    max |R0| / (d 2^t0)      (must be < 1)
   rhoU   max |N_reg| / (d 2^t0)   (Astra's condition for the 2-bit decoder: < 3/8)
   conf   keys (d, first g quotient digits) on which the head borrow S = [R0 < 0] takes both
          values, g = 0, 1, 2      (S is the first stored sign in CH, so no decoder is needed;
                                    the conflicts say what releasing that wire would cost)
Then Q = scale wires + m + F + 2 for the record (3 scale wires) and for RPS.
"""
import json
import time

import numpy as np

import fable_lib as fl

t0_ = time.time()
k, n = fl.norm_k_n()
nf = n.astype(np.float64)
out = {}
print(" m  W  t0  F  m+F   rho    rhoU   conflicts g=0/1/2   Q(3 scale)  Q(RPS)")
for m in (7, 6, 5, 4):
    d = fl.root_d(n, m).astype(np.int64)
    c = d << (9 - m)
    N26 = np.rint(c * float(1 << 27) / np.sqrt(nf)).astype(np.int64)
    for W in (26, 25):
        N = N26 if W == 26 else N26 >> 1
        Kc = 1 << (W + 1)
        top = W - 1 - m
        N = np.minimum(N, (d << (top + 1)) - 1)
        best = None
        for t0 in range(top - 2, top - 11, -1):
            D = d << t0
            h = (2 * Kc + D) // (2 * D)
            R = N - h * D
            if not bool(np.all(np.abs(R) + 8 <= D)):
                break
            best = (t0, h, R)
        t0, h, R = best
        D = d << t0
        rho = float(np.max(np.abs(R) / D))
        rhoU = float(np.max(np.abs(N - Kc) / D))
        S = (R < 0).astype(np.int64)
        g = np.zeros_like(S)
        conf = []
        Rr = R.copy()
        for nd in range(3):
            key = d * 8 + g
            lo = np.full(int(key.max()) + 1, 2, dtype=np.int8)
            hi = np.full(int(key.max()) + 1, -1, dtype=np.int8)
            np.minimum.at(lo, key, S.astype(np.int8))
            np.maximum.at(hi, key, S.astype(np.int8))
            conf.append(int(np.count_nonzero((lo == 0) & (hi == 1))))
            s = (Rr < 0).astype(np.int64)
            Rr = Rr - (1 - 2 * s) * (d << (t0 - 1 - nd))
            g = g * 2 + (Rr >= 0)
        F = t0 + m + 3
        qrec = 3 + m + F + 2
        qrps = (1 if W == 26 else 2) + m + F + 2
        out[f"m{m}_W{W}"] = dict(t0=t0, F=F, m_plus_F=m + F, rho=rho, rhoU=rhoU, conflicts=conf,
                                 head_values=int(len(np.unique(h))), Q_three_scale_wires=qrec, Q_rps=qrps)
        print(f"{m:2d} {W:2d}  {t0:2d} {F:2d}  {m + F:2d}   {rho:.4f} {rhoU:.4f}   {conf[0]:5d} {conf[1]:5d} {conf[2]:5d}"
              f"        {qrec}        {qrps} ({'RPS-2' if W == 26 else 'RPS-1'})", flush=True)
    del d, c, N26
json.dump(out, open(fl.HERE / "r2_exp1_results.json", "w"), indent=1)
print("done", round(time.time() - t0_, 1), "s")
