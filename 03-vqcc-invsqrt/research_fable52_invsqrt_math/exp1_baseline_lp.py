# SPDX-License-Identifier: Apache-2.0
"""EXP 1 - calibration of the lab against known full-domain numbers.

 (a) ideal positional word  W = round(2^L / sqrt(x)) << (36-L)      (L = 36: 33 rot, L = 35: 32 rot)
 (b) ideal rounded numerator N + the record's MAIN (19 exact rows + 7 one-AND tail rows), m = 7
 (c) same for m = 6 and m = 5
Known values (DOSSIER_INVSQRT_SUB50K A3 / memory ledger): ideal 487.36M (33), 353.39M (32);
exact-N + 26-row MAIN with tail: ~401M (33), ~279M (32).
"""
import json
import time

import numpy as np

import lab

t0 = time.time()
tgt, tol = lab.load_reference()
x = lab.all_x()
k, n = lab.normalize(x)
lp = lab.AngleLP(tgt, tol)
out = {}

# (a) ideal positional word: floor(2^36/sqrt(x)) = target >> 28 (target is 2^64/sqrt(x) rounded)
W_ideal = (tgt >> np.uint64(28)).astype(np.int64)
W_ideal[0] = 0  # x = 1: phase 1 == 0 (mod 1)
for nr in (33, 32, 31):
    for bias in (False,):
        t1 = time.time(); r = lp.solve(W_ideal, nr, bias, verbose=(nr == 33)); print('   lp time', round(time.time()-t1,1))
        print("ideal word      ", lab.fmt(r), flush=True)
        out[f"ideal_word_{nr}{'_bias' if bias else ''}"] = r

for m in (7, 6, 5):
    d, c, delta = lab.root_centre(n, m)
    Nr = lab.ideal_numerator(n, c)
    N = np.rint(Nr).astype(np.int64)
    for rule in (("v30", "plain") if m == 7 else ("v30",)):
        y = lab.main_div(N, d, m, rule)
        assert int(y.min()) >= 1 << 25 and int(y.max()) < 1 << 26, (int(y.min()), int(y.max()))
        W = lab.word(y, k)
        for nr in (33, 32):
            r = lp.solve(W, nr, False)
            print(f"m={m} idealN+MAIN[{rule:5s}]", lab.fmt(r), flush=True)
            out[f"m{m}_idealN_{rule}_{nr}"] = r

json.dump(out, open(lab.HERE / "exp1_results.json", "w"), indent=1)
print("done", round(time.time() - t0, 1), "s")
