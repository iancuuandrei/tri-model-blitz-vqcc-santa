# SPDX-License-Identifier: Apache-2.0
"""ROUND 3 - the one exceptional key of the DD6 prefix at F = 24 (Q = 35).
Row t = 15 of the true non-restoring MAIN on Neon's real m = 6 numerator: which divisors are not
decided by (divisor, top wire of the 24-wire field), how many inputs they cover, and how many
visible top bits settle each of them."""
import importlib.util
import json

import numpy as np

import fable_lib as fl

spec = importlib.util.spec_from_file_location("neon17", str(fl.HERE.parent / "scripts_neon" / "exp17_zero_coll_pascal_cert.py"))
neon = importlib.util.module_from_spec(spec)
spec.loader.exec_module(neon)
k, n = fl.norm_k_n()
m, F = 6, 24
d = fl.root_d(n, m)
a = d << (9 - m)
D1 = neon.nr_div_tapered(-(n - a * a), d, 19 - 2 * m, 19, 5)
P = neon.nr_div_tapered(D1, d, 19 - m - 3, 19, 2)
C = neon.compute_zero_coll_ho(P, m, s_seg=5, du_bits=5)["C_full"]
N = (1 << 27) + 2 * P.astype(np.int64) + C
d = d.astype(np.int64)
v = (d - 1) // 2 - (1 << m)
R = N.copy()
out = {}
for t in range(19, 14, -1):
    s = (R < 0).astype(np.int64)
    if t == 15:
        Rf = R & ((1 << F) - 1)
        for j in range(1, 6):
            key = (v << j) + (Rf >> (F - j))
            cnt = np.bincount(key * 2 + s, minlength=1 << (m + j + 1))
            bad = np.flatnonzero((cnt[0::2] > 0) & (cnt[1::2] > 0))
            badv = sorted(set(int(b >> j) for b in bad))
            ninp = int(np.isin(key, bad).sum())
            out[f"visible_{j}"] = dict(conflicting_keys=int(len(bad)), divisors=[2 * (q + (1 << m)) + 1 for q in badv], inputs=ninp)
            print(f"row 15, {j} visible top bit(s): {len(bad)} conflicting key(s), divisors {out[f'visible_{j}']['divisors']}, {ninp} inputs")
        # how many divisors have a sign that depends on the top wire at all
        cnt = np.bincount(v * 2 + s, minlength=1 << (m + 1))
        out["divisors_with_data_dependent_sign"] = int(np.count_nonzero((cnt[0::2] > 0) & (cnt[1::2] > 0)))
        print("divisors whose row-15 sign depends on data:", out["divisors_with_data_dependent_sign"], "of 64")
    R = R - (1 - 2 * s) * (d << t)
print("after 5 head rows: max |R| =", int(np.abs(R).max()), " field limit 2^23 =", 1 << 23)
json.dump(out, open(fl.HERE / "r3_exp1b_results.json", "w"), indent=1)
