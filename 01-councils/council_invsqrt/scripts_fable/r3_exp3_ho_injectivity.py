# SPDX-License-Identifier: Apache-2.0
"""ROUND 3 - which variable is the higher-order map injective in?

An in-place HO block maps P to the numerator field.  If the image is injective in P alone, the
inverse is a function of the field alone.  If it is only injective given the divisor, the inverse
needs a divisor-dependent decoder.  Count, over the REACHABLE values only (Neon's real DIV1/DIV2,
all 3,133,452 inputs), duplicate images of
   plain      N        = 2^27 + 2P + C(P)                       (Neon cut-5 table)
   even       N_even   = 2*floor((N+1)/2)                        (my Round 2 RPS-1)
   astra_p2   M        = 4*floor((9N + 8)/16)                    (doubled 9/4 numerator, two bits parked)
   astra_p1   M        = 2*floor((9N + 4)/8)                     (doubled 9/4 numerator, one bit parked)
as functions of P alone and of (d, P).
"""
import importlib.util
import json
import time

import numpy as np

import fable_lib as fl

spec = importlib.util.spec_from_file_location("neon17", str(fl.HERE.parent / "scripts_neon" / "exp17_zero_coll_pascal_cert.py"))
neon = importlib.util.module_from_spec(spec)
spec.loader.exec_module(neon)
t0 = time.time()
k, n = fl.norm_k_n()
CFG = {6: (5, 2, 19, 19, 5, 5), 5: (5, 2, 20, 20, 6, 5), 4: (5, 2, 21, 21, 8, 7)}
out = {}
for m in (4, 5, 6):
    f1, f2, r1, r2, s_seg, du = CFG[m]
    d = fl.root_d(n, m)
    a = d << (9 - m)
    D1 = neon.nr_div_tapered(-(n - a * a), d, 19 - 2 * m, r1, f1)
    P = neon.nr_div_tapered(D1, d, r1 - m - 3, r2, f2)
    del D1, a
    C = neon.compute_zero_coll_ho(P, m, s_seg=s_seg, du_bits=du)["C_full"]
    key = (d.astype(np.int64) << 32) + (P.astype(np.int64) + (1 << 30))
    uk, idx = np.unique(key, return_index=True)
    Pu, du_, Cu = P[idx].astype(np.int64), d[idx].astype(np.int64), C[idx].astype(np.int64)
    del key, uk, idx, P, C, d
    Nv = (1 << 27) + 2 * Pu + Cu
    maps = {"plain": Nv, "even": 2 * ((Nv + 1) >> 1), "astra_p2": 4 * ((9 * Nv + 8) >> 4), "astra_p1": 2 * ((9 * Nv + 4) >> 3)}
    rec = {"reachable_(d,P)": int(len(Pu)), "reachable_P": int(len(np.unique(Pu)))}
    line = f"m={m}: reachable (d,P) {len(Pu):,}, distinct P {rec['reachable_P']:,} |"
    for name, img in maps.items():
        # P-only: distinct P that share an image with a different P
        pairs = np.unique(np.stack([Pu, img], axis=1), axis=0)
        dup_p = int(len(pairs) - len(np.unique(pairs[:, 1])))
        dk = np.unique((du_ << 34) + img)
        dup_dp = int(len(Pu) - len(dk))
        rec[name] = dict(duplicate_images_P_only=dup_p, duplicate_images_given_d=dup_dp)
        line += f" {name}: {dup_p} / {dup_dp} |"
    out[f"m{m}"] = rec
    print(line + "  (duplicates: P only / given d)", flush=True)
json.dump(out, open(fl.HERE / "r3_exp3_results.json", "w"), indent=1)
print("done", round(time.time() - t0, 1), "s")
