# SPDX-License-Identifier: Apache-2.0
"""Fast 4|7 C-4 deep census & upgrade probe on all 10 coded loaders:
1. Search 16,384 V candidates per coded loader to find MAX paired_holes_for_V across all blocks!
2. Print exact achievable caps for Block 1 (j=6), Block 2 (j=12), Block 3 (j=18) for every k!
3. Check feasibility of:
   - k=2,4,6: b6_35_2low (227 -> 226)
   - k=8,12:  b6_34_2low (226 -> 225)
   - k=3,9,10,13,14: b5_30 / b5_31 (222..223 -> 220..222)
   - Block 1 (j=6) / Block 2 (j=12) 1-low-col or 2-low-col drops!"""
import os, sys, time
from pathlib import Path
from random import Random
import numpy as np

SRC = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_neon_qromplan_sub243m\src")
WORK = SRC.parent
sys.path.insert(0, str(SRC))
os.chdir(str(SRC))

from holes_mega import *

d = np.load(WORK / "coded_best_mega" / "factor.npz")
w_cur = d["angle_words"].astype(np.int64)
tree = d["tree_edges"].astype(np.int64)
dead = deadmask(w_cur, tree)

print("=== 16,384-V Paired-Hole Census across ALL 10 Coded Loaders ===", flush=True)
for k in [2, 3, 4, 6, 8, 9, 10, 12, 13, 14]:
    forb = detect_forbidden_next_bits(w_cur, k)
    c0 = Cache()
    t0 = wordcols(w_cur[:, 5*k:5*k+5] ^ w_cur[:, 5*k-5:5*k])
    out, reach = basis(c0, t0)
    r = len(out)
    K, pure = c4kernel(t0, out, reach)
    rng = Random(42000 + k)
    best_sc = None; best_ls = None
    best_b2 = None
    for _ in range(16384):
        Vc = mul(rng.getrandbits(len(K)), K)
        if not (Vc >> 75): continue
        hh = paired_holes_for_V(w_cur, dead, k, reach, Vc, forb)
        ls = sorted(len(x) for x in hh)
        if r == 24:
            # Block 3 gets last 6 outputs (pool=112): need min>=163 (b6_35_1c), >=176 (b6_35_2c / b6_34)
            sc = (ls[-6], ls[-2], ls[-12], sum(ls[6:]))
        else:
            # Block 3 gets last 5 outputs (pool=112): need min>=165 (b5_31), >=180 (b5_30!)
            sc = (ls[-5], ls[-2], ls[-11], sum(ls[6:]))
        if best_sc is None or sc > best_sc:
            best_sc = sc; best_ls = ls
    # Compute exact caps (pool + holes) for Block 1 (pool=38), Block 2 (pool=76), Block 3 (pool=112)
    b1 = [38 + x for x in best_ls[6:12]]
    b2 = [76 + x for x in best_ls[12:18]]
    b3 = [112 + x for x in best_ls[18:]]
    print(f"k={k:2d} (r={r}, |K|={len(K):2d}, forb={sorted(forb)}): "
          f"B1_caps={b1}  B2_caps={b2}  B3_caps={b3}", flush=True)
