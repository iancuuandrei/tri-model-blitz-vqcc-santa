# SPDX-License-Identifier: Apache-2.0
"""Check the MOD-2^22 wrapped BM_HEAD loophole across ALL 3,133,452 inputs!
  1) At t = 16, 15, 14, 13, 12 in fusion36's non-restoring sequence:
     - Which subset of top bits of reg[12..21] (e.g. b21, b20, b19, b18) gives 0 conflicts with v for BOTH fwd (R_t -> s_t) and rev (R_{t-1} -> s_t)?
     - Also check: what if we predict (s_t ^ s_{t+1}) (frame difference, like reduced.py!)?
     - What is the min GF(2) degree and care-set size of each predictor?
  2) Check starting from Q_16(v) = 7 - v[5..6] (0 ANDs!) -> skips t=16 completely!
     Does R_15 = 2^27 + U - (7 - v[5..6])*d*2^16 give cleaner predictors for t=15,14,13,12 in MOD-2^22?!
  3) Check starting from Q_15(v) (depends only on v[3..6], 4 bits!) -> skips t=16, 15!
"""
import os
for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import sys, json, itertools
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
SKIP = ROOT / "architecture" / "council58" / "skip"
for p in (str(SKIP), str(SKIP / "vendor")):
    if p not in sys.path:
        sys.path.insert(0, p)

import exception, folded, idle

N = 3133452
h_cor = folded.correction()

# Scan all 3,133,452 inputs for BOTH:
#   (A) fusion36 init: R_16 = 2^27 + U - 3*d*2^17 (runs t=16,15,14,13,12)
#   (B) Q16(v) = 7 - v[5..6] init: R_15 = 2^27 + U - (7 - v[5..6])*d*2^16 (runs t=15,14,13,12!)
# Track (v, top 6 bits of reg[16..21], s_t) for every t!
fwd_A = {t: set() for t in (16, 15, 14, 13, 12)}
rev_A = {t: set() for t in (16, 15, 14, 13, 12)}
fwd_B = {t: set() for t in (15, 14, 13, 12)}
rev_B = {t: set() for t in (15, 14, 13, 12)}
# Also check |R_15| < 2^{16}*d for B!
bad_B = 0

for s_lo in range(1, N + 1, 524288):
    xs = np.arange(s_lo, min(s_lo + 524288, N + 1), dtype=np.int64)
    k, q, P, _, _ = exception.adjust_pre_div2(xs)
    u = 2 * P + h_cor[(P >> 7) + 2048]
    u_adj = u ^ idle.folded_bit(q, u, k)
    v = q - 128
    d = 2 * q + 1

    # Track A (fusion36)
    rem = (1 << 27) + u_adj - 3 * d * (1 << 17)
    for t in (16, 15, 14, 13, 12):
        st = (rem >= 0).astype(np.int64)
        top_pre = (rem >> 16) & 63   # bits 16..21 (6 bits)
        rem_post = rem - (2 * st - 1) * (d << t)
        top_post = (rem_post >> 16) & 63
        for val in np.unique((v << 7) | (top_pre << 1) | st):
            fwd_A[t].add(int(val))
        for val in np.unique((v << 7) | (top_post << 1) | st):
            rev_A[t].add(int(val))
        rem = rem_post

    # Track B (Q16(v) = 7 - (v >> 5), note at v=96..127 check if Q16=4 satisfies |R_15| < 2^16*d!)
    Q16 = 7 - (v >> 5)
    remB = (1 << 27) + u_adj - Q16 * d * (1 << 16)
    bad_B += int(np.sum((remB < -(d << 16)) | (remB >= (d << 16))))
    for t in (15, 14, 13, 12):
        st = (remB >= 0).astype(np.int64)
        top_pre = (remB >> 16) & 63
        rem_post = remB - (2 * st - 1) * (d << t)
        top_post = (rem_post >> 16) & 63
        for val in np.unique((v << 7) | (top_pre << 1) | st):
            fwd_B[t].add(int(val))
        for val in np.unique((v << 7) | (top_post << 1) | st):
            rev_B[t].add(int(val))
        remB = rem_post

print(f"Track B (Q16 = 7 - v[5..6]) |R_15| < 2^16*d violations: {bad_B}")

def analyze_table(name, states_dict, ts):
    print(f"\n=== {name} ===")
    for t in ts:
        # Test top n_b bits of reg[16..21] (n_b = 1 -> b21, n_b = 2 -> b21..20, ..., n_b = 6 -> b21..16)
        # AND check single extra bit pairs (b21, b_j) for j in 16..20!
        best_res = None
        for n_b in range(1, 7):
            sh_b = 6 - n_b
            # check if 0 conflicts at full v[0..6]
            mp = {}; conf = 0
            for code in states_dict[t]:
                v_i = code >> 7; top = (code >> 1) & 63; st = code & 1
                key = (v_i << n_b) | (top >> sh_b)
                if key in mp and mp[key] != st: conf += 1
                else: mp[key] = st
            if conf == 0:
                # find max k_lo (fewest v bits!)
                for k_lo in range(6, -1, -1):
                    mp2 = {}; c2 = 0
                    for code in states_dict[t]:
                        v_i = code >> 7; top = (code >> 1) & 63; st = code & 1
                        key = ((v_i >> k_lo) << n_b) | (top >> sh_b)
                        if key in mp2 and mp2[key] != st: c2 += 1
                        else: mp2[key] = st
                    if c2 == 0:
                        best_res = (n_b, k_lo, (7 - k_lo) + n_b, len(mp2))
                        break
                break
        if best_res:
            print(f"  t={t}: 0 conflicts! reg[{22-best_res[0]}..21] ({best_res[0]}b) + v[{best_res[1]}..6] = {best_res[2]} inputs, {best_res[3]:4d} cares")
        else:
            # print conflicts for n_b=1..6
            cs = []
            for n_b in range(1, 7):
                sh_b = 6 - n_b; mp = {}; conf = 0
                for code in states_dict[t]:
                    v_i = code >> 7; top = (code >> 1) & 63; st = code & 1
                    key = (v_i << n_b) | (top >> sh_b)
                    if key in mp and mp[key] != st: conf += 1
                    else: mp[key] = st
                cs.append((n_b, conf))
            print(f"  t={t}: CONFLICTS even with reg[16..21]: {cs}")

analyze_table("TRACK A (fusion36 init) FORWARD", fwd_A, (16, 15, 14, 13, 12))
analyze_table("TRACK A (fusion36 init) REVERSE", rev_A, (16, 15, 14, 13, 12))
analyze_table("TRACK B (Q16 = 7-v[5..6]) FORWARD", fwd_B, (15, 14, 13, 12))
analyze_table("TRACK B (Q16 = 7-v[5..6]) REVERSE", rev_B, (15, 14, 13, 12))
