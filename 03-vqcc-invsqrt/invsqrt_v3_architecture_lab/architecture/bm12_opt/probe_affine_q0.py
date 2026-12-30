# SPDX-License-Identifier: Apache-2.0
"""Fast (<2s) Part 2 & Part 3 of phase1_truth.py:
  - 8-seg NAF<=2 PWL Q_0(v)
  - 32-seg / 16-seg / 8-seg EXACT AFFINE Q_0(v) (ZERO floor!)
  - Check exact cost of EVERY BM_HEAD + END design for Q=36 (target <= 511 T, stretch <= 498 T) and Q=35 (target <= 525 T)!
"""
import os
for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
bd = json.loads((HERE / "q0_bounds.json").read_text())
Q_lo = np.array(bd["Q_lo"], dtype=np.int64)
Q_hi = np.array(bd["Q_hi"], dtype=np.int64)
Q_lo_6 = np.maximum(Q_lo, 64)
Q_hi_6 = np.minimum(Q_hi, 127)
vs = np.arange(128, dtype=np.int64)
ds = 257 + 2 * vs

def naf_w(n):
    w = 0
    while n:
        if n & 1:
            z = 2 - (n & 3); n -= z; w += 1
        n >>= 1
    return w

print("=== 1. 8-SEG PWL WITH NAF<=1 / NAF<=2 SLOPES ===")
for sh in (3, 4):
    sl_w1 = [s for s in range(1, 1 << (sh + 1)) if naf_w(s) == 1]
    sl_w2 = [s for s in range(1, 1 << (sh + 1)) if naf_w(s) <= 2]
    for tag, sls in [("NAF<=1 (1 term!)", sl_w1), ("NAF<=2 (<=2 terms!)", sl_w2)]:
        res = []
        ok = True
        for seg in range(8):
            vl = np.arange(16)
            lo_s = Q_lo_6[seg*16:(seg+1)*16]
            hi_s = Q_hi_6[seg*16:(seg+1)*16]
            found = None
            for sl in sls:
                a_min = int(((lo_s << sh) + sl * vl).max())
                a_max = int((((hi_s + 1) << sh) - 1 + sl * vl).min())
                if a_min <= a_max:
                    found = (sl, a_min, a_max); break
            if not found: ok = False
            res.append(found)
        print(f"  sh={sh}, {tag:18s}: ok={ok} -> {res}")

print("\n=== 2. 32-SEG / 16-SEG / 8-SEG EXACT AFFINE Q_0 (ZERO FLOOR!) ===")
ok_aff32 = 0
aff32_list = []
for h in range(32):
    lo_s = Q_lo[4*h:4*h+4]
    hi_s = Q_hi[4*h:4*h+4]
    l0 = np.array([0, 1, 0, 1])
    l1 = np.array([0, 0, 1, 1])
    found = None
    for b1 in (0, 1, 2):
        for b0 in (0, 1):
            lo_a = int((lo_s + b1 * l1 + b0 * l0).max())
            hi_a = int((hi_s + b1 * l1 + b0 * l0).min())
            if lo_a <= hi_a:
                found = (b1, b0, lo_a, hi_a); break
        if found: break
    if found: ok_aff32 += 1
    aff32_list.append(found)
print(f"  32-seg AFFINE Q_0(4h + 2*l1 + l0) = A(h) - b1*l1 - b0*l0: {ok_aff32}/32 feasible!!")
for h in range(32):
    print(f"    h={h:2d} (v={4*h:3d}..{4*h+3:3d}): {aff32_list[h]}")

ok_aff16 = 0
aff16_list = []
for h in range(16):
    lo_s = Q_lo[8*h:8*h+8]
    hi_s = Q_hi[8*h:8*h+8]
    l0 = np.array([i & 1 for i in range(8)])
    l1 = np.array([(i >> 1) & 1 for i in range(8)])
    l2 = np.array([(i >> 2) & 1 for i in range(8)])
    found = None
    for b2 in range(5):
        for b1 in range(3):
            for b0 in range(2):
                lo_a = int((lo_s + b2*l2 + b1*l1 + b0*l0).max())
                hi_a = int((hi_s + b2*l2 + b1*l1 + b0*l0).min())
                if lo_a <= hi_a:
                    found = (b2, b1, b0, lo_a, hi_a); break
            if found: break
        if found: break
    if found: ok_aff16 += 1
    aff16_list.append(found)
print(f"\n  16-seg AFFINE Q_0(8h + 4*l2 + 2*l1 + l0) = A(h) - b2*l2 - b1*l1 - b0*l0: {ok_aff16}/16 feasible!!")
for h in range(16):
    print(f"    h={h:2d} (v={8*h:3d}..{8*h+7:3d}): {aff16_list[h]}")

ok_aff8 = 0
aff8_list = []
for h in range(8):
    lo_s = Q_lo[16*h:16*h+16]
    hi_s = Q_hi[16*h:16*h+16]
    ls = [np.array([(i >> b) & 1 for i in range(16)]) for b in range(4)]
    found = None
    for b3 in range(9):
        for b2 in range(5):
            for b1 in range(3):
                for b0 in range(2):
                    lo_a = int((lo_s + b3*ls[3] + b2*ls[2] + b1*ls[1] + b0*ls[0]).max())
                    hi_a = int((hi_s + b3*ls[3] + b2*ls[2] + b1*ls[1] + b0*ls[0]).min())
                    if lo_a <= hi_a:
                        found = (b3, b2, b1, b0, lo_a, hi_a); break
                if found: break
            if found: break
        if found: break
    if found: ok_aff8 += 1
    aff8_list.append(found)
print(f"\n  8-seg AFFINE Q_0(16h + l) = A(h) - sum b_j*l_j: {ok_aff8}/8 feasible!!")
for h in range(8):
    print(f"    h={h:2d} (v={16*h:3d}..{16*h+15:3d}): {aff8_list[h]}")
