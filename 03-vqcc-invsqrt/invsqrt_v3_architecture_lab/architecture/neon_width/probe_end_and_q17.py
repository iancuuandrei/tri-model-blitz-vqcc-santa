#!/usr/bin/env python3
"""Probe exact dependencies and Boolean complexity of:
1. q17 (v[2]) at END/recode (can END free q17 to keep 2 free wires in unscale+route at Q35?)
2. q26 (reg[22] = w21) at BM reverse (exact care set and synthesis cost)
3. 23-bit forward BM_HEAD cost (freeing z=reg[23] across BM_HEAD + BM + BM_TAIL forward)
4. Exact line-by-line live wire profile of END (recode, unscale, route, restore).
"""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import sys, itertools
import numpy as np
from pathlib import Path

KEY13 = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_astra_ultra_research_sub55k\work\key13")
sys.path.insert(0, str(KEY13))
sys.path.insert(0, str(KEY13 / "vendor"))

import exception as E, folded as FL, idle as ID, oracle as OR
from prefix import solve

h_cor = FL.correction()
MAX_X = 3133452

print("=== 1. CHECKING q17 (v[2]) DEPENDENCY AT END (ALL 3,133,452 INPUTS) ===")
# At END, available wires after recode(q18,q19,q20,q21) are:
# word = y[0..24] (25 bits, where w1=y[0]..w25=y[24]), v[0..2] (q15,q16,q17), rest = r[0..1] (2 bits).
# Check whether q17 = v[2] is determined by (y[top k bits], v[0..1], rest) across ALL 3,133,452 x!
# Note: in END, q18 is restored from (q17, w20..w25) = (v[2], y[19..24]).
# Let's check q17 from (y[18..24], v[0..1]) and from (y[17..24], v[0..1]) and from (y[18..24], v[1])!
# Use sets of integer keys to cover ALL 3,133,452 x in chunks with tiny RAM!

tests = {
    "y[19..24] (6b)": (19, 0, False),
    "y[18..24] (7b)": (18, 0, False),
    "y[17..24] (8b)": (17, 0, False),
    "y[18..24]+q16 (8b)": (18, 1, False),
    "y[18..24]+q16+q15 (9b)": (18, 2, False),
    "y[17..24]+q16 (9b)": (17, 1, False),
    "y[16..24]+q16 (10b)": (16, 1, False),
    "y[15..24] (10b)": (15, 0, False),
}
seen = {name: set() for name in tests}

# Also test q26 = w21 = (y >> 20) & 1 from (v[0..6], w20) and check exact table
seen_q26 = set()
seen_q26_w19 = set()

CHUNK = 250000
for start in range(1, MAX_X + 1, CHUNK):
    stop = min(MAX_X + 1, start + CHUNK)
    x = np.arange(start, stop, dtype=np.int64)
    k_route, q_in, P, _, _ = E.adjust_pre_div2(x)
    u = 2 * P + h_cor[(P >> 7) + 2048]
    y, r = ID.adjusted(q_in, u, k_route)
    v = q_in - 128
    q17 = (v >> 2) & 1
    q16 = (v >> 1) & 1
    q15 = v & 1
    for name, (lo_y, n_v, use_r) in tests.items():
        key = (y >> lo_y) & ((1 << (25 - lo_y)) - 1)
        if n_v >= 1:
            key = (key << 1) | q16
        if n_v >= 2:
            key = (key << 1) | q15
        full = (key << 1) | q17
        seen[name].update(np.unique(full).tolist())
    # q26: wait at BM row t=12 reverse, what is on reg[22] and reg[21]?
    # In key13, word[20] = reg[22] = y[20] (complemented? same up to flip!).
    # Wait: after t=12..0 and BM_TAIL, reg[22] = ~y[20], reg[21] = ~y[19]!
    w21 = (y >> 20) & 1
    w20 = (y >> 19) & 1
    w19 = (y >> 18) & 1
    k26 = (((v << 1) | w20) << 1) | w21
    seen_q26.update(np.unique(k26).tolist())
    k26b = (((((v << 1) | w20) << 1) | w19) << 1) | w21
    seen_q26_w19.update(np.unique(k26b).tolist())

for name in tests:
    arr = np.array(sorted(seen[name]), dtype=np.int64)
    confl = int(np.sum((arr[1:] >> 1) == (arr[:-1] >> 1)))
    n_addr = len(arr) - confl
    print(f"  q17 from {name:<25s}: addresses={n_addr:5d}, conflicts={confl:5d}")

arr26 = np.array(sorted(seen_q26), dtype=np.int64)
c26 = int(np.sum((arr26[1:] >> 1) == (arr26[:-1] >> 1)))
print(f"\n  w21 (q26) from (v[0..6], w20): addresses={len(arr26)-c26}, conflicts={c26}")
arr26b = np.array(sorted(seen_q26_w19), dtype=np.int64)
c26b = int(np.sum((arr26b[1:] >> 1) == (arr26b[:-1] >> 1)))
print(f"  w21 (q26) from (v[0..6], w20, w19): addresses={len(arr26b)-c26b}, conflicts={c26b}")

# Check GF(2) degree of q17 on the smallest conflict-free support!
def min_deg(arr, nbits):
    pts = [int(z) >> 1 for z in arr]
    y_val = sum((int(z) & 1) << i for i, z in enumerate(arr))
    cols = []
    for deg in range(nbits + 1):
        for item in itertools.combinations(range(nbits), deg):
            mask = sum(1 << j for j in item)
            cols.append(sum(int((z & mask) == mask) << i for i, z in enumerate(pts)))
        if solve(cols, y_val) is not None:
            return deg
    return -1

for name, (lo_y, n_v, _) in tests.items():
    arr = np.array(sorted(seen[name]), dtype=np.int64)
    confl = int(np.sum((arr[1:] >> 1) == (arr[:-1] >> 1)))
    if confl == 0:
        nb = (25 - lo_y) + n_v
        if nb <= 9 and len(arr) <= 400:
            d = min_deg(arr, nb)
            print(f"    -> {name}: nbits={nb}, care={len(arr)}, min_GF2_deg={d}")

print("\n=== 2. CHECKING NORM REVERSE: CAN ANY AUX WIRE BE POSTPONED FOR 0 T? ===")
# Check norm_root.py repairs dependencies!
repairs = {
    'p9': '4 4*x12 5 5*b8 8 8*a8 8*x5 a8*b8',
    'a8': '1*x12 1*x2 2*x12 2*x2 4*b7 4*x2 5*x10 5*x14 5*x2 6*hm 6*x5 6*x6 7*x10 7*x12 8*x2 8*x4',
    'b8': '1*x7 2*b7 2*x17 2*x7 4*x13 5*b7 6*x9 7*x7 8*x5 x7',
    'p8': '6 6*7 6*b7 7*a7 a7 a7*b7',
    'a7': '1*a6 4*x0 4*x8 5*x0 5*x6 5*x8 6*x0 6*x6 7*x0 7*x6 7*x8',
    'b7': '1*x5 1*x7 2*b6 2*x1 2*x3 4*b6 4*hm 4*x3 5*hm 5*x1 5*x5 5*x8 6*hm 6*x1 6*x5 6*x8 7*x7 7*x8',
    'p7': '1*a6 4 4*5 5 6 6*b6 a6*b6',
    'a6': '1*x16 6*x8 x16',
    'b6': '2*x1 2*x5 4*x1 4*x5 6*x9',
    'hm': '1*x1 1*x12 1*x8 1*x9 2*b6 2*x12 2*x2 2*x3 2*x5 2*x6 2*x7 2*x8 2*x9 4*a6 4*x3 5*b6 5*x1 5*x8 6*x1 6*x2 6*x6 7*x15 7*x2 7*x6 7*x7 7*x8',
}
for k, v in repairs.items():
    used_aux = sorted({t for part in v.split() for t in part.split('*') if t in ('a6','a7','a8','b2','hm','b6','b7','b8','a2')})
    used_x = sorted({t for part in v.split() for t in part.split('*') if t.startswith('x')})
    print(f"  repair[{k:2s}]: aux={used_aux}, x={used_x}")
