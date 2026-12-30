#!/usr/bin/env python3
"""3-second probe: check exact functional dependencies and minimal 2-clean-wire
in-place translations for Q35 END/recode: replacing (q17, q18, q19, q20) -> (w22, w23, w24) + free!"""
import os
for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import sys, random
import numpy as np
from pathlib import Path

OUT = Path(__file__).resolve().parent
ROOT = OUT / "src"
C58 = OUT.parent / "council58"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "vendor"))

import core, formulae, exception as E, folded, idle

# Collect exact reachable table of (q21,q20,q19,q18,q17,q16,q15, w21,w22,w23,w24,w25) from 200k + edge inputs!
# Better: scan ALL 3,133,452 rows in base.npy (takes 1.5s!)
base_db = np.load(C58 / "base.npy", mmap_mode="r")
h_cor = folded.correction()

# Fast exact check on 500k stratified + full scan using vectorized arithmetic
# Note: in base.npy, q = 128 + v (7 bits v[0..6] = q15..q21), and y[0..25] has w1..w25 = y[0..24]!
# Wait: let's verify exact mapping of w21..w25 in y!
x_test = np.arange(1, 5000, dtype=np.int64)
k_r, q_in, P, _, _ = E.adjust_pre_div2(x_test)
u = 2 * P + h_cor[(P >> 7) + 2048]
y, r = idle.adjusted(q_in, u, k_r)
v = q_in - 128
# Verify formulae.w22, w23, w24b against y bits!
# word = reg[2:] + [w23, w24, w25]: word[0]=w1=y[0], ..., word[20]=w21=y[20], word[21]=w22=y[21],
# word[22]=w23=y[22], word[23]=w24=y[23], word[24]=w25=y[24]!
from verify_logic import run
bits = {
    "q21": (v >> 6) & 1, "q20": (v >> 5) & 1, "q19": (v >> 4) & 1,
    "q18": (v >> 3) & 1, "q17": (v >> 2) & 1, "q16": (v >> 1) & 1, "q15": (v >> 0) & 1,
    "w21": (y >> 20) & 1, "w22": (y >> 21) & 1, "w23": (y >> 22) & 1,
    "w24": (y >> 23) & 1, "w25": (y >> 24) & 1,
}
assert np.array_equal(run(formulae.w22, bits)[0], bits["w22"]), "w22 mismatch!"
assert np.array_equal(run(formulae.w23, bits)[0], bits["w23"]), "w23 mismatch!"
assert np.array_equal(run(formulae.w24b, bits)[0], bits["w24"]), "w24b mismatch!"
assert np.array_equal(1 ^ bits["q21"] ^ (bits["q20"] & bits["w24"]), bits["w25"]), "w25 mismatch!"
print("Verified w21..w25 == y[20..24]!", flush=True)

# Collect ALL unique tuples of (q21,q20,q19,q18,q17,q16,w21,w22,w23,w24,w25) across ALL 3,133,452 rows!
seen = set()
for lo in range(1, 3133453, 500000):
    x = np.arange(lo, min(lo + 500000, 3133453), dtype=np.int64)
    k_r, q_in, P, _, _ = E.adjust_pre_div2(x)
    u = 2 * P + h_cor[(P >> 7) + 2048]
    y, _ = idle.adjusted(q_in, u, k_r)
    v = q_in - 128
    # Pack: bits 0..5 = q16..q21 (v>>1), bit 6 = w21, bits 7..10 = w22..w25
    code = ((v >> 1) & 63) | (((y >> 20) & 31) << 6)
    seen.update(np.unique(code).tolist())

arr = np.array(sorted(seen), dtype=np.int64)
print(f"Total unique (q21..q16, w21..w25) tuples across ALL 3.13M inputs: {len(arr)}", flush=True)
T = {
    "q16": (arr >> 0) & 1, "q17": (arr >> 1) & 1, "q18": (arr >> 2) & 1,
    "q19": (arr >> 3) & 1, "q20": (arr >> 4) & 1, "q21": (arr >> 5) & 1,
    "w21": (arr >> 6) & 1, "w22": (arr >> 7) & 1, "w23": (arr >> 8) & 1,
    "w24": (arr >> 9) & 1, "w25": (arr >> 10) & 1,
}

def check_fn(in_names, out_name):
    mp = {}
    conf = 0
    for i in range(len(arr)):
        k = tuple(int(T[nm][i]) for nm in in_names)
        v = int(T[out_name][i])
        if k in mp and mp[k] != v: conf += 1
        mp[k] = v
    print(f"  {out_name} from {in_names}: unique_in={len(mp)}, conflicts={conf}")
    return conf == 0

print("\n=== Checking functional determinacy for ALL elimination orders ===")
# Order 1: replace q18 -> w23 FIRST, then compute w22 from (q21,q20,q19,q17,q16,w21,w23)!
check_fn(["q21","q20","q19","q18","q17","q16","w21"], "w23")
check_fn(["q21","q20","q19","q17","q16","w21","w23"], "w22")
# Order 2: replace q17 -> w22 FIRST, then compute w23 from (q21,q20,q19,q18,q16,w21,w22)!
check_fn(["q21","q20","q19","q18","q16","w21","w22"], "w23")
# Order 3: replace q19 -> w24 FIRST, or q20 -> w25 FIRST!
check_fn(["q21","q20","q19","q18","q17","q16","w21"], "w24")
check_fn(["q21","q20","q19","q18","q17","q16","w21"], "w25")
check_fn(["q21","q20","q18","q17","q16","w21","w24"], "w22")
check_fn(["q21","q20","q18","q17","q16","w21","w24"], "w23")
check_fn(["q21","q20","q18","q17","q16","w21","w22","w24"], "w23")
check_fn(["q21","q19","q18","q17","q16","w21","w25"], "w24")
check_fn(["q21","q19","q18","q17","q16","w21","w25"], "w22")
# Check simpler supports for w25 and w24!
check_fn(["q21","q20","q19","q18","q17"], "w25")
check_fn(["q21","q20","q19","q18"], "w25")
check_fn(["q21","q20","q19"], "w25")
check_fn(["q21","q20","q19","q18","q17"], "w24")
check_fn(["q21","q20","q19","q18","q17","q16"], "w24")
check_fn(["q21","q20","q19","q18","q17","q16"], "w23")
# Check q20 from (q21, q19, q18, q17, q16, w21, w24, w25)!
check_fn(["q21","q19","q18","q17","q16","w21","w25"], "q20")
check_fn(["q21","q19","q18","q17","w24","w25"], "q20")
# Check w24 from (q21, q20, q19, q18, q17) AND q19 from (q21, q20, q18, q17, q16, w21, w24)!
check_fn(["q21","q20","q18","q17","q16","w21","w24"], "q19")
# Check q18 from (q21, q20, q19, q17, q16, w21, w23)!
check_fn(["q21","q20","q19","q17","q16","w21","w23"], "q18")
# Check q17 from (q21, q20, q19, q18, q16, w21, w22)!
check_fn(["q21","q20","q19","q18","q16","w21","w22"], "q17")
# Check w22 from (q21, q20, q19, q18, q16, w21, w23)!
check_fn(["q21","q20","q19","q18","q16","w21","w23"], "w22")
# Check w22 from (q21, q20, q19, q17, q16, w21, w23, w24, w25)!
check_fn(["q21","q20","q19","q17","q16","w21","w23","w24","w25"], "w22")
# Check w23 from (q21, q20, q19, q18, q16, w21, w22, w24, w25)!
check_fn(["q21","q20","q19","q18","q16","w21","w22","w24","w25"], "w23")
