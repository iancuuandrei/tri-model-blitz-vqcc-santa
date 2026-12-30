#!/usr/bin/env python3
"""Explore Q35 m=7 MAIN + END component structures:
1. Check SPEC[16..13] and w22 care sets & 2-wire / shear-style synthesis feasibility.
2. Check q17 and q18 restore orderings (q17 first vs q18 without q17 then q17 after q18..q21).
3. Check 29-bit END/unscale (without q17): rank-1 POST_Q1, stump POST_Q2, 1-product p9!
4. Check w21 (=q26) and q17 compression opportunities (shared terms, HMR+CANDC, 2-ancilla circuits).
5. Check whether U[0] has any low-degree relation to (U[1..19], v).
"""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import sys, itertools
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "src"
C58 = Path(__file__).resolve().parents[1] / "council58"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "vendor"))

import core, formulae, reduced, scale, idle, folded, exception as E
from prefix import solve
import invsqrt_fw_chiprog as CP

base = np.load(C58 / "base.npy", mmap_mode="r")
print("Loaded base.npy:", len(base), base.dtype, flush=True)

# 1. Check CP.schedule on SPEC[13..16], w22, w23, w24b, q18, q19, q20 for budgets 1, 2, 3!
print("\n=== 1. Existing formulae budgets ===")
for nm in ("w22", "w23", "w24", "w24b", "q18", "q19", "q20", "frame16", "frame15", "frame14"):
    prog = getattr(formulae, nm)
    n = len(prog["inputs"])
    ng = len(prog["gates"])
    s0 = [CP.schedule(prog, n, b) is not None for b in (1, 2, 3)]
    sa = [CP.schedule_acc(prog, n, b) is not None for b in (1, 2, 3)]
    print(f"  {nm:8s}: n={n} gates={ng} sched(1,2,3)={s0} sched_acc(1,2,3)={sa}")

# 2. Check SPEC[16..13] care sets and structure!
print("\n=== 2. Extract exact SPEC[16..13], w22, w21, q17, q18 care sets from base.npy ===")
# Sample all 3,133,452 rows in chunks!
N = len(base)
spec_tabs = {t: {} for t in (16, 15, 14, 13)}
w22_tab = {}
w21_tab = {}
q17_from_w = {}       # (q16, w19..w25) -> q17
q17_after_q = {}      # (q16, q18, q19, q20, q21, w19, w20, w21) -> q17
q18_no_q17 = {}       # (q16, w19..w25) -> q18
q18_no_q17_wide = {}  # (q15, q16, w18..w25) -> q18
q17_at_entry = {}     # (q16, q18..q21, w20, w21) -> q17
q17_no_q18_entry = {} # (q15, q16, q18..q21, w19, w20, w21) -> q17

def update_tab(tab, keys, vals):
    uk = np.unique((keys.astype(np.int64) << 1) | vals.astype(np.int64))
    for z in uk.tolist():
        k, v = z >> 1, z & 1
        if k in tab and tab[k] != v:
            tab[k] = -1
        elif k not in tab:
            tab[k] = v

for lo in range(0, N, 500000):
    sl = slice(lo, min(lo + 500000, N))
    d0 = base[sl]
    q = d0["q"].astype(np.int64)
    v = q - 128
    u = d0["u"].astype(np.int64) ^ d0["f"].astype(np.int64)
    d = 2 * q + 1
    y, r = idle.main(q, u)
    # Note: y bits are w1..w25 at bit 0..24 (i.e. w_{j+1} = (y >> j) & 1)!
    # Check: w21 = (y>>20)&1, w22 = (y>>21)&1, w23 = (y>>22)&1, w24 = (y>>23)&1, w25 = (y>>24)&1
    # Check SPEC[16..13]: in reduced.py, SPEC[t] takes v[8-g[1]:] + [reg[22]] -> outputs y_flip!
    # Trace exact non-restoring remainder R_t:
    rem = (1 << 27) + u - 3 * d * (1 << 17)
    for t in (16, 15, 14, 13):
        s = (rem >= 0).astype(np.int64)
        # In reduced.py reverse, inputs to SPEC[t] are (v[8-n:], rem_bit22_in_prev_frame)
        # Let's check exact inputs of SPEC[t] directly by running reduced.py's spec later;
        # here check q17, q18, w21, w22!
        rem = rem - (2 * s - 1) * (d << t)

    w18_25 = (y >> 17) & 0xFF
    w19_25 = (y >> 18) & 0x7F
    w19_21 = (y >> 18) & 0x7
    w20_21 = (y >> 19) & 0x3
    q15 = v & 1
    q16 = (v >> 1) & 1
    q17 = (v >> 2) & 1
    q18 = (v >> 3) & 1
    q18_21 = (v >> 3) & 0xF

    update_tab(w21_tab, (v << 1) | ((y >> 19) & 1), (y >> 20) & 1)
    update_tab(w22_tab, ((v >> 1) << 1) | ((y >> 20) & 1), (y >> 21) & 1)
    update_tab(q17_from_w, (w19_25 << 1) | q16, q17)
    update_tab(q18_no_q17, (w19_25 << 1) | q16, q18)
    update_tab(q18_no_q17_wide, (w18_25 << 2) | (q16 << 1) | q15, q18)
    update_tab(q17_after_q, (q18_21 << 4) | (w19_21 << 1) | q16, q17)
    update_tab(q17_at_entry, (q18_21 << 3) | (w20_21 << 1) | q16, q17)
    update_tab(q17_no_q18_entry, (q18_21 << 5) | (w19_21 << 2) | (q16 << 1) | q15, q17)

def report_tab(name, tab, nbits):
    confl = sum(1 for v in tab.values() if v == -1)
    print(f"  {name:35s}: cares={len(tab):4d}/{1<<nbits:4d}  conflicts={confl}", end="")
    if confl == 0 and len(tab) <= 512:
        pts = sorted(tab.keys())
        y_val = sum(tab[p] << i for i, p in enumerate(pts))
        cols = []
        for deg in range(nbits + 1):
            for item in itertools.combinations(range(nbits), deg):
                m = sum(1 << j for j in item)
                cols.append(sum(int((p & m) == m) << i for i, p in enumerate(pts)))
            if solve(cols, y_val) is not None:
                print(f"  min_deg={deg}")
                break
    else:
        print()

report_tab("w21(v[0..6], w20)", w21_tab, 8)
report_tab("w22(v[1..6], w21)", w22_tab, 7)
report_tab("q17(q16, w19..w25)", q17_from_w, 8)
report_tab("q18(q16, w19..w25) [NO q17!]", q18_no_q17, 8)
report_tab("q18(q15, q16, w18..w25) [NO q17!]", q18_no_q17_wide, 10)
report_tab("q17(q16, q18..21, w19..21)", q17_after_q, 8)
report_tab("q17(q16, q18..21, w20..21)", q17_at_entry, 7)
report_tab("q17(q15, q16, q18..21, w19..21)", q17_no_q18_entry, 9)

# 3. Check 29-bit unscale WITHOUT q17!
print("\n=== 3. Check 29-bit END/unscale WITHOUT q17 (x=1..255) ===")
x255 = np.arange(1, 256, dtype=np.int64)
k_route, q_in, P, D_in, k_orig = E.adjust_pre_div2(x255)
h_cor = folded.correction()
u255 = 2 * P + h_cor[(P >> 7) + 2048]
y255, r255 = idle.adjusted(q_in, u255, k_route)
v255 = q_in - 128
from rare import cols
post29 = cols(y255, 25) + cols(v255, 2) + cols(r255, 2)  # 29 bits, NO v[2] (q17)!
# Check POST_Q1: we want a rank-1 quadratic q1(post29) such that q1 == 1 on ALL k_orig>=8 (x=1..63),
# and q1 == 0 on as many k_orig==7 (x=64..255) as possible!
# Wait: how does POST_Q1 work in scale.py? Let's inspect what POST_Q1 evaluates to on x=1..255!
post30 = cols(y255, 25) + cols(v255, 3) + cols(r255, 2)
X30 = np.column_stack([np.ones(255, dtype=np.int64)] + post30)
L0, La, Lb = scale.POST_Q1
q1_30 = scale._mask_eval(X30, L0) ^ (scale._mask_eval(X30, La) & scale._mask_eval(X30, Lb))
print("  Original POST_Q1 on 30-bit: ones on k>=8:", int(q1_30[:63].sum()), "/63, ones on k==7:", int(q1_30[63:].sum()), "/192")
print("  Does original POST_Q1 even use bit 27 (q17=v[2])?!", [(m >> 28) & 1 for m in scale.POST_Q1])
print("  Does original POST_Q2_STUMP even use bit 27 (q17=v[2])?!", [(m >> 28) & 1 for m in scale.POST_Q2_STUMP])
from class_opt import one_product
p9_29 = one_product([w[:63] for w in post29], (k_route[:63] != 9).astype(int))
print("  1-product p9 on 29-bit:", p9_29 is not None)
