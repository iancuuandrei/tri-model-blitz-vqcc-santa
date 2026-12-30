# SPDX-License-Identifier: Apache-2.0
"""Verify exact algebra of END.router r=0 (lines 303-384 of skip/router.py) on ALL k=0..9!
Tests whether deleting BOTH c.cswap(l, d[5], d[4]) calls (-2.00 T) + replacing mux(20) with our
2.00-T (u=M_5; cswap(h, u, t1)) + delaying phase(28) to line 381 (where k9 is ALREADY live!)
saves -1.00 T in END.router (101.50 -> 100.50 T) at Q=36 with 0 extra qubits and 0 numeric change!
"""
import os, sys
from pathlib import Path
for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

SKIP_ROOT = Path(__file__).resolve().parents[2] / "council58" / "skip"
sys.path.insert(0, str(SKIP_ROOT))
sys.path.insert(0, str(SKIP_ROOT / "vendor"))

import numpy as np
from router import observable

# Trace exact (a, b, l, h) at entry to r=0 and at line 381 (after term_exit(0) + x(l); cx(l, h); k9=h&a)!
print("k | a b l0 h0 | r0_in: l_pre h_pre | J(r0)       | out_28 (obs>>28) | out_32 | out_20 | line381: a b l_f h_f k9")
print("-" * 115)
for k in range(10):
    a = (k >> 0) & 1; b = (k >> 1) & 1; l = (k >> 2) & 1; h = (k >> 3) & 1
    l0, h0 = l, h
    # term_exit for r=3, 2, 1
    for r in (3, 2, 1):
        t = int((a == (r & 1)) and (b == ((r >> 1) & 1)))
        h ^= (t & l)
        l ^= t
    l_pre, h_pre = l, h
    # Compute J in term_enter(0)
    # eq(0) = (~a & ~b), _linear(0) = a ^ b ^ 1
    # Wait: term_enter(0) does: t = eq(0), z = t & (~q) ^ (a ^ b ^ 1)!
    eq0 = int(a == 0 and b == 0)
    lin0 = a ^ b ^ 1
    if eq0:
        j_str = "q" if lin0 == 1 else "~q"
    else:
        j_str = str(lin0)
    # What is (l_pre & J) ^ (h_pre & M5) in skip?
    # Note M5 = D4 if l_pre else D5!
    # Check actual observable(y, k) bit 28, 32, 20 for symbolic y!
    # Test with random 25-bit y and see which bit of y appears at bit 28, 32, 20!
    def which_bit(pos):
        # Probe constant + linear in y[0..24]
        y0 = np.array([0], dtype=np.int64)
        k_arr = np.array([k], dtype=np.int64)
        c0 = int((observable(y0, k_arr)[0] >> pos) & 1)
        deps = []
        for bi in range(25):
            yb = np.array([1 << bi], dtype=np.int64)
            cb = int((observable(yb, k_arr)[0] >> pos) & 1)
            if cb ^ c0:
                deps.append(f"y{bi}")
        return ("1^" if c0 else "") + ("^".join(deps) if deps else ("0" if not c0 else ""))
    # Also check what d[0..5] hold at r=0 after first() + switch()!!
    # At r=0, d[g] = word[4*g] after first() + switch()!
    # Trace term_exit(0) + line 379-380!
    t0 = eq0
    h_post = h_pre ^ (t0 & l_pre)
    l_post = l_pre ^ t0
    l_f = l_post ^ 1
    h_f = h_post ^ l_f
    k9 = h_f & a
    print(f"{k} | {a} {b}  {l0}  {h0} |     {l_pre}     {h_pre} | {j_str:11s} | {which_bit(28):16s} | {which_bit(32):6s} | {which_bit(20):6s} |          {a} {b}   {l_f}   {h_f}  {k9}")
