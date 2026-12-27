#!/usr/bin/env python3
"""Check exact m=6 R25 chain (bits 3..8), and check exact formulas for row 24 & row 23 at Q=36!"""
import sys, numpy as np
from pathlib import Path
WORK = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_v155_q35_tools")
SRC = WORK / "v155_src/srcM"; TOOLS = WORK / "v155_src/tools"
sys.argv.append(str(SRC))
sys.path.insert(0, str(SRC)); sys.path.append(str(TOOLS))
import invsqrt_fc_g8 as F8, r37_inv_40_model as RM, r54_inv_tail_dc as DC

x = np.arange(1, 3133452 + 1, dtype=np.int64)
n6, k6, Q6, d6, delta6 = F8.ref_chain(x, 6)
v6 = (d6 >> 1) & 63
_, q1, _ = DC.div_trace(delta6 << 4, d6, 11, [0,0,0,1,2,3,4])
_, P, _ = DC.div_trace(q1, d6, 11, [0,0,0,1,2,3,4])
y6 = -((P + 1) >> 1); T6 = y6 >> 6
U6 = 2 * y6 + np.round(RM.f_ideal((T6 + 0.5) * 128.0) - (T6 + 0.5) * 128.0).astype(np.int64)

N = (np.int64(1) << 34) + (U6 << 7)
R26 = N - (d6 << 26)
R25 = R26 - (d6 << 25)
d24 = (R25 < 0).astype(np.int64)
R24 = R25 + np.where(d24 == 1, d6 << 24, -(d6 << 24))
d23 = (R24 < 0).astype(np.int64)
R23 = R24 + np.where(d23 == 1, d6 << 23, -(d6 << 23))
d22 = (R23 < 0).astype(np.int64)

r25w = (R25 >> 25) & 511
r24w = (R24 >> 24) & 511
r23w = (R23 >> 23) & 511

def check_det(name, cols, tgt):
    code = np.zeros(len(tgt), dtype=np.int64)
    for i, c in enumerate(cols): code |= (c & 1) << i
    u, inv = np.unique(code, return_inverse=True)
    mx = np.zeros(len(u), dtype=np.int64); mn = np.ones(len(u), dtype=np.int64)
    np.maximum.at(mx, inv, tgt & 1); np.minimum.at(mn, inv, tgt & 1)
    bad = int((mx != mn).sum())
    print(f"  {name:42s}: {len(cols)} ins, {len(u)}/{1<<len(cols)} pats, conf={bad}")

vb = [(v6 >> i) & 1 for i in range(6)]
# 1. R25 chain: bit b from (v, bit b-1)
for b in range(4, 9):
    check_det(f"R25[{b}] from (v0..5, R25[{b-1}])", vb + [(r25w >> (b - 1)) & 1], (r25w >> b) & 1)
# Check d24 = R25[8] from (v0..5, R25[3]) or (v0..5, R25[4]) or (v0..5, R25[5])!
for b in (3, 4, 5, 6, 7):
    check_det(f"d24 from (v0..5, R25[{b}])", vb + [(r25w >> b) & 1], d24)
# Check framed R25[b] (w_b' = R25[b] ^ d24) from (v, d24, framed R24[b])!
# Wait: R24 window bit j (p=24+j) aligns with R25 bit j-1 (p=25+(j-1))!
# Framed R25 bit b sits on tgt[b+1] of row 24!
# Let's check framed R25[6] (= tgt[7]) from (v, d24, framed R24[6] = tgt[6])!
r24f = r24w ^ np.where(d24 == 1, 511, 0)
r25f = r25w ^ np.where(d24 == 1, 511, 0)
check_det("R25f[6] from (v, d24, R24f[6])", vb + [d24, (r24f >> 6) & 1], (r25f >> 6) & 1)
check_det("R25f[5] from (v, d24, R24f[5])", vb + [d24, (r24f >> 5) & 1], (r25f >> 5) & 1)
check_det("R24f[7] from (v, d24, R24f[6])", vb + [d24, (r24f >> 6) & 1], (r24f >> 7) & 1)
check_det("R24f[8]=d23f from (v, d24, R24f[7])", vb + [d24, (r24f >> 7) & 1], (r24f >> 8) & 1)
check_det("R24f[8]=d23f from (v, d24, R24f[6])", vb + [d24, (r24f >> 6) & 1], (r24f >> 8) & 1)
# Also check row 23 top bit (d22) and R24[7] from (v, d23, R23f[7])!
r23f = r23w ^ np.where(d23 == 1, 511, 0)
r24f23 = r24w ^ np.where(d23 == 1, 511, 0)
check_det("R24f23[7] from (v, d23, R23f[7])", vb + [d23, (r23f >> 7) & 1], (r24f23 >> 7) & 1)
check_det("R23f[8]=d22f from (v, d23, R23f[7])", vb + [d23, (r23f >> 7) & 1], (r23f >> 8) & 1)
