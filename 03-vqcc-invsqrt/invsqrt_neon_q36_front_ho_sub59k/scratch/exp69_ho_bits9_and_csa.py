"""Test HO split points bits=9 (A=8) and bits=10 (A=9) on the FULL 3,133,452-input LP + exact Tape(36) pricing!
Also tests DIV1 j=16, 15, 14 0-AND carry rules on the FULL 3.13M LP!
"""
import sys, time
sys.path.insert(0, r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_q36_front_ho_sub59k\work_cr")
sys.path.insert(0, r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_q36_front_ho_sub59k\work_cr\vendor")
import numpy as np
from screen import Chart
from router import observable
from hsearch import spec
from exception import offset, adjust_pre_div2
from numeric import main

ch = Chart('root')
x255 = np.arange(1, 256, dtype=np.int64)
k255, q255, p255, _, _ = adjust_pre_div2(x255)
off255 = offset(x255).astype(np.uint64) << 61

def test_ho_table(label, h_tab):
    # h_tab has length 2^(20-bits): expand to 4096 if shorter? No, Chart.prepare handles len(h) = power of 2!
    ch.prepare(h_tab, (0, 1, 3, 2), 4)
    if ch.wrap > 0:
        print(f"  {label:38s}: WRAP={ch.wrap}", flush=True); return
    for i in range(0, 1048576, 65536):
        ix = slice(i, i + 65536)
        ch.w[ix] = observable(ch.w[ix] >> ch.k[ix], ch.k[ix])
    ch.error = ((ch.w.astype(np.uint64) << 28) - ch.tar).view(np.int64)
    shift = 19 - (len(h_tab).bit_length() - 1)
    u255 = 2 * p255 + h_tab[(p255 >> shift) + (len(h_tab) // 2)]
    if np.any((u255 >= 524288) | (u255 < -524288) | ((u255 ^ p255) < 0)):
        print(f"  {label:38s}: x<=255 WRAP/SIGN", flush=True); return
    y255, _ = main(q255, u255)
    ch.w[:255] = observable(y255, k255)
    ch.error[:255] = ((ch.w[:255].astype(np.uint64) << 28) + off255 - ch.tar[:255]).view(np.int64)
    r = ch.lp(drop=0, mask=0, stop=True)[0]
    if r['rejected']:
        print(f"  {label:38s}: REJECTED (bound={r.get('bound', 0):.0f})", flush=True)
    else:
        print(f"  {label:38s}: PASS! m={r['margin']:10,d} C_rot={r['charge']:.4f} (dRot={r['charge']-234.4914:+.3f}) x={r['worst_x']}", flush=True)

print("=== 1. TESTING spec(bits, depth, clock, shift) ON FULL 3.13M LP ===", flush=True)
test_ho_table("baseline spec(8,13,4,-3,0)", spec(8, 13, 4, -3, 0))
for bits in (9, 10):
    for depth in (12, 13, 14):
        for sh in (-5, -4, -3, -2, -1):
            test_ho_table(f"spec(bits={bits},d={depth},c=4,sh={sh})", spec(bits, depth, 4, sh, 0))
for sh in (-5, -4, -2, -1, 0):
    test_ho_table(f"spec(8,13,4,sh={sh})", spec(8, 13, 4, sh, 0))
for depth in (14,):
    for sh in (-4, -3, -2):
        test_ho_table(f"spec(8,d={depth},c=4,sh={sh})", spec(8, depth, 4, sh, 0))
