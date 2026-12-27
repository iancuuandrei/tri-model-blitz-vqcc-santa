"""Check:
1. On ALL 3,133,452 legal inputs x, which bits of T[0..11] EVER change during LIFT_ADD!
   (Wait: if T[8..10] change only on a few inputs or NEVER, how many bits does LIFT_ADD actually need?!)
2. Exact minimum AND count of M = S_lw + S_4 (and H = (M - b0)//2) using column compression / factoring!
3. Check if high[0] can be freed before upper bits of LIFT_ADD (C=3 -> C=4)!
"""
import sys
sys.path.insert(0, r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_q36_front_ho_sub59k\work_cr")
sys.path.insert(0, r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_q36_front_ho_sub59k\work_cr\vendor")
import numpy as np
from numeric import M
from exception import adjust_pre_div2
from folded import correction
import invsqrt_fc_narrow as NW

# Run adjust_pre_div2 on ALL 3,133,452 inputs!
x = np.arange(1, 3133453, dtype=np.int64)
k_route, q_in, P, D_in, _ = adjust_pre_div2(x)
h_cor = correction()
u = 2 * P + h_cor[(P >> 7) + 2048]

# Remember: P is 19-bit signed (bits 0..18). T = P[7:] = bits 7..18 of P (12 bits: T[0]=bit7 .. T[11]=bit18=sign).
# u = 2*P + C -> bits 8..19 of u are T_after[0..11] (12 bits)!
# Wait: before LIFT_ADD, L = P[:7] + low_words -> carries out into `carry` (c0, c1),
# and LIFT_ADD adds (carry + high) to T[:-1] = T[0..10]!
T_before = (P >> 7) & 0xFFF
T_after  = (u >> 8) & 0xFFF
diff = T_before ^ T_after
print("Which bits of T[0..11] EVER change during LIFT_ADD across all 3,133,452 inputs:")
for b in range(12):
    cnt = int(np.count_nonzero((diff >> b) & 1))
    print(f"  T[{b:2d}] (P bit {b+7:2d}): changed on {cnt:7d} / 3,133,452 inputs")

# Check the delta = (T_after - T_before) mod 2^12 (signed):
delta = ((T_after - T_before + 2048) & 4095) - 2048
vals, cnts = np.unique(delta, return_counts=True)
print("\nUnique values of (T_after - T_before) [this is C_high added by LIFT_ADD!]:")
for v, c in zip(vals, cnts):
    print(f"  delta = {v:+3d}: {c:7d} inputs")

# Check max carry propagation bit in T_before + delta (where delta is added to T[0..10]):
# Actually, if T[8..10] changed on SOME inputs, wait: WHY did undo() work?
# Check if T[8..10] changed ONLY when lift_neg(carry, fold(T_before,3)) == lift_neg(carry, fold(T_after,3))!
# Let's check exact max bit that changes!
max_b = max(b for b in range(12) if np.any((diff >> b) & 1))
print(f"\nMax bit of T that EVER changes: T[{max_b}]")
if np.any((diff >> 8) & 1):
    idx = np.where((diff >> 8) & 1)[0]
    print(f"  T[8] changes on {len(idx)} inputs! First 5: P={P[idx[:5]]}, T_bef={T_before[idx[:5]]}, T_aft={T_after[idx[:5]]}, delta={delta[idx[:5]]}")

# ALSO CHECK: What is NW.plan(L, C) for LIFT_ADD (n=11, L=9) at C=3 vs C=4, and split into (3-bit + 8-bit)!
print("\nLIFT_ADD pebbling costs (current n=11, L=9, C=3):")
for L in range(5, 10):
    for C in (2, 3, 4, 5):
        p = NW.plan(L, C)
        if p[0] is not None:
            # Estimate rev Toffoli cost from plan: each place=1, top=1, ghost=0.5? Let's print plan!
            places = sum(1 for m in p[0] if m[0] == 'place')
            tops   = sum(1 for m in p[0] if m[0] == 'top')
            ghosts = sum(1 for m in p[0] if m[0] == 'ghost')
            print(f"  L={L} C={C}: places={places} top={tops} ghosts={ghosts} (plan len={len(p[0])})")
