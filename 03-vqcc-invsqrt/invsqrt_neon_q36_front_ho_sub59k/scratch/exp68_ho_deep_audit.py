"""Deep structural audit of HO (FIVE + LIFT + RECOVER = 134.75 T -> already 134.00 T with RECOVER -0.50 & LIFT -0.25):
Tests THREE unexplored ideas for big HO savings:
  1. Split point A = 8 (L = P[:8], T = P[8:], 11 bits) vs A = 7 (L = P[:7], T = P[7:], 12 bits)
     - Wait: at A = 8, L is 8 bits (0..255), T is 11 bits, LIFT_ADD is 10 bits (C=3 -> 12.00 vs 14.25 = -2.25 T, fwd 9 vs 10 = -1 T -> -3.25 T!).
     - How many bits is carry at A = 8? What is the care-set size of carry[1] at A = 8?
  2. Column-level / fused FIVE: exact bit count & FA lower bound of FIVE (43 input bits -> 9 output bits = 34 FAs fwd!).
     - Why does work_cr FIVE pay 46.00 fwd (37 adder + 9 ANDs) instead of 34 + cube?
     - Check how much of FIVE's 95.50 T comes from row 4 (19.0 T) + row 3 (16.5 T) + last_word (22.5 T) = 58.0 T!
  3. Check if `h_cor` has a BETTER (cheaper to compute!) HO table with the SAME or BETTER LP margin
     using `work_cr/hsearch.py`!
"""
import sys
sys.path.insert(0, r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_q36_front_ho_sub59k\work_cr")
sys.path.insert(0, r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_q36_front_ho_sub59k\work_cr\vendor")
import numpy as np
from folded import correction
from scale import cols

# Check A = 7, 8, 9, 10 exact care-set and carry ranges for y = 2*p + h_cor[t + 2048]!
h = correction()
p = np.arange(-262144, 262144, dtype=np.int64)
t7 = p >> 7
y = 2 * p + h[t7 + 2048]
keep = (y < 524288) & (y >= -524288) & ((y ^ p) >= 0)
pk = p[keep]; yk = y[keep]

print("=== 1. SPLIT POINT A=7, 8, 9, 10 AUDIT (exact y = 2*p + h_cor) ===")
for A in (7, 8, 9, 10):
    # L = p mod 2^A, T_A = p >> A (19 - A bits)
    # After FIVE into L (A bits) + carry:
    # Note: y = 2*p + h_cor => y >> (A+1) = (p >> A) + delta_A, where delta_A = (y >> (A+1)) - (p >> A)!
    dA = (yk >> (A + 1)) - (pk >> A)
    # Also check how many bits of carry FIVE produces into L (width A):
    # FIVE adds h_half = (h_cor + 680) // 2? Wait: at A=7, h_cor in [-13, 2041], so (h_cor + 680)//2 in [333, 1360]?
    # Wait: S_5(T) = (h_cor[T] + const) mod 2^(A+1)? No, in folded.py, FIVE computes L_new + 2^A * carry = L + S_5(T)!
    # Here S_5(T) is the EXACT sum of the 5 triangular rows (independent of A, except constant mod 2^10 = 344)!
    # Max S_5(T) over T in [-2048..2047]:
    #   last_word <= 26, row 4 <= 48, row 3 <= 64, row 2 <= 256, row 1 <= 512 -> sum <= 906!
    #   Actually exact sum: h_cor[T] = 2 * S_5(T) - 680 + parity + 256*lift...
    # Let's check delta_A range directly!
    print(f"  A={A:2d} (len(L)={A:2d}, len(T)={19-A:2d}, LIFT_n={18-A:2d}): delta_A in [{dA.min():+d}, {dA.max():+d}]", flush=True)
    # Check if (y >> (A+1))'s top 5 folded bits + y[A] + (dA & 1) uniquely determine (dA >> 1) & 1!
    for nf in (3, 4, 5):
        z_top = cols(((yk >> (A + 1)) ^ (yk >> 23)) >> (18 - A - nf), nf)
        bit_topL = (yk >> A) & 1
        c0 = dA & 1
        c1 = (dA >> 1) & 1
        keys = sum(arr << j for j, arr in enumerate(z_top + [bit_topL, c0]))
        # Count collisions on c1
        u_keys, inv = np.unique(keys, return_inverse=True)
        # Check if any key has both c1=0 and c1=1
        has0 = np.zeros(len(u_keys), dtype=bool)
        has1 = np.zeros(len(u_keys), dtype=bool)
        has0[inv[c1 == 0]] = True
        has1[inv[c1 == 1]] = True
        n_col = int(np.sum(has0 & has1))
        if n_col == 0:
            print(f"       nf={nf} folded bits: 0 collisions! care_set={len(u_keys)} patterns, c1==1 on {int(np.sum(c1==1))}/{len(c1)} ({100*np.mean(c1):.2f}%)", flush=True)
            break
    else:
        print(f"       nf<=5 still has {n_col} collisions!", flush=True)

# 2. Inspect hsearch.py and h1.py!
import inspect, hsearch, h1
print("\n=== 2. hsearch.py ===")
print(inspect.getsource(hsearch))
print("\n=== 3. h1.py ===")
print(inspect.getsource(h1))
