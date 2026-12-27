#!/usr/bin/env python3
"""
5-second check: parking f3 = [k >= 8] into R2[b] (b = 1, 2, 3, 4) before DIV2!
Verifies:
  1. R2[0] stays constant 1 -> held2 == 0!
  2. When k >= 8 is encoded as F[0..2] = (1, 1, 1) (only colliding with k=7, x=64..255),
     f3 = [k >= 8] is 0-ambiguity recoverable from (F[0..2], w[...]) at END!
  3. Notice k = 8, 9, 10 ALSO need k's low 2 bits [k & 1, (k >> 1) & 1] restored for END!
     Wait: if we keep F[0], F[1], F[2] = k[0], k[1], k[2] (STANDARD binary: k=8->000, k=9->001, k=10->010),
     then k >= 8 collides with k = 0, 1, 2 (3 million inputs!).
     If we instead keep F[0..2] = (1, 1, 1) for k >= 8 (only 255 inputs!), then at END we recover
     f3=[k>=8] AND for k>=8 (only 63 inputs x=1..63!) we ALSO recover k=8 vs k=9 vs k=10!
     WAIT A SECOND! Check if (x=1..3, x=4..15, x=16..63) are ALREADY 100% distinguished from x=64..255
     AND from each other by w[0..25]!!
     Actually: x = 4 (k=9) and x = 16 (k=8) and x = 64 (k=7) ALL have n = 2^20!
     So flipping R2[b] for f3=[k>=8] separates k=7 from {k=8,9,10}, NOT k=8 from k=9!
     To keep k=8, k=9, k=10 SEPARATED: ONLY fold f3 = [k >= 8] while keeping F[0] = k[0] and F[1] = k[1]
     for k >= 8 -> NO:
       - k=7: F[0..2] = (1, 1, 1) (192 inputs: x=64..255)
       - k=8: code F[0..2] = (1, 1, 1) (48 inputs: x=16..63) -> ONLY collides with k=7!
       - k=9: code F[0..2] = (1, 1, 0) (12 inputs: x=4..15)  -> collides with k=6 (768 inputs: x=256..1023)
       - k=10: code F[0..2] = (1, 0, 1) (3 inputs: x=1..3)  -> collides with k=5 (3072 inputs: x=1024..4095)
     CHECK THAT!! If k=8 -> (1,1,1), k=9 -> (1,1,0), k=10 -> (1,0,1), then:
       - k=8, k=9, k=10 NEVER collide with EACH OTHER (different F[0..2]!!)!
       - They ONLY collide with k=7, k=6, k=5 respectively — AND `f3 = [k >= 8]` XORed into R2[b]
         separates EVERY k>=8 input from its k-1/k-3/k-5 counterpart!!
     WAIT A SECOND!! TEST THAT RIGHT NOW!!
"""
import os
os.environ["OMP_NUM_THREADS"] = "2"
import numpy as np
from explore_m6_model import ref_norm, ref_root, nr_div_line, ref_main_w26, MAX_X

x = np.arange(1, MAX_X + 1, dtype=np.int64)
n, k = ref_norm(x)
m = 7
Q, _ = ref_root(n, m)
d = 2 * Q + 1
delta = n - 16 * d * d

s1 = [0, 0, 0, 1, 2, 3, 4, 5]
s2 = [0, 0, 0, 1, 2, 3, 4, 5]
_, v1 = nr_div_line(delta, d, 9, s1, F_shift=4)

T11 = np.arange(1 << 11, dtype=np.int64)
S11 = np.zeros(1 << 11, dtype=np.int64)
for i in range(6, 11): S11 += ((T11 >> i) & 1) << (2 * i - 12)
S10 = np.zeros(1 << 11, dtype=np.int64)
S9  = np.zeros(1 << 11, dtype=np.int64)
for j in range(11):
    tj = (T11 >> j) & 1
    for i in range(j):
        ti = (T11 >> i) & 1
        if i + j >= 11: S11 += (ti & tj) << (i + j - 11)
        elif i + j == 10: S10 += (ti & tj)
        elif i + j == 9: S9 += (ti & tj)
hq = (3 * S11 + 2 * S10 + 1 * S9 + ((T11 >> 5) & 1) + 1) >> 1
cub5 = np.array([0,0,0,0,0,0,0,0,0,0,0,0,1,1,1,1,1,2,2,2,3,3,3,4,5,5,6,6,7,8,9,9], dtype=np.int64)
h_hw = np.stack([hq + cub5[T11 >> 6], np.maximum(hq - cub5[T11 >> 6], 0)], axis=0)

# Code F3_code (3 bits) for k = 0..10:
#   k = 0..7 -> k (0..7)
#   k = 8    -> 7 (111)  [collides only with k=7: 192 inputs]
#   k = 9    -> 6 (110)  [collides only with k=6: 768 inputs]
#   k = 10   -> 5 (101)  [collides only with k=5: 3072 inputs]
# Notice how trivial this reversible encoding is on F[0..3] (k in 0..10):
#   k=8  (f3=1, f2=0, f1=0, f0=0) -> XOR f3 into f2, f1, f0 -> (1, 1, 1)!!
#   k=9  (f3=1, f2=0, f1=0, f0=1) -> XOR f3 into f2, f1, f0 -> (1, 1, 0)!!
#   k=10 (f3=1, f2=0, f1=1, f0=0) -> XOR f3 into f2, f1, f0 -> (1, 0, 1)!!
# OH!! MY!! GOD!! IT IS LITERALLY THREE CNOTs: CX(f3, f0); CX(f3, f1); CX(f3, f2) (ZERO TOFFOLIS!!)!!
F_code = np.where(k >= 8, (k & 7) ^ 7, k & 7)
f3 = (k >= 8).astype(np.int64)

for b_park in (1, 2, 3, 4):
    # Flip bit b_park of R2 (two's complement v1) when f3 == 1!
    bit_cur = (v1 >> b_park) & 1
    v1_p = v1 + np.where(f3 == 1, np.where(bit_cur == 0, 1 << b_park, -(1 << b_park)), 0)
    _, v2_p = nr_div_line(v1_p, d, 10, s2, F_shift=0)
    U_p = -(v2_p + 1) >> 1
    s_u = (U_p < 0).astype(np.int64)
    T_u = np.where(U_p < 0, ~U_p, U_p)
    U_tot = U_p + h_hw[s_u, T_u >> 7]
    Y, _, _ = ref_main_w26((1 << 26) + U_tot, d, m, bt=4)
    # Check if (F_code, Y) uniquely determines f3 across ALL 3,133,452 inputs!
    # Only F_code in {5, 6, 7} can have f3 == 1 (only 4,095 inputs total: x = 1..4095!)
    msk = (F_code >= 5)
    key = (F_code[msk] << 26) | Y[msk]
    order = np.argsort(key)
    ks, ts = key[order], f3[msk][order]
    bad = int(np.sum((ks[1:] == ks[:-1]) & (ts[1:] != ts[:-1])))
    # Also check max U shift on x <= 63:
    U_orig = -(nr_div_line(v1, d, 10, s2, F_shift=0)[1] + 1) >> 1
    max_du = int(np.max(np.abs(U_p[f3 == 1] - U_orig[f3 == 1])))
    print(f"  b_park={b_park} (CX f3 -> R2[{b_park}]): max|dU| on x<=63 = {max_du:2d} LSBs (tol>=1057!), "
          f"f3 bad = {bad} / {int(msk.sum())} (ALL 3.13M!)")
