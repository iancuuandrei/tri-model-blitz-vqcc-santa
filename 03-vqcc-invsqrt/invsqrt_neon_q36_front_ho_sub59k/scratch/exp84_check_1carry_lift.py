"""TEST THE 1-CARRY ZERO-RECOVER HO BREAKTHROUGH!!
Checks if (c0, z0..z_{m-1}) UNIQUELY determines the full 4-bit lift C = (2*P_low + h(T)) >> 8 (mod 2^4)
on ALL 3,133,452 legal inputs (and on all 2^19 P values!) — eliminating carry[1] AND the ENTIRE 8.5-T RECOVER stage,
shrinking row 2 & row 1 in FIVE by 1 bit AND adding +1 free wire to FIVE & LIFT_ADD!!
"""
import sys
sys.path.insert(0, r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_q36_front_ho_sub59k\work_cr")
sys.path.insert(0, r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_q36_front_ho_sub59k\work_cr\vendor")
import numpy as np
from folded import correction
from numeric import frontend

h = correction()
# First check on ALL P in [-261123, 261123] (or exact legal P from frontend? Let's check BOTH!)
# Wait: T = P >> 7 in [-2040, +2040], L = P & 127 in [0, 127]
# Let's load exact reachable P from work_cr/tmp/root.npz!
d = np.load(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_q36_front_ho_sub59k\work_cr\tmp\root.npz")
P_reach = np.unique(d['p'])
print(f"Unique reachable P: {len(P_reach):,} (range [{P_reach.min()}, {P_reach.max()}])")

# Compute exact lift C = ((2*P + h[(P>>7)+2048]) >> 8) - (P >> 7)  (Wait: let's check exact definition in work_cr!)
# N_reg = 2*P + h[(P>>7)+2048] = 256*T + 2*L + h[T+2048]
# So T_new = N_reg >> 8 = T + ((2*L + h[T+2048]) >> 8)!
# Thus lift_val = (2*L + h[T+2048]) >> 8 (signed/unsigned in [-1, +8]!)
# And in work_cr, L+carry holds (L + (h[T+2048] >> 1)) mod 512, so c0 = ((2*L + h[T+2048]) >> 8) & 1 = lift_val & 1!
# Wait: check exact sign of h[T+2048] >> 1!
T = P_reach >> 7
L = P_reach & 127
ht = h[T + 2048]
lift_val = (2 * L + ht) >> 8
print(f"lift_val range: [{lift_val.min()}, {lift_val.max()}], unique: {np.unique(lift_val)}")

c0 = lift_val & 1
c1 = (lift_val >> 1) & 1
# Folded bits of T: T is 12-bit signed (bits 0..11, sign bit is bit 11 = T<0)
# fold(T, m): z_j = ((T >> (10 - j)) & 1) ^ ((T >> 11) & 1) for j=0..m-1?
# Wait: check h1.py: fold(c, T, n) returns T[-1-n : -1] XORed with T[-1]!
# T[-1] is bit 11 (sign). T[-2] is bit 10 (MSB of magnitude), T[-3] is bit 9, T[-4] is bit 8, ...
# In work_cr/folded.py: carry + fold(c, T, 3) passes [c0, c1, T[8]^sign, T[9]^sign, T[10]^sign] = (c0, c1, z0, z1, z2)!
sign = (T >> 11) & 1
z_bits = [((T >> (10 - k)) & 1) ^ sign for k in range(8)]  # z_bits[0]=MSB(bit10), z_bits[1]=bit9, ...

# Verify baseline (c0, c1, z_bits[0..2]) has 0 collisions!
for m in range(2, 8):
    key2 = c0 | (c1 << 1)
    key1 = c0.copy()
    for k in range(m):
        key2 |= z_bits[k] << (2 + k)
        key1 |= z_bits[k] << (1 + k)
    # Check uniqueness of lift_val given key2 and key1
    for name, key in [(f"2-carry (c0,c1) + {m} top bits", key2), (f"1-carry (c0 ONLY!) + {m} top bits", key1)]:
        mp = {}
        coll = 0
        for kv, lv in zip(key, lift_val):
            kv = int(kv); lv = int(lv)
            if kv in mp and mp[kv] != lv:
                coll += 1
            else:
                mp[kv] = lv
        if name.startswith("1-carry") or m == 3:
            print(f"  {name:35s}: unique_keys={len(mp):4d} / {1<<(m+(2 if '2-carry' in name else 1)):4d}, collisions={coll}")

# ALSO check with sign bit or WITHOUT c0? No, c0 is FREE (it becomes slot = N_reg[0]!).
# Wait: check ALL 2^19 P in [-261123, 261123] too!
print("\nCheck on ALL P in [-261123, +261123]:")
P_all = np.arange(-261123, 261124, dtype=np.int64)
Ta = P_all >> 7; La = P_all & 127; hta = h[Ta + 2048]
la = (2 * La + hta) >> 8
c0a = la & 1; sa = (Ta >> 11) & 1
zba = [((Ta >> (10 - k)) & 1) ^ sa for k in range(8)]
for m in (3, 4, 5, 6):
    key1 = c0a.copy()
    for k in range(m): key1 |= zba[k] << (1 + k)
    mp = {}
    coll = 0
    for kv, lv in zip(key1, la):
        kv = int(kv); lv = int(lv)
        if kv in mp and mp[kv] != lv: coll += 1
        else: mp[kv] = lv
    print(f"  ALL P: 1-carry (c0 ONLY!) + {m} top bits: unique_keys={len(mp):4d} / {1<<(m+1):4d}, collisions={coll}")
