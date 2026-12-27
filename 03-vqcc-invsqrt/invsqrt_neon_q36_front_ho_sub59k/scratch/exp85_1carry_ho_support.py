"""Find the SMALLEST input support (and exact care-set truth table!) for 1-carry HO lift (c1, h0, h1)
given c0 and any subset of T_old (folded bits z0..z10, sign) and L_new[0..6]!!
Zero collisions -> eliminates carry[1] AND the entire 8.50-T RECOVER stage AND shrinks FIVE by -6.00 T!!
"""
import sys
sys.path.insert(0, r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_q36_front_ho_sub59k\work_cr")
sys.path.insert(0, r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_q36_front_ho_sub59k\work_cr\vendor")
import numpy as np
from folded import correction

h = correction()
d = np.load(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_q36_front_ho_sub59k\work_cr\tmp\root.npz")
P = np.unique(d['p'])
T = P >> 7          # 12-bit signed [-2040, +2040]
L = P & 127         # 7-bit unsigned [0, 127]
ht = h[T + 2048]
N_reg = 2 * P + ht
L_new = (N_reg >> 1) & 127
lift_val = (2 * L + ht) >> 8   # in [-1, 8]
neg_lift = (-lift_val) & 15    # 4-bit two's complement of -C!
c0 = lift_val & 1
c1 = (lift_val >> 1) & 1
sign = (T >> 11) & 1
z = [((T >> (10 - k)) & 1) ^ sign for k in range(11)]  # z[0]=bit10(MSB)..z[10]=bit0(LSB)
ln = [(L_new >> k) & 1 for k in range(7)]              # ln[6]=MSB of L_new..ln[0]=LSB

# Wait: what is Q_H(T) = (ht >> 1) >> 7 = ht >> 8?
QH = ht >> 8
RH = (ht >> 1) & 127
c_true = (L + RH) >> 7
assert np.array_equal(lift_val, QH + c_true)
print(f"QH range: [{QH.min()}, {QH.max()}], c_true in {np.unique(c_true)}")
print(f"c0 == (QH + c_true) & 1 verified: {np.array_equal(c0, (QH + c_true) & 1)}")

# KEY INSIGHT:
# lift_val = QH(T) + c_true, where c_true = (c0 ^ QH(T)) & 1!
# Wait: does (QH(T) & 1) ONLY depend on T? YES!
# Wait: how many T values exist? ONLY 4,081 distinct T in [-2040, +2040]!
# Wait: how many bits of T are needed to determine (QH(T), i.e., WHICH integer in [-1..7] QH(T) is)?
# Let's check: does QH(T) ONLY change at ~15 thresholds of T?!
Tu = np.unique(T)
QHu = h[Tu + 2048] >> 8
print(f"Unique T: {len(Tu)}, QH(T) unique: {np.unique(QHu)}")
# Check transitions of QH(T) as T goes from -2040 to +2040!
trans = np.nonzero(QHu[1:] != QHu[:-1])[0]
print(f"Number of transitions of QH(T) across ALL T in [-2040..+2040]: {len(trans)}")
for ix in trans:
    print(f"  T={Tu[ix]:+5d} (|T|={abs(Tu[ix]):4d}, QH={QHu[ix]:+d}) -> T={Tu[ix+1]:+5d} (|T|={abs(Tu[ix+1]):4d}, QH={QHu[ix+1]:+d})")

# Now test: what smallest subset of features determines c1 (and hence full lift_val!) with 0 collisions?
def check_feat(name, cols):
    key = np.zeros(len(P), dtype=np.int64)
    for b, col in enumerate(cols):
        key |= (col.astype(np.int64) << b)
    # Sort by key and check if c1 varies within any key!
    order = np.argsort(key)
    ks = key[order]; ys = c1[order]
    # Group boundaries
    brk = np.nonzero(ks[1:] != ks[:-1])[0] + 1
    starts = np.r_[0, brk]; ends = np.r_[brk, len(ks)]
    # Check unique keys and bad keys
    # Fast vectorized check:
    bad = 0
    for s, e in zip(starts, ends):
        if np.any(ys[s:e] != ys[s]):
            bad += 1
    print(f"  {name:42s} ({len(cols):2d} bits): keys={len(starts):5d}/{1<<len(cols):5d}, bad_keys={bad}")

print("\n=== Support search for c1 from (c0, z[..], sign, L_new[..]) ===")
for m in range(3, 12):
    check_feat(f"c0 + z[0..{m-1}]", [c0] + z[:m])
for m in range(3, 12):
    check_feat(f"c0 + sign + z[0..{m-1}]", [c0, sign] + z[:m])
for m in range(3, 9):
    check_feat(f"c0 + ln[6] + z[0..{m-1}]", [c0, ln[6]] + z[:m])
for m in range(3, 9):
    check_feat(f"c0 + sign + ln[6] + z[0..{m-1}]", [c0, sign, ln[6]] + z[:m])

# ALSO CHECK: What determines QH(T) & 1 ALONE (just 1 bit of T!) vs full QH(T)?
print("\n=== Support search for c1 from (c0, z[0..2], qh0 = QH&1) ===")
qh0 = QH & 1
check_feat("c0 + qh0 + z[0..2] (5 bits!)", [c0, qh0] + z[:3])
check_feat("c0 + qh0 + z[0..3] (6 bits!)", [c0, qh0] + z[:4])
# Wait: does (c0, qh0, z[0..2]) determine FULL lift_val?!
# Check: c_true = c0 ^ qh0! Wait: if we know c_true AND z[0..2], does that determine lift_val?
# NO, QH(T) itself can span 2 values within one z[0..2] bin (e.g. 6 and 7), and qh0 distinguishes EVEN vs ODD QH(T)!
# Wait: within one z[0..2] bin, can QH(T) span 3 values (e.g. 5, 6, 7)? Let's check!
for b0 in range(2):
    for b1 in range(2):
        for b2 in range(2):
            mask = (z[0] == b0) & (z[1] == b1) & (z[2] == b2)
            if np.any(mask):
                print(f"  z[0..2]={b0}{b1}{b2}: QH in {np.unique(QH[mask]).tolist()}, lift_val in {np.unique(lift_val[mask]).tolist()}")
