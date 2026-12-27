"""Check support & collisions of (b1, b2, b3) on T_new (AFTER LIFT_ADD) for undo() in 1-carry zero-RECOVER HO!"""
import sys
sys.path.insert(0, r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_q36_front_ho_sub59k\work_cr")
sys.path.insert(0, r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_q36_front_ho_sub59k\work_cr\vendor")
import numpy as np
from folded import correction

h = correction()
d = np.load(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_q36_front_ho_sub59k\work_cr\tmp\root.npz")
P = np.unique(d['p'])
T_old = P >> 7
L = P & 127
ht = h[T_old + 2048]
N_reg = 2 * P + ht
L_new = (N_reg >> 1) & 127
T_new = N_reg >> 8
C_val = T_new - T_old
assert np.array_equal(C_val, (2 * L + ht) >> 8)
negC = (-C_val) & 15

c0 = C_val & 1
ln6 = (L_new >> 6) & 1
t0_old = T_old & 1
t0_new = T_new & 1
assert np.array_equal(t0_old ^ c0, t0_new)
# Wait: at undo() (before reverse LIFT_ADD), slot holds t0_old, T[0] holds t0_new, so c0 = slot ^ T[0] IS AVAILABLE FOR FREE!

s_old = (T_old >> 11) & 1
s_new = (T_new >> 11) & 1
assert np.array_equal(s_old, s_new), "Sign of T changed!"
zo = [((T_old >> (10 - k)) & 1) ^ s_old for k in range(11)]
zn = [((T_new >> (10 - k)) & 1) ^ s_new for k in range(11)]

def check(name, cols, target):
    key = np.zeros(len(P), dtype=np.int64)
    for b, col in enumerate(cols):
        key |= (col.astype(np.int64) << b)
    order = np.argsort(key)
    ks = key[order]; ys = target[order]
    brk = np.nonzero(ks[1:] != ks[:-1])[0] + 1
    starts = np.r_[0, brk]; ends = np.r_[brk, len(ks)]
    bad = sum(1 for s, e in zip(starts, ends) if np.any(ys[s:e] != ys[s]))
    print(f"  {name:48s}: keys={len(starts):4d}/{1<<len(cols):4d}, bad={bad}")

print("=== Check T_new (for undo() BEFORE reverse LIFT_ADD) ===")
for m in (3, 4, 5, 6):
    check(f"T_new: c0 + ln6 + zn[0..{m-1}] -> full C", [c0, ln6] + zn[:m], negC)
for m in (3, 4, 5, 6):
    check(f"T_new: c0 + ln6 + t0_old + zn[0..{m-1}] -> full C", [c0, ln6, t0_old] + zn[:m], negC)
for m in (3, 4, 5):
    check(f"T_new: t0_old + ln6 + zn[0..{m-1}] -> full C", [t0_old, ln6] + zn[:m], negC)

# Check if a SINGLE unified function works on BOTH T_old and T_new using (c0, ln6, z[0..4])!
print("\n=== Check UNIFIED (works on BOTH T_old AND T_new!) ===")
for m in (4, 5, 6):
    ko = c0 | (ln6 << 1)
    kn = c0 | (ln6 << 1)
    for k in range(m):
        ko |= zo[k] << (2 + k)
        kn |= zn[k] << (2 + k)
    k_both = np.concatenate([ko, kn])
    y_both = np.concatenate([negC, negC])
    order = np.argsort(k_both)
    ks = k_both[order]; ys = y_both[order]
    brk = np.nonzero(ks[1:] != ks[:-1])[0] + 1
    starts = np.r_[0, brk]; ends = np.r_[brk, len(ks)]
    bad = sum(1 for s, e in zip(starts, ends) if np.any(ys[s:e] != ys[s]))
    print(f"  UNIFIED c0 + ln6 + z[0..{m-1}] ({m+2} bits): keys={len(starts):4d}/{1<<(m+2):4d}, bad={bad}")

# Also check EACH bit (b1, b2, b3) separately on T_old AND T_new!
print("\n=== Individual bits (b1, b2, b3) on T_old and T_new (7 bits: c0, ln6, z[0..4]) ===")
for bidx, bname in [(1, "b1"), (2, "b2"), (3, "b3")]:
    yb = (negC >> bidx) & 1
    check(f"T_old {bname} on (c0, ln6, zo[0..4])", [c0, ln6] + zo[:5], yb)
    check(f"T_new {bname} on (c0, ln6, zn[0..4])", [c0, ln6] + zn[:5], yb)
    check(f"T_old {bname} on (c0, ln6, zo[0..3])", [c0, ln6] + zo[:4], yb)
    check(f"T_new {bname} on (c0, ln6, zn[0..3])", [c0, ln6] + zn[:4], yb)
    check(f"T_new {bname} on (c0, ln6, zn[0..2])", [c0, ln6] + zn[:3], yb)
