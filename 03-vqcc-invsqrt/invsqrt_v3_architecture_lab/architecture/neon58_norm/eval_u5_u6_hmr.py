"""Evaluate exact general degree-2 HMR repairability for our brand-new U5 (1-product, -2.0 T!)
and U6 (2-product, -1.0 T!) Reverse NORM shift networks!
Check on real bitvectors over N inputs covering all k=0..9 whether P_8, P_6, P_4, P_2, f0
can be erased with <= 3.50 T (beating fusion36's 5.75 T by up to 2.25+ T!!)."""
import sys, time
import numpy as np
from pysat.solvers import Solver
from pysat.card import CardEnc, EncType

# Representative full-rank input set across all k = 0..9
rng = np.random.default_rng(77)
xs_list = [np.arange(1, 256, dtype=np.int64)]
for k in range(0, 8):
    lo = 1 << (20 - 2 * k)
    hi = min(3133453, 1 << (22 - 2 * k))
    xs_list.append(rng.integers(lo, hi, size=500, dtype=np.int64))
xs = np.unique(np.concatenate(xs_list))
N = len(xs)
k_inv = np.array([9 if xv <= 3 else (22 - int(xv).bit_length()) // 2 for xv in xs], dtype=np.int64)
X_in = xs << (2 * k_inv)
X_bits = np.array([(X_in >> b) & 1 for b in range(22)], dtype=np.int64)
X_out = np.array([(xs >> b) & 1 for b in range(22)], dtype=np.int64)
P_bits = {j: (k_inv >= j).astype(np.int64) for j in range(1, 10)}
f0 = (k_inv >> 0) & 1
f1 = (k_inv >> 1) & 1
f2 = (k_inv >> 2) & 1
f3 = (k_inv >> 3) & 1
U5_bits = [f0, f1, f2, f3, f1 & f2]

def mask_of(fn):
    return sum((fn(k) & 1) << k for k in range(10))

# Our verified 1-product U5 17-switch network (normal and flipped!)
rt_N = [
    (0, 9, mask_of(lambda k: k & 1)),
    (2, 7, mask_of(lambda k: k & 1)),
    (4, 5, mask_of(lambda k: k & 1)),
    (6, 3, mask_of(lambda k: k & 1)),
    (8, 1, mask_of(lambda k: k & 1)),
    (1, 9, 0b0101010110),
    (3, 7, 0b0101011010),
    (5, 9, 0b0000111100),
    (3, 5, 0b0000001100),
    (7, 9, 0b0011001100),
    (0, 2,  0b1001100110),
    (4, 6,  0b0101100110),
    (8, 10, 0b1001100110),
    (0, 8,  0b0101010110),
    (2, 10, 0b0101011010),
    (4, 8,  0b0000111100),
    (6, 10, 0b0011110000),
]
rt_F = [(10 - b, 10 - a, m) for a, b, m in reversed(rt_N)]

def run_lane(rt, lane):
    cur = X_bits.copy()
    diffs = []
    for i in range(16, -1, -1):
        a, b, m = rt[i]
        ctrl = ((m >> k_inv) & 1).astype(np.int64)
        ya, yb = 2 * a + lane, 2 * b + lane
        d = ctrl & (cur[ya] ^ cur[yb])
        diffs.append((i, a, b, d))
        cur[ya] ^= d; cur[yb] ^= d
    for p in range(11):
        assert np.array_equal(cur[2 * p + lane], X_out[2 * p + lane])
    return diffs

e_diffs = run_lane(rt_N, 0)
o_diffs = run_lane(rt_F, 1)
print(f"Verified rt_N (even) and rt_F (odd) on N={N} inputs!")

def pack(a):
    return int.from_bytes(np.packbits(a.astype(np.uint8), bitorder='little'), 'little')

# Check for EACH target (P_9, P_8, P_7, P_6, P_5, P_4, P_3, P_2) AND for q_odd = P_3^P_5^P_7^P_9:
# Is target in the DEGREE-2 span of (available P's, X[0..21], e_diffs, o_diffs)?!
# Remember: if target IS in the degree-2 span of (available P's, X, some subset of sw_diffs),
# we can check HOW MANY aux wires (linear combos of e_diffs, o_diffs) are needed!
def check_deg2_solvable(base_vecs, base_names, target, label):
    # base_vecs: list of length-N int64 arrays
    m = len(base_vecs)
    b_pk = [pack(v) for v in base_vecs]
    one = (1 << N) - 1
    cols = [one] + b_pk
    names = ["1"] + base_names
    for i in range(m):
        for j in range(i + 1, m):
            cols.append(b_pk[i] & b_pk[j])
            names.append(f"{base_names[i]}*{base_names[j]}")
    basis = {}
    for j, w in enumerate(cols):
        while w:
            p = w.bit_length() - 1
            if p not in basis: basis[p] = w; break
            w ^= basis[p]
    z = pack(target)
    while z:
        p = z.bit_length() - 1
        if p not in basis:
            print(f"  {label:35s}: deg-2 solvable? NO")
            return False
        z ^= basis[p]
    print(f"  {label:35s}: deg-2 solvable? YES!! ***")
    return True

# Build candidate pool: X[0..21] + all 17 e_diffs + all 17 o_diffs (56 vars -> 1540 pairs, super fast!)
all_sw_e = [d for _, _, _, d in e_diffs]
all_sw_o = [d for _, _, _, d in o_diffs]
sw_e_names = [f"e{i}" for i, _, _, _ in e_diffs]
sw_o_names = [f"o{i}" for i, _, _, _ in o_diffs]
X_list = [X_out[b] for b in range(22)]
X_names = [f"x{b}" for b in range(22)]

print("\n=== Checking degree-2 repairability in U5 (rt_N even, rt_F odd) ===")
# 1. Can q_odd = P3^P5^P7^P9 be erased in 0 T given P1, P2, P4, P6, P8 + X + sw_diffs?
base_u5 = [P_bits[1], P_bits[2], P_bits[4], P_bits[6], P_bits[8]] + X_list + all_sw_e + all_sw_o
names_u5 = ['P1', 'P2', 'P4', 'P6', 'P8'] + X_names + sw_e_names + sw_o_names
check_deg2_solvable(base_u5, names_u5, P_bits[9], "P9 from (P1,2,4,6,8 + X + sw)")
check_deg2_solvable(base_u5, names_u5, P_bits[7], "P7 from (P1,2,4,6,8 + X + sw)")
check_deg2_solvable(base_u5, names_u5, P_bits[5], "P5 from (P1,2,4,6,8 + X + sw)")
check_deg2_solvable(base_u5, names_u5, P_bits[3], "P3 from (P1,2,4,6,8 + X + sw)")
check_deg2_solvable(base_u5, names_u5, P_bits[3]^P_bits[5]^P_bits[7]^P_bits[9], "q_odd=P3^5^7^9 from (P1,2,4,6,8+X+sw)")

# 2. Check P8 from (P1,2,4,6, f0 + X + sw) and WITHOUT f0!
base_p8_f0 = [P_bits[1], P_bits[2], P_bits[4], P_bits[6], f0] + X_list + all_sw_e + all_sw_o
names_p8_f0 = ['P1', 'P2', 'P4', 'P6', 'f0'] + X_names + sw_e_names + sw_o_names
check_deg2_solvable(base_p8_f0, names_p8_f0, P_bits[8], "P8 from (P1,2,4,6,f0 + X + sw)")
base_p8 = [P_bits[1], P_bits[2], P_bits[4], P_bits[6]] + X_list + all_sw_e + all_sw_o
names_p8 = ['P1', 'P2', 'P4', 'P6'] + X_names + sw_e_names + sw_o_names
check_deg2_solvable(base_p8, names_p8, P_bits[8], "P8 from (P1,2,4,6 + X + sw)")

# 3. Check P6 from (P1,2,4, f0 + X + sw) and WITHOUT f0!
base_p6_f0 = [P_bits[1], P_bits[2], P_bits[4], f0] + X_list + all_sw_e + all_sw_o
names_p6_f0 = ['P1', 'P2', 'P4', 'f0'] + X_names + sw_e_names + sw_o_names
check_deg2_solvable(base_p6_f0, names_p6_f0, P_bits[6], "P6 from (P1,2,4,f0 + X + sw)")

# 4. Check P4 from (P1,2, f0 + X + sw) and P2 from (P1, f0 + X + sw)!
base_p4_f0 = [P_bits[1], P_bits[2], f0] + X_list + all_sw_e + all_sw_o
names_p4_f0 = ['P1', 'P2', 'f0'] + X_names + sw_e_names + sw_o_names
check_deg2_solvable(base_p4_f0, names_p4_f0, P_bits[4], "P4 from (P1,2,f0 + X + sw)")
base_p2_f0 = [P_bits[1], f0] + X_list + all_sw_e + all_sw_o
names_p2_f0 = ['P1', 'f0'] + X_names + sw_e_names + sw_o_names
check_deg2_solvable(base_p2_f0, names_p2_f0, P_bits[2], "P2 from (P1,f0 + X + sw)")
