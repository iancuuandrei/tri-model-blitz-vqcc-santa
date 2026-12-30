"""Find the exact compact <=9-aux-wire erasure schedule for U5 (1-product!) Reverse NORM!
Checks exact degree-2 solvability WITHOUT f0 (after q_odd is erased!), finds minimal-aux-wire
factorizations (how many switch-diff linear combos are needed per target), and verifies symbolically!"""
import time
import numpy as np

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

def mask_of(fn):
    return sum((fn(k) & 1) << k for k in range(10))

rt_N = [
    (0, 9, mask_of(lambda k: k & 1)), (2, 7, mask_of(lambda k: k & 1)),
    (4, 5, mask_of(lambda k: k & 1)), (6, 3, mask_of(lambda k: k & 1)),
    (8, 1, mask_of(lambda k: k & 1)),
    (1, 9, 0b0101010110), (3, 7, 0b0101011010), (5, 9, 0b0000111100),
    (3, 5, 0b0000001100), (7, 9, 0b0011001100),
    (0, 2, 0b1001100110), (4, 6, 0b0101100110), (8, 10, 0b1001100110),
    (0, 8, 0b0101010110), (2, 10, 0b0101011010), (4, 8, 0b0000111100),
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
    return diffs

e_diffs = run_lane(rt_N, 0)
o_diffs = run_lane(rt_F, 1)

def pack(a):
    return int.from_bytes(np.packbits(a.astype(np.uint8), bitorder='little'), 'little')

# Check degree-2 solvability for ALL steps WITHOUT f0 (after q_odd erased!) AND check WHICH sw_diffs are actually linear in (P_1..P_8, X)!
# WAIT A SECOND!! STOP AND CHECK THIS SUPER IMPORTANT FACT!!
# Every sw_diff d_i is ALREADY LINEAR in X for each fixed k!
# When is d_i DEGREE <= 2 in (P_1, P_2, P_4, P_6, P_8, X) (so d_i ITSELF erases for 0.00 T!!)?!
# Answer: d_i is degree <= 2 in (P_set, X) iff for EACH data bit x_j, the indicator function of whether
# d_i contains x_j at class k lies in span(1, P_set)!!
# WAIT A SECOND!! Let's check for EVERY sw_diff e_i and o_i WHICH P_set makes it degree <= 2 (erasable for 0.00 T!!)!
def sym_diffs(rt):
    sw_sym = [[0]*10 for _ in range(17)]
    for k in range(10):
        st = [0]*k + [1 << i for i in range(11 - k)]
        for i in range(16, -1, -1):
            a, b, m = rt[i]
            if (m >> k) & 1:
                sw_sym[i][k] = st[a] ^ st[b]
                st[a], st[b] = st[b], st[a]
    return sw_sym

esym = sym_diffs(rt_N)
osym = sym_diffs(rt_F)

def in_span(vec_10, basis_10):
    # Check if bit-vector vec_10 (10-bit int) is in span(basis_10)
    pivs = {}
    for w in basis_10:
        while w:
            p = w.bit_length() - 1
            if p not in pivs: pivs[p] = w; break
            w ^= pivs[p]
    z = vec_10
    while z:
        p = z.bit_length() - 1
        if p not in pivs: return False
        z ^= pivs[p]
    return True

# Check for each sw_diff whether it's degree-2 erasable given U5=[1, P1, P2, P4, P6, P8, f0] or WITHOUT f0!
P10 = {j: mask_of(lambda k, j=j: int(k >= j)) for j in range(1, 10)}
f0_10 = mask_of(lambda k: k & 1)
one_10 = (1 << 10) - 1

def check_sw_deg2(sym, basis_10):
    # sym is list of 10 ints (11-bit masks of items). For each item bit b in 0..10,
    # note item b is ZERO for k >= 11 - b, so those k's are DON'T CARE!
    # Wait: if item b is at X[2b], then X[2b] == 0 for k >= 11 - b, so any multiple of X[2b] automatically vanishes for k >= 11 - b!
    for b in range(11):
        live_mask = (1 << (11 - b)) - 1  # bits 0 .. 10-b (clipped to 0..9)
        live_mask &= one_10
        f_b = sum((((sym[k] >> b) & 1) << k) for k in range(10)) & live_mask
        if not in_span(f_b, [w & live_mask for w in basis_10]):
            return False
    return True

b_with_f0 = [one_10, P10[1], P10[2], P10[4], P10[6], P10[8], f0_10]
b_no_f0   = [one_10, P10[1], P10[2], P10[4], P10[6], P10[8]]
b_no_8    = [one_10, P10[1], P10[2], P10[4], P10[6]]
b_no_6    = [one_10, P10[1], P10[2], P10[4]]
b_no_4    = [one_10, P10[1], P10[2]]
b_no_2    = [one_10, P10[1]]

print("=== Which individual switch diffs are deg-2 erasable (0 T!) at each stage? ===")
for lname, syms in [("even (rt_N)", esym), ("odd  (rt_F)", osym)]:
    c_f0 = [i for i in range(17) if check_sw_deg2(syms[i], b_with_f0)]
    c_n0 = [i for i in range(17) if check_sw_deg2(syms[i], b_no_f0)]
    c_n8 = [i for i in range(17) if check_sw_deg2(syms[i], b_no_8)]
    c_n6 = [i for i in range(17) if check_sw_deg2(syms[i], b_no_6)]
    c_n4 = [i for i in range(17) if check_sw_deg2(syms[i], b_no_4)]
    c_n2 = [i for i in range(17) if check_sw_deg2(syms[i], b_no_2)]
    print(f"  {lname}:")
    print(f"    with f0,P1..8 : {c_f0}")
    print(f"    no f0 (P1,2,4,6,8): {c_n0}")
    print(f"    no P8 (P1,2,4,6)  : {c_n8}")
    print(f"    no P6 (P1,2,4)    : {c_n6}")
    print(f"    no P4 (P1,2)      : {c_n4}")
    print(f"    no P2 (P1)        : {c_n2}")

# ALSO CHECK: What is the EXACT deg-2 solvability of P6, P4, P2 WITHOUT f0 (after q_odd & P8 are gone!)?
X_list = [X_out[b] for b in range(22)]
all_sw_e = [d for _, _, _, d in e_diffs]
all_sw_o = [d for _, _, _, d in o_diffs]

def is_deg2(base_vecs, target):
    m = len(base_vecs)
    b_pk = [pack(v) for v in base_vecs]
    one = (1 << N) - 1
    cols = [one] + b_pk + [b_pk[i] & b_pk[j] for i in range(m) for j in range(i + 1, m)]
    basis = {}
    for w in cols:
        while w:
            p = w.bit_length() - 1
            if p not in basis: basis[p] = w; break
            w ^= basis[p]
    z = pack(target)
    while z:
        p = z.bit_length() - 1
        if p not in basis: return False
        z ^= basis[p]
    return True

print("\n=== Deg-2 check WITHOUT f0 (only P1, P2, P4, P6, P8) using ONLY erasable sw_diffs! ===")
# Check P8 from (P1,2,4,6 + X + sw_no_8) -> if YES, P8 AND ALL ITS AUX WIRES ERASE IN 0.00 T!!
sw_e_n8 = [e_diffs[16 - i][3] for i in range(17) if check_sw_deg2(esym[i], b_no_8)]
sw_o_n8 = [o_diffs[16 - i][3] for i in range(17) if check_sw_deg2(osym[i], b_no_8)]
print(f"  P8 from (P1,2,4,6 + X + deg2-erasable sw [{len(sw_e_n8)}e+{len(sw_o_n8)}o]):",
      is_deg2([P_bits[1], P_bits[2], P_bits[4], P_bits[6]] + X_list + sw_e_n8 + sw_o_n8, P_bits[8]))
print(f"  P8 from (P1,2,4,6 + X + ALL sw):",
      is_deg2([P_bits[1], P_bits[2], P_bits[4], P_bits[6]] + X_list + all_sw_e + all_sw_o, P_bits[8]))
print(f"  P6 from (P1,2,4 + X + ALL sw):",
      is_deg2([P_bits[1], P_bits[2], P_bits[4]] + X_list + all_sw_e + all_sw_o, P_bits[6]))
print(f"  P4 from (P1,2 + X + ALL sw):",
      is_deg2([P_bits[1], P_bits[2]] + X_list + all_sw_e + all_sw_o, P_bits[4]))
print(f"  P2 from (P1 + X + ALL sw):",
      is_deg2([P_bits[1]] + X_list + all_sw_e + all_sw_o, P_bits[2]))
# AND check q_odd = P3^P5^P7^P9 from ONLY deg2-erasable sw_diffs (no f0 needed to erase those sw_diffs!!)!
sw_e_n0 = [e_diffs[16 - i][3] for i in range(17) if check_sw_deg2(esym[i], b_no_f0)]
sw_o_n0 = [o_diffs[16 - i][3] for i in range(17) if check_sw_deg2(osym[i], b_no_f0)]
print(f"  q_odd from (P1,2,4,6,8 + X + deg2-erasable sw [{len(sw_e_n0)}e+{len(sw_o_n0)}o]):",
      is_deg2([P_bits[1], P_bits[2], P_bits[4], P_bits[6], P_bits[8]] + X_list + sw_e_n0 + sw_o_n0, P_bits[3]^P_bits[5]^P_bits[7]^P_bits[9]))
print(f"  P9 from (P1,2,4,6,8 + X + deg2-erasable sw):",
      is_deg2([P_bits[1], P_bits[2], P_bits[4], P_bits[6], P_bits[8]] + X_list + sw_e_n0 + sw_o_n0, P_bits[9]))
print(f"  P7 from (P1,2,4,6,8 + X + deg2-erasable sw):",
      is_deg2([P_bits[1], P_bits[2], P_bits[4], P_bits[6], P_bits[8]] + X_list + sw_e_n0 + sw_o_n0, P_bits[7]))
print(f"  P5 from (P1,2,4,6,8 + X + deg2-erasable sw):",
      is_deg2([P_bits[1], P_bits[2], P_bits[4], P_bits[6], P_bits[8]] + X_list + sw_e_n0 + sw_o_n0, P_bits[5]))
print(f"  P3 from (P1,2,4,6,8 + X + deg2-erasable sw):",
      is_deg2([P_bits[1], P_bits[2], P_bits[4], P_bits[6], P_bits[8]] + X_list + sw_e_n0 + sw_o_n0, P_bits[3]))
