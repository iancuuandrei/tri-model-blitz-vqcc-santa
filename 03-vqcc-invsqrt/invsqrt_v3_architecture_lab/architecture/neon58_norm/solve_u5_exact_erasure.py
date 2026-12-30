"""Compute the EXACT subspace of ALL linear combinations of (X_lane, sw_diffs) that are
degree-2 erasable (0.00 T!) at each erasure stage of our 1-product U5 Reverse NORM!
Then check if ALL 5 scale wires (q_odd, P8, P6, P4, P2) + ALL aux wires erase for <= 2.50 T
(giving total U5+HMR <= 3.50 T vs fusion36's 5.75 T -> SAVING >= 2.25 FULL TOFFOLIS!!)."""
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

def sym_diffs(rt):
    sw_sym = [[0]*10 for _ in range(17)]
    for k in range(10):
        st = [0]*k + [1 << i for i in range(11 - k)]
        for i in range(16, -1, -1):
            a, b, m = rt[i]
            if (m >> k) & 1:
                sw_sym[i][k] = st[a] ^ st[b]
                st[a], st[b] = st[b], st[a]
    x_sym = [[(1 << p) if p < 11 - k else 0 for k in range(10)] for p in range(11)]
    return x_sym, sw_sym

def run_lane(rt, lane):
    cur = X_bits.copy()
    diffs = [None]*17
    for i in range(16, -1, -1):
        a, b, m = rt[i]
        ctrl = ((m >> k_inv) & 1).astype(np.int64)
        ya, yb = 2 * a + lane, 2 * b + lane
        d = ctrl & (cur[ya] ^ cur[yb])
        diffs[i] = d
        cur[ya] ^= d; cur[yb] ^= d
    return diffs

ex_sym, es_sym = sym_diffs(rt_N)
ox_sym, os_sym = sym_diffs(rt_F)
e_diffs = run_lane(rt_N, 0)
o_diffs = run_lane(rt_F, 1)

P10 = {j: mask_of(lambda k, j=j: int(k >= j)) for j in range(1, 10)}
f0_10 = mask_of(lambda k: k & 1)
one_10 = (1 << 10) - 1

def dual_of_basis(basis_10, live_mask):
    """Return dual parity-check masks (10-bit ints) for span(basis_10) restricted to live_mask."""
    bits_idx = [k for k in range(10) if (live_mask >> k) & 1]
    nb = len(bits_idx)
    rows = []
    for w in basis_10:
        r = sum((((w >> k) & 1) << j) for j, k in enumerate(bits_idx))
        rows.append(r)
    pivs = {}
    for w in rows:
        while w:
            p = w.bit_length() - 1
            if p not in pivs: pivs[p] = w; break
            w ^= pivs[p]
    for p in sorted(pivs):
        for q in pivs:
            if q != p and (pivs[q] >> p) & 1: pivs[q] ^= pivs[p]
    free = [c for c in range(nb) if c not in pivs]
    duals = []
    for fc in free:
        v = 1 << fc
        for p, w in pivs.items():
            if (w >> fc) & 1: v |= (1 << p)
        # map back to 10-bit mask
        d10 = sum((((v >> j) & 1) << k) for j, k in enumerate(bits_idx))
        duals.append(d10)
    return duals

def erasable_subspace(x_sym, sw_sym, basis_10):
    """Find basis of ALL linear combos of sw_sym (17) + x_sym (11) whose projection on every bit b=0..10
    lies in span(basis_10) (mod don't-care k >= 11 - b)! Return list of 28-bit coeff masks (excluding pure x_sym)."""
    cols = x_sym + sw_sym  # 28 cols
    # Build linear constraints (rows of 28 bits)
    eqs = []
    for b in range(11):
        live_mask = ((1 << (11 - b)) - 1) & one_10
        duals = dual_of_basis(basis_10, live_mask)
        for d10 in duals:
            row = 0
            for j, col in enumerate(cols):
                # parity of sum_{k in d10} ((col[k] >> b) & 1)
                par = 0
                for k in range(10):
                    if (d10 >> k) & 1:
                        par ^= (col[k] >> b) & 1
                if par:
                    row |= (1 << j)
            if row:
                eqs.append(row)
    # Nullspace of eqs over 28 vars
    pivs = {}
    for w in eqs:
        while w:
            p = w.bit_length() - 1
            if p not in pivs: pivs[p] = w; break
            w ^= pivs[p]
    for p in sorted(pivs):
        for q in pivs:
            if q != p and (pivs[q] >> p) & 1: pivs[q] ^= pivs[p]
    free = [c for c in range(28) if c not in pivs]
    nulls = []
    for fc in free:
        v = (1 << fc)
        for p, w in pivs.items():
            if (w >> fc) & 1: v |= (1 << p)
        if v >> 11:  # non-trivial sw_sym part!
            nulls.append(v)
    return nulls

def eval_combo(x_arrs, sw_arrs, mask28):
    v = np.zeros(N, dtype=np.int64)
    for j in range(11):
        if (mask28 >> j) & 1: v ^= x_arrs[j]
    for j in range(17):
        if (mask28 >> (11 + j)) & 1: v ^= sw_arrs[j]
    return v

def pack(a):
    return int.from_bytes(np.packbits(a.astype(np.uint8), bitorder='little'), 'little')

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

Xe = [X_out[2*i] for i in range(11)]
Xo = [X_out[2*i+1] for i in range(11)]
X_list = [X_out[b] for b in range(22)]

stages = [
    ("After q_odd (P1,2,4,6,8)", [one_10, P10[1], P10[2], P10[4], P10[6], P10[8]],
     [P_bits[1], P_bits[2], P_bits[4], P_bits[6], P_bits[8]],
     [("q_odd", P_bits[3]^P_bits[5]^P_bits[7]^P_bits[9]), ("P9", P_bits[9]), ("P7", P_bits[7]), ("P5", P_bits[5]), ("P3", P_bits[3])]),
    ("After P8 (P1,2,4,6)", [one_10, P10[1], P10[2], P10[4], P10[6]],
     [P_bits[1], P_bits[2], P_bits[4], P_bits[6]],
     [("P8", P_bits[8])]),
    ("After P6 (P1,2,4)", [one_10, P10[1], P10[2], P10[4]],
     [P_bits[1], P_bits[2], P_bits[4]],
     [("P6", P_bits[6])]),
    ("After P4 (P1,2)", [one_10, P10[1], P10[2]],
     [P_bits[1], P_bits[2]],
     [("P4", P_bits[4])]),
    ("After P2 (P1)", [one_10, P10[1]],
     [P_bits[1]],
     [("P2", P_bits[2])]),
    ("With f0,P1,2,4,6 (before P8)", [one_10, P10[1], P10[2], P10[4], P10[6], f0_10],
     [P_bits[1], P_bits[2], P_bits[4], P_bits[6], f0],
     [("P8", P_bits[8])]),
]

for name, b10, pvecs, tgts in stages:
    ne = erasable_subspace(ex_sym, es_sym, b10)
    no = erasable_subspace(ox_sym, os_sym, b10)
    ve = [eval_combo(Xe, e_diffs, m) for m in ne]
    vo = [eval_combo(Xo, o_diffs, m) for m in no]
    print(f"\n=== {name}: erasable subspace dim = {len(ne)}e + {len(no)}o ===")
    for tname, tvec in tgts:
        ok = is_deg2(pvecs + X_list + ve + vo, tvec)
        print(f"  {tname:10s} deg-2 solvable using ONLY erasable combos? {ok}")
