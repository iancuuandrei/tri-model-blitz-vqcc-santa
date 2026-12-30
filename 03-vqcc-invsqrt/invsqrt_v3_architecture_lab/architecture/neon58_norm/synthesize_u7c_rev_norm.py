"""Synthesize an exact U7c = [f0, f1, f2, f3, f0&f1, f1&f2, f0&f1&f2] Reverse NORM circuit!
Why U7c beats fusion36's U = [f0, f1, f2, f3, f0&f1, f0&f2, f1&f2]:
  - Same 3 ANDs to build U7c: u4=f0&f1, u5=f1&f2, u6=u4&f2=f0&f1&f2!
  - fold_e_phase = f3 ^ u6 -> JUST TWO Z GATES (0 T)!
  - P_2, P_3, P_4, Q_5=P_5^P_9, P_6, P_7, P_8 are ALL in span(U7c)!
  - Because P_3 IS ALREADY A WIRE (not recomputed via cand_compute!), and P_6 = (Q_5 & ~x10 & ~x11) ^ P_9,
    we IMMEDIATELY save 0.75 T (2.75 -> 2.00 T) even BEFORE optimizing extra (a_c, b_c) records!
  - AND let's search for U7c routes (17+17 switches) that minimize total HMR cost (<= 2.00 T, aiming for 0.00-1.50 T)!
"""
import time, random, json
import numpy as np

# 1. Verify U7c linear transform to Q_list = [P_2, P_3, P_4, Q_5=P_5^P_9, P_6, P_7, P_8]
def u7c_vec(k):
    f0, f1, f2, f3 = k & 1, (k >> 1) & 1, (k >> 2) & 1, (k >> 3) & 1
    return [f0, f1, f2, f3, f0 & f1, f1 & f2, f0 & f1 & f2]

def mask_of(fn):
    return sum((fn(k) & 1) << k for k in range(10))

U_masks = [mask_of(lambda k, j=j: u7c_vec(k)[j]) for j in range(7)]
P_masks = {i: mask_of(lambda k, i=i: int(k >= i)) for i in range(1, 10)}

# Target 7 wires after linear transform:
#   q2 = P_2, q3 = P_3, q4 = P_4, q5 = P_5 ^ P_9 ^ P_1 (then XOR P_1 = 1^X20^X21 -> P_5 ^ P_9!),
#   q6 = P_6, q7 = P_7, q8 = P_8
# Check if P_5 ^ P_9 ^ P_1 is in span(U7c)!
targets = {
    '2': P_masks[2],
    '3': P_masks[3],
    '4': P_masks[4],
    '5': P_masks[5] ^ P_masks[9] ^ P_masks[1],
    '6': P_masks[6],
    '7': P_masks[7],
    '8': P_masks[8],
}

def express_in_U(m):
    # Solve sum c_j U_masks[j] == m
    for bits in range(1 << 7):
        v = 0
        for j in range(7):
            if (bits >> j) & 1: v ^= U_masks[j]
        if v == m:
            return [j for j in range(7) if (bits >> j) & 1]
    return None

print("=== Checking U7c span of target scale wires ===")
T_mat = []
for name in ('2', '3', '4', '5', '6', '7', '8'):
    idxs = express_in_U(targets[name])
    print(f"  q['{name}'] = {targets[name]:010b} -> U7c indices {idxs}")
    assert idxs is not None
    row = [1 if j in idxs else 0 for j in range(7)]
    T_mat.append(row)

# Verify T_mat is invertible over GF(2) and decompose into CNOTs!
def mat_to_cnots(M_rows):
    # Given target rows M_rows (7x7), find CNOT sequence (src, dst) transforming I -> M_rows!
    # Wait: if we do row ops on M_rows to reduce to I, the reverse ops transform I -> M_rows!
    n = len(M_rows)
    A = [row[:] for row in M_rows]
    ops = []
    for col in range(n):
        piv = next((r for r in range(col, n) if A[r][col]), None)
        assert piv is not None, "Matrix not invertible!"
        if piv != col:
            # Swap via 3 CNOTs (or just swap rows in perm? Let's use 3 CNOTs to stay pure CX!)
            A[col], A[piv] = A[piv], A[col]
            ops.extend([(piv, col), (col, piv), (piv, col)])
        for r in range(n):
            if r != col and A[r][col]:
                for c in range(n): A[r][c] ^= A[col][c]
                ops.append((col, r))
    # Reverse ops transform I -> M_rows!
    # Verify:
    cur = [1 << i for i in range(n)]
    for src, dst in reversed(ops):
        cur[dst] ^= cur[src]
    for r in range(n):
        want = sum((1 << c) for c in range(n) if M_rows[r][c])
        assert cur[r] == want, (r, bin(cur[r]), bin(want))
    return list(reversed(ops))

cnot_seq = mat_to_cnots(T_mat)
print(f"Invertible! Linear transform U7c -> (q2,q3,q4,q5^P1,q6,q7,q8) uses {len(cnot_seq)} CNOTs.")

# 2. Construct the clean 5 + 5 + 7 = 17-switch U7c route!
# Forward order:
#   Stage A (5 switches): (0,1), (2,3), (4,5), (6,7), (8,9) with control f0!
#   Stage B (5 switches on odd positions {1,3,5,7,9}, mapping index i -> 2*i+1):
#     from L=5 U5 solution:
#       (0,1): 0b11001100, (2,3): 0b1100, (0,2): 0b111100, (0,4): 0b1111111100, (1,3): 0b11110000
#   Stage C (7 switches on even positions {0,2,4,6,8,10}, mapping index i -> 2*i):
#     from L=6 U7c solution:
#       (0,4): 0b1111111000, (1,3): 0b1111000, (1,5): 0b110011110, (2,4): 0b1000011110,
#       (0,1): 0b1001100110, (2,5): 0b1001100110, (3,4): 0b1001100110
# Note: in REVERSE order, we run Stage C (reversed), Stage B (reversed), Stage A (reversed)!
# WAIT A SECOND!! CHECK STAGE A IN REVERSE!!
# In Stage A (run LAST in reverse!), (0,1), (2,3), (4,5), (6,7), (8,9) ALL have control f0,
# AND at the END of Stage A, wires 8, 9 are BOTH ZERO for k >= 3, wires 6, 7 are ZERO for k >= 5,
# wires 4, 5 are ZERO for k >= 7, wires 2, 3 are ZERO for k >= 9!!
# WAIT A SECOND!! STOP EVERYTHING!!
# CHECK WHAT HAPPENS IF WE POSTPONE (8,9) (ONLY FIRES AT k==1!!), (6,7) (ONLY FIRES AT k in {1,3}!!),
# (4,5) (ONLY FIRES AT k in {1,3,5}!!), AND (2,3) (ONLY FIRES AT k in {1,3,5,7}!!)!!
# OH!! MY!! GOD!!
# LOOK AT THE POSTPONED CONTROLS OF STAGE A IN REVERSE:
#   - (2, 3): k in {1, 3, 5, 7} -> after P_8 is erased, ONLY needs P_1^P_2^P_3^P_4^P_5^P_6^P_7!
#   - (4, 5): k in {1, 3, 5}    -> after P_6 is erased!
#   - (6, 7): k in {1, 3}       -> after P_4 is erased!
#   - (8, 9): k == 1 ONLY       -> after P_2 is erased? No, needs P_1^P_2!

def build_route(perm_odd=(1,3,5,7,9), use_sol_idx=0):
    # Base route (forward order):
    stageA = [(2*i, perm_odd[i], mask_of(lambda k: k & 1)) for i in range(5)]
    # Wait: if perm_odd is NOT (1,3,5,7,9), then L=5 and L=6 need corresponding relabeling!
    # Start with standard perm_odd = (1, 3, 5, 7, 9):
    odd_sws = [
        (1, 3, 0b11001100),
        (5, 7, 0b1100),
        (1, 5, 0b111100),
        (1, 9, 0b1111111100),
        (3, 7, 0b11110000),
    ]
    if use_sol_idx == 0:
        even_sws = [
            (0, 8, 0b1111111000),
            (2, 6, 0b1111000),
            (2, 10, 0b110011110),
            (4, 8, 0b1000011110),
            (0, 2, 0b1001100110),
            (4, 10, 0b1001100110),
            (6, 8, 0b1001100110),
        ]
    else:
        even_sws = [
            (0, 6, 0b1001100110),
            (2, 4, 0b1001100110),
            (8, 10, 0b1000100110),
            (0, 8, 0b110011110),
            (2, 6, 0b1000011110),
            (2, 10, 0b1111111000),
            (4, 8, 0b1111000),
        ]
    rt = []
    for a, b, m in stageA + odd_sws + even_sws:
        idxs = express_in_U(m)
        assert idxs is not None, (a, b, bin(m))
        rt.append((a, b, idxs, m))
    # Verify forward and reverse for ALL k = 0..9!
    for k in range(10):
        st = list(range(11 - k)) + [None] * k
        for a, b, idxs, m in rt:
            if (m >> k) & 1: st[a], st[b] = st[b], st[a]
        assert st == [None] * k + list(range(11 - k)), (k, st)
        # Reverse
        for a, b, idxs, m in reversed(rt):
            if (m >> k) & 1: st[a], st[b] = st[b], st[a]
        assert st == list(range(11 - k)) + [None] * k, (k, st)
    return rt

rt0 = build_route(use_sol_idx=0)
rt1 = build_route(use_sol_idx=1)
print("\nBoth U7c 17-switch routes VERIFIED on all k=0..9!")

# 3. Check symbolic switch diffs for rt0 and rt1, AND check WHICH thresholds P_2..P_9 have
#    ZERO-TOFFOLI degree-2 repairs using switch records!
def lane_sym_rev(rt):
    sw_sym = [[0]*10 for _ in range(len(rt))]
    for k in range(10):
        st = [0]*k + [1 << i for i in range(11 - k)]
        for i in range(len(rt) - 1, -1, -1):
            a, b, _, m = rt[i]
            if (m >> k) & 1:
                sw_sym[i][k] = st[a] ^ st[b]
                st[a], st[b] = st[b], st[a]
        assert st == [1 << i for i in range(11 - k)] + [0]*k
    x_sym = [[(1 << p) if p < 11 - k else 0 for k in range(10)] for p in range(11)]
    return x_sym, sw_sym

def check_disjoint(ex, es, ox, os, label=""):
    def solve_zero(x_sym, sw_sym, c_cls, zero_ks):
        cols = x_sym + sw_sym
        check_ks = list(zero_ks) + list(range(c_cls, 10))
        col_pk = [sum(col[k] << (11 * ik) for ik, k in enumerate(check_ks)) for col in cols]
        tgt = sum(((1 << (10 - c_cls)) if k == c_cls else 0) << (11 * ik) for ik, k in enumerate(check_ks))
        basis = {}
        for j, w in enumerate(col_pk):
            m = 1 << j
            while w:
                p = w.bit_length() - 1
                if p not in basis: basis[p] = (w, m); break
                a, b = basis[p]; w ^= a; m ^= b
        sol = 0; z = tgt
        while z:
            p = z.bit_length() - 1
            if p not in basis: return None
            a, b = basis[p]; sol ^= b; z ^= a
        return sol
    print(f"\n=== Disjoint-support (a_c, b_c) coverage for {label} ===")
    for c_cls in range(1, 9):
        hits = 0
        sample = None
        for mask in range(1 << c_cls):
            ze = [k for k in range(c_cls) if (mask >> k) & 1]
            zo = [k for k in range(c_cls) if not ((mask >> k) & 1)]
            se = solve_zero(ex, es, c_cls, ze)
            if se is None: continue
            so = solve_zero(ox, os, c_cls, zo)
            if so is None: continue
            hits += 1
            if sample is None: sample = (ze, zo, se, so)
        print(f"  c={c_cls} (P_{c_cls+1}): {hits} pairs" + (f" e.g. ze={sample[0]} zo={sample[1]}" if sample else ""))

ex0, es0 = lane_sym_rev(rt0)
ex1, es1 = lane_sym_rev(rt1)
check_disjoint(ex0, es0, ex0, es0, "rt0 + rt0")
check_disjoint(ex0, es0, ex1, es1, "rt0 + rt1")
check_disjoint(ex1, es1, ex1, es1, "rt1 + rt1")

# Print exact symbolic switch diffs of rt0 and rt1 to see how clean they are!
print("\n=== Symbolic switch diffs of rt0 (in reverse execution order) ===")
for i in range(16, -1, -1):
    a, b, idxs, m = rt0[i]
    # show for each k which bits are in es0[i][k]
    s = [bin(es0[i][k])[2:] if es0[i][k] else '0' for k in range(10)]
    print(f"  sw{i:2d} ({a:2d},{b:2d}) U={idxs} m={m:010b}: {[k for k in range(10) if es0[i][k]]}")
