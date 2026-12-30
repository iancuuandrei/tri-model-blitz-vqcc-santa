"""Extract exact minimal-aux-wire U5 Reverse NORM specification from (F_0_0, F_0_0)!
Checks:
1. Exact aux wires (<= 9 wires!) for q_odd = P3^P5^P7^P9 (0 T!)
2. Exact rank-1 (a*b) or deg-2 formulas for P7 (under P1,2,4,6), P5 (under P1,2,4), P3 (under P1,2)
   so P8, P6, P4, P2 erase in <= 3.50 T total (giving U5+HMR <= 4.50 T vs fusion36's 5.75 T -> -1.25+ T!!)!
"""
import numpy as np
from solve_u5_exact_erasure import (
    N, xs, k_inv, X_bits, X_out, P_bits, f0, mask_of,
    sym_diffs, run_lane, P10, f0_10, one_10, erasable_subspace, eval_combo, is_deg2
)
from search_u5_records import sols5, sols6, make_route

rt = make_route(sols5[0], sols6[0], flip=True)
xs_s, sw_s = sym_diffs(rt)
ed = run_lane(rt, 0)
od = run_lane(rt, 1)
Xe = [X_out[2*i] for i in range(11)]
Xo = [X_out[2*i+1] for i in range(11)]
X_list = [X_out[b] for b in range(22)]

def pack(a):
    return int.from_bytes(np.packbits(a.astype(np.uint8), bitorder='little'), 'little')

def solve_deg2_explicit(base_vecs, base_names, target):
    """Return explicit list of quadratic/linear terms expressing target in base_vecs, or None."""
    m = len(base_vecs)
    b_pk = [pack(v) for v in base_vecs]
    one = (1 << N) - 1
    cols = [one] + b_pk
    names = ["1"] + list(base_names)
    pairs = []
    for i in range(m):
        for j in range(i + 1, m):
            cols.append(b_pk[i] & b_pk[j])
            names.append(f"{base_names[i]}*{base_names[j]}")
            pairs.append((i, j))
    basis = {}
    for j, w in enumerate(cols):
        mm = 1 << j
        while w:
            p = w.bit_length() - 1
            if p not in basis:
                basis[p] = (w, mm); break
            a, b = basis[p]; w ^= a; mm ^= b
    sol = 0; z = pack(target)
    while z:
        p = z.bit_length() - 1
        if p not in basis: return None
        a, b = basis[p]; sol ^= b; z ^= a
    terms = [names[j] for j in range(len(names)) if (sol >> j) & 1]
    return terms

# Inspect the 9 erasable combos of F_0_0 under P1,2,4,6,8 AND under smaller P sets!
for name, b10 in [
    ("P1,2,4,6,8", [one_10, P10[1], P10[2], P10[4], P10[6], P10[8]]),
    ("P1,2,4,6",   [one_10, P10[1], P10[2], P10[4], P10[6]]),
    ("P1,2,4",     [one_10, P10[1], P10[2], P10[4]]),
    ("P1,2",       [one_10, P10[1], P10[2]]),
    ("P1",         [one_10, P10[1]]),
]:
    ns = erasable_subspace(xs_s, sw_s, b10)
    print(f"F_0_0 erasable under {name:12s}: dim={len(ns)}")
    for idx, m28 in enumerate(ns):
        # show sw indices and symbolic k support
        sws = [j for j in range(17) if (m28 >> (11 + j)) & 1]
        xs_used = [j for j in range(11) if (m28 >> j) & 1]
        sym = [0]*10
        for j in xs_used:
            for k in range(10): sym[k] ^= xs_s[j][k]
        for j in sws:
            for k in range(10): sym[k] ^= sw_s[j][k]
        ks = [k for k in range(10) if sym[k]]
        if len(ns) <= 9:
            print(f"  v{idx}: x={xs_used} sw={sws} live_ks={ks}")

# Check exact deg-2 solvability of P7 (at P1,2,4,6), P5 (at P1,2,4), P3 (at P1,2)!
print("\n=== Check P7 @ (P1,2,4,6), P5 @ (P1,2,4), P3 @ (P1,2), P9 @ (P1,2,4,6,8) ===")
for tname, tvec, p_list, b10 in [
    ("q_odd", P_bits[3]^P_bits[5]^P_bits[7]^P_bits[9], [1,2,4,6,8], [one_10, P10[1], P10[2], P10[4], P10[6], P10[8]]),
    ("P9",    P_bits[9], [1,2,4,6,8], [one_10, P10[1], P10[2], P10[4], P10[6], P10[8]]),
    ("P7",    P_bits[7], [1,2,4,6],   [one_10, P10[1], P10[2], P10[4], P10[6]]),
    ("P5",    P_bits[5], [1,2,4],     [one_10, P10[1], P10[2], P10[4]]),
    ("P3",    P_bits[3], [1,2],       [one_10, P10[1], P10[2]]),
    ("P8",    P_bits[8], [1,2,4,6],   [one_10, P10[1], P10[2], P10[4], P10[6]]),
    ("P6",    P_bits[6], [1,2,4],     [one_10, P10[1], P10[2], P10[4]]),
    ("P4",    P_bits[4], [1,2],       [one_10, P10[1], P10[2]]),
    ("P2",    P_bits[2], [1],         [one_10, P10[1]]),
]:
    ns = erasable_subspace(xs_s, sw_s, b10)
    ve = [eval_combo(Xe, ed, m) for m in ns]
    vo = [eval_combo(Xo, od, m) for m in ns]
    bvecs = [P_bits[j] for j in p_list] + X_list + ve + vo
    bnames = [f"P{j}" for j in p_list] + [f"x{b}" for b in range(22)] + [f"ae{i}" for i in range(len(ns))] + [f"ao{i}" for i in range(len(ns))]
    terms = solve_deg2_explicit(bvecs, bnames, tvec)
    if terms is not None:
        # Count which aux wires appear in terms!
        used_a = sorted({w for t in terms for w in t.split('*') if w.startswith('ae') or w.startswith('ao')})
        print(f"  {tname:6s} @ P{p_list}: YES!! ({len(terms)} terms, uses {len(used_a)} aux: {used_a})")
    else:
        print(f"  {tname:6s} @ P{p_list}: NO")
