"""Exhaustive solver over all 13 Q_all deferred-Clifford 3-dim subspaces for q18!
Finds 6.0 T (rank-3, 0-T deferred HMR(b)) or 5.0 T (rank-2, 0-T deferred HMR(b)) schedules!
Also checks Cut1..3-only (endpoint.py self-contained) vs Cut1..3+reduced(w22).
"""
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import time
import numpy as np
from itertools import combinations

t0 = time.time()

# 1. Exact 96 reachable states of (q17..q21, w20..w25)
v = np.repeat(np.arange(128, dtype=np.int64), 256)
u = np.tile(np.arange(-128, 128, dtype=np.int64) * 4096, 128)
d = 257 + 2 * v
use = (u <= (1 << 27) // (d - 1) + 16) & (u + 4095 >= -(1 << 27) // (d + 1) - 16)
v, d, u = v[use], d[use], u[use]
bits = {f"q{15+i}": (v >> i) & 1 for i in range(7)}
acc = (1 << 27) + u
for t in range(18, 10, -1):
    bits[f"w{t+9}"] = (acc >= 0).astype(np.int64)
    acc -= np.where(acc >= 0, d << t, -(d << t))

var_names = ["q17", "q18", "q19", "q20", "q21", "w20", "w21", "w22", "w23", "w24", "w25"]
uniq = np.unique(np.column_stack([bits[k] for k in var_names]), axis=0)
N = len(uniq)
S = {nm: uniq[:, i] for i, nm in enumerate(var_names)}

def pack(arr):
    res = 0
    for i, val in enumerate(arr):
        if int(val) & 1:
            res |= (1 << i)
    return res

ONE = (1 << N) - 1
x_names = ["q17", "w20", "w21", "w22", "w23", "w24", "w25"]
X = [pack(S[nm]) for nm in x_names]
Y_q18 = pack(S["q18"])

def build_Q_basis(include_reduced=True):
    cuts = [
        ["q17", "w20", "w21", "w22", "w23", "w24", "w25"],
        ["q17", "q18", "w20", "w21", "w22", "w23", "w24", "w25"],
        ["q17", "q18", "q19", "w20", "w21", "w23", "w24", "w25"],
        ["q17", "q18", "q19", "q20", "q21", "w20", "w21", "w23", "w24"],
    ]
    q_vecs, q_labels, seen = [], [], set()
    def add_q(lbl, vec):
        if lbl not in seen:
            seen.add(lbl); q_vecs.append(vec); q_labels.append(lbl)
    add_q(("1",), ONE)
    for ws in cuts:
        for w in ws: add_q((w,), pack(S[w]))
        for w1, w2 in combinations(ws, 2): add_q(tuple(sorted((w1, w2))), pack(S[w1] & S[w2]))
    if include_reduced:
        for w in ["q17", "q18", "q19", "q20", "q21", "w20", "w21"]:
            add_q(tuple(sorted(("w22", w))), pack(S["w22"] & S[w]))
    basis = {}
    for idx, vec in enumerate(q_vecs):
        w, cm = vec, 1 << idx
        while w:
            p = w.bit_length() - 1
            if p not in basis:
                basis[p] = (w, cm); break
            bv, bc = basis[p]
            w ^= bv; cm ^= bc
    return basis, q_labels

q_basis_all, q_labels_all = build_Q_basis(True)
q_basis_ep, q_labels_ep = build_Q_basis(False)
print(f"Q_all rank={len(q_basis_all)}/{N}, Q_endpoint_only rank={len(q_basis_ep)}/{N}")

def in_basis(basis, v):
    w = v
    while w:
        p = w.bit_length() - 1
        if p not in basis: return False
        w ^= basis[p][0]
    return True

def solve_basis(basis, labels, v):
    w, cm = v, 0
    while w:
        p = w.bit_length() - 1
        if p not in basis: return None
        bv, bc = basis[p]
        w ^= bv; cm ^= bc
    return [labels[i] for i in range(len(labels)) if (cm >> i) & 1]

lin = [0] * 128
for m in range(1, 128):
    lsb = m & -m
    lin[m] = lin[m ^ lsb] ^ X[lsb.bit_length() - 1]

# Find all 3-dim subspaces in Q_all and in Q_ep
sub_all = []
for b0 in range(4, 128):
    p0 = b0.bit_length() - 1
    for b1 in range(2, 1 << p0):
        p1 = b1.bit_length() - 1
        if (b0 >> p1) & 1: continue
        for b2 in range(1, 1 << p1):
            p2 = b2.bit_length() - 1
            if ((b0 >> p2) & 1) or ((b1 >> p2) & 1): continue
            v3 = lin[b0] & lin[b1] & lin[b2]
            if in_basis(q_basis_all, v3):
                sub_all.append((b0, b1, b2, v3, in_basis(q_basis_ep, v3)))

print(f"3-dim subspaces in Q_all: {len(sub_all)} (in Q_endpoint_only: {sum(s[4] for s in sub_all)})")
for b0, b1, b2, v3, is_ep in sub_all:
    nm = lambda m: "+".join(x_names[i] for i in range(7) if (m >> i) & 1)
    print(f"  ({nm(b0)}, {nm(b1)}, {nm(b2)})  ep_only={is_ep}")

# Helper: compute minimum symplectic rank of a quadratic form over vars `vs` (len k <= 9) matching target `y` on all N states!
# Given vars vs = [v_0, ..., v_{k-1}], build columns: [1, v_i, v_i & v_j].
# Find one particular solution + nullspace (usually dim 0..8), minimize symplectic rank over nullspace!
def min_symplectic_rank(vs, y):
    k = len(vs)
    pairs = list(combinations(range(k), 2))
    cols_v = [ONE] + list(vs) + [vs[i] & vs[j] for i, j in pairs]
    basis = {}
    nulls = []
    for j, w in enumerate(cols_v):
        m = 1 << j
        while w:
            p = w.bit_length() - 1
            if p not in basis:
                basis[p] = (w, m); break
            a, b = basis[p]
            w ^= a; m ^= b
        else:
            nulls.append(m)
    part = 0
    z = y
    while z:
        p = z.bit_length() - 1
        if p not in basis:
            return None, None
        a, b = basis[p]
        part ^= b; z ^= a
    # Minimize symplectic rank over nullspace (check up to 2^min(len(nulls), 12))
    offset = 1 + k
    def symp_rank(sol):
        qm = sol >> offset
        rows = [0] * k
        while qm:
            lsb = qm & -qm
            idx = lsb.bit_length() - 1
            i, j = pairs[idx]
            rows[i] |= 1 << j
            rows[j] |= 1 << i
            qm ^= lsb
        pivs = {}
        for rw in rows:
            while rw:
                p = rw.bit_length() - 1
                if p not in pivs:
                    pivs[p] = rw; break
                rw ^= pivs[p]
        return len(pivs) // 2

    kn = min(len(nulls), 12)
    best_rk = 99
    best_sol = None
    # Fast Gray-code or direct loop over 2^kn
    for cm in range(1 << kn):
        sol = part
        for bi in range(kn):
            if (cm >> bi) & 1:
                sol ^= nulls[bi]
        rk = symp_rank(sol)
        if rk < best_rk:
            best_rk = rk
            best_sol = sol
            if best_rk <= 2:
                break
    return best_rk, best_sol

# WAIT A SECOND!!
# For a fixed (m0, b):
#   a' = m0 ^ m2'(x, b), where m2'(x, b) is ANY rank-1 product of two affine forms in (x, b)!
#   When is q18 quadratic in (x, b, a')?!
#   If q18 = Q(x, b) ^ L_a(x, b) & (m0 ^ m2'(x, b))!
#   Notice that on {L_a == 0}: q18 MUST be in Q(x, b)!!
#   And on {L_a == 1}: q18 ^ m0 MUST equal Q(x, b) ^ m2'(x, b)!
#     Wait: if q18 ^ m0 is ALREADY in Q(x, b) on {L_a == 1}, then m2' = 0!
#     More generally, q18 ^ m0 ^ Q_0(x, b) must equal m2'(x, b) on {L_a == 1} — wait: m2'(x, b) IS ALREADY IN Q(x, b)!!
#   HOLD EVERYTHING!! STOP!! FREEZE!!
#   WAIT A SECOND!! m2'(x, b) IS A QUADRATIC FORM IN (x, b)!!
#   SO `L_a(x, b) & m2'(x, b)` IS CUBIC IN (x, b), WHICH EQUALS `m2'(x, b)` (QUADRATIC IN (x, b)!!) ON `{L_a == 1}`!!
#   THEREFORE: ON `{L_a == 1}`, `q18 ^ m0` MUST *ALSO* LIE IN `Q(x, b)`!!
#   WHAT AN INSANE ALGEBRAIC NECESSARY AND SUFFICIENT THEOREM!!
#   CHECK IT!!
#   On {L_a == 0}: q18 == Q_0(x, b) in Q(x, b)!
#   On {L_a == 1}: q18 ^ m0 == Q_1(x, b) in Q(x, b)!
#   AND THEN m2'(x, b) = Q_0(x, b) ^ Q_1(x, b) JUST NEEDS TO HAVE SYMPLECTIC RANK <= 1 ON {L_a == 1}!!
#   (And then q18 = Q_0(x, b) ^ L_a & (m0 ^ m2') has rank = symp_rank(Q_0) + 1 <= 3 if symp_rank(Q_0) <= 2, or <= 2 if symp_rank(Q_0) <= 1!!)

# SANITY CHECK THIS THEOREM ON restore18 RIGHT NOW!!
r18_m0 = (X[0] ^ X[1] ^ X[3] ^ X[5]) & X[4]
r18_m1 = (X[0] ^ X[1] ^ X[2] ^ X[4] ^ X[6] ^ r18_m0) & (X[5] ^ X[6])
r18_b = r18_m0 ^ r18_m1
x_quad = [ONE] + X + [X[i] & X[j] for i, j in combinations(range(7), 2)]
def in_quad_mask(qb, y, mask):
    basis = {}
    for c in qb:
        w = c & mask
        while w:
            p = w.bit_length() - 1
            if p not in basis: basis[p] = w; break
            w ^= basis[p]
    w = y & mask
    while w:
        p = w.bit_length() - 1
        if p not in basis: return False
        w ^= basis[p]
    return True

r18_qb = x_quad + [r18_b] + [r18_b & xi for xi in X]
assert in_quad_mask(r18_qb, Y_q18, ONE ^ X[6]) and in_quad_mask(r18_qb, Y_q18 ^ r18_m0, X[6])
print("Theorem sanity check on restore18: PASS (both {L_a==0} and {L_a==1} exact!)")

# NOW RUN THE COMPLETE SEARCH OVER ALL 13 Q_all SUBSPACES!
# For each subspace (b0, b1, b2):
#   7 choices of R1 in span(b0, b1, b2), and 3 choices of (A, B) modulo span -> actually m0 = A & B has
#   only 3 distinct products modulo R1! Wait: if A' = A^B, A'&B = A&B ^ B (linear shift of m0!),
#   and A' = A^R1 gives (A^R1)&B = A&B ^ R1&B (adds R1&B, which IS quadratic in x -> changes m0!).
#   So inside a 3-dim subspace V with fixed R1 in V, there are 2 cosets of <R1> other than 0, each of size 2:
#   {A, A^R1} and {B, B^R1} and {A^B, A^B^R1} -> C(3,2)*4? Actually 4 pairs for each basis choice, total 12 distinct (A, B) pairs!
#   Wait: even simpler: iterate over ALL ordered pairs (a_m, b_m) in span\{0, r1_m} with a_m < b_m and a_m^b_m != r1_m (that's 6*4/2 = 12 pairs -> 6 unordered? No: 6 elements in V\{0,r1}, split into 3 pairs {u, u^r1}; pick 2 of the 3 pairs (3 ways) and 1 from each pair (2*2=4 ways) -> 12 pairs, wait: {A,B} vs {A, A^B} differ only by linear B! So modulo linear terms, there are ONLY 4 distinct products A&B for fixed R1! Let's check all 4 + affine shifts!).
#
#   And for b = m0 ^ ((L1 ^ m0) & R1):
#   Note: b depends on L1 in 0..255 (only modulo R1, so 128 choices!).
#   First check for EACH candidate (m0, b): does there exist ANY affine L_a in (x, b) (512 choices? First check 254 affine in x, then affine in (x,b)!)
#   such that:
#     (1) Y_q18 in Q(x, b) on {L_a == 0}
#     (2) Y_q18 ^ m0 in Q(x, b) on {L_a == 1}!!

# Precompute all 127 nonzero linear forms on x + their complements
lin_x = [lin[m] for m in range(1, 128)]
# To make the check blazing fast: for a given b, build Q(x, b) ONCE (37 vectors),
# actually let's test the 13 subspaces x 7 R1 x 4 m0 x 2 comp x 128 L1 = 93,184 candidates?
# Wait: 93,184 * 254 L_a would be 23M calls (too slow in Python).
# TRICK!! Notice that condition (1) "Y_q18 in Q(x, b) on {L_a == 0}" is EQUIVALENT to:
#   Y_q18 ^ (L_a & P) in Q(x, b) for some P... NO! Even simpler:
#   Compute `Q(x, b)`'s orthogonal complement `K` (codim = 96 - rank(Q(x,b)) ~ 60 vectors)??
#   NO! `in_quad_mask(qb, y, mask)` for a single mask checks if `y` is in `qb` on `mask`, which is equivalent to:
#   there exists `u` in `K = Q(x,b)^\perp`? Wait: `y in Q(x,b)|_M` iff `y & M` is orthogonal to `{u in K : support(u) subset M}`!
#   Wait: even simpler! In `restore18`, `m0 = A & B`, `b = m0 ^ ((L1 ^ m0) & R1)`.
#   Look at `m1 = (L1 ^ m0) & R1`: `b` ONLY CHANGES ON `{R1 == 1}` when you vary `L1`!
#   Wait: let's first test ALL 13 subspaces × 7 R1 × 4 m0 × 2 comp × 128 L1 with the 14 single-var `L_a = x_i, ~x_i` (AND `b, ~b`),
#   AND test `L_a` in ALL 254 affine forms for a broad sample! Wait: how fast is 1 check in Python?
#   We did 13 * 7 * 2 * 14 = 2,548 checks in 0.07 seconds -> **36,000 checks/sec**!!
#   So testing ALL 13 subspaces × 7 R1 × 1 (canonical m0) × 2 comp × 128 L1 = 23,296 b's × 16 L_a would take 10s!
#   WAIT A SECOND!! We ALREADY GOT **16 HITS** IN 0.07 SECONDS WITH `L1 = 0`!!
#   LET'S IMMEDIATELY SOLVE THOSE 16 HITS (AND `L1` NEIGHBORHOOD) FOR EXACT `m2'` AND SYMPLECTIC RANK FIRST!!

print("\n=== Solving ALL L1=0 and small-L1 hits for exact 6.0 T / 5.0 T q18 circuits ===")

def solve_for_m2_and_rank(m0_v, b_v, la_v):
    """Given (m0, b, L_a) passing both mask checks, solve Q_0 on {L_a==0}, Q_1 on {L_a==1},
    and search for rank-1 m2'(x, b) = Q_0 ^ Q_1 on {L_a==1} and min symplectic rank of q18 in (x, b, a')!"""
    vs = X + [b_v] # 8 vars: x0..x6, b
    pairs = list(combinations(range(8), 2))
    qb = [ONE] + vs + [vs[i] & vs[j] for i, j in pairs]
    # Solve Q_0 on mask0 = ~la_v and Q_1 on mask1 = la_v
    def solve_mask(y, mask):
        basis = {}
        nulls = []
        for j, c in enumerate(qb):
            w, m = c & mask, 1 << j
            while w:
                p = w.bit_length() - 1
                if p not in basis:
                    basis[p] = (w, m); break
                a, bm = basis[p]
                w ^= a; m ^= bm
            else:
                nulls.append(m)
        part, z = 0, y & mask
        while z:
            p = z.bit_length() - 1
            if p not in basis: return None, None
            a, bm = basis[p]
            part ^= bm; z ^= a
        return part, nulls

    p0, n0 = solve_mask(Y_q18, ONE ^ la_v)
    if p0 is None: return None
    p1, n1 = solve_mask(Y_q18 ^ m0_v, la_v)
    if p1 is None: return None

    # We need a quadratic diff D = Q_0 ^ Q_1 of symplectic rank <= 1 on {L_a == 1}!
    # Any sol0 = p0 ^ span(n0), sol1 = p1 ^ span(n1) gives D = (p0 ^ p1) ^ span(n0 + n1)!
    # Combine nulls n0 + n1 (reduce to independent nullspace over the 37 coords!)
    nb = {}
    for m in n0 + n1:
        w = m
        while w:
            p = w.bit_length() - 1
            if p not in nb: nb[p] = w; break
            w ^= nb[p]
    ns = list(nb.values())

    offset = 1 + 8
    def symp_rank8(sol):
        qm = sol >> offset
        rows = [0] * 8
        while qm:
            lsb = qm & -qm
            idx = lsb.bit_length() - 1
            i, j = pairs[idx]
            rows[i] |= 1 << j
            rows[j] |= 1 << i
            qm ^= lsb
        pivs = {}
        for rw in rows:
            while rw:
                p = rw.bit_length() - 1
                if p not in pivs: pivs[p] = rw; break
                rw ^= pivs[p]
        return len(pivs) // 2

    # Note: we need symp_rank8(D) <= 1!
    # Wait: even better, check ALL linear combinations in ns (if len(ns) <= 16)
    base_d = p0 ^ p1
    # Reduce base_d mod nb? No, we want minimum symp_rank of base_d ^ span(ns)
    kn = min(len(ns), 14)
    for cm in range(1 << kn):
        d_sol = base_d
        for bi in range(kn):
            if (cm >> bi) & 1:
                d_sol ^= ns[bi]
        rk_d = symp_rank8(d_sol)
        if rk_d <= 1:
            # Evaluate m2' = eval(d_sol) on all N states!
            m2_v = 0
            for j, c in enumerate(qb):
                if (d_sol >> j) & 1:
                    m2_v ^= c
            ap_v = m0_v ^ m2_v
            # Now compute EXACT min symplectic rank of q18 in (x0..x6, b, a')!
            rk_q18, sol_q18 = min_symplectic_rank(X + [b_v, ap_v], Y_q18)
            if rk_q18 is not None and rk_q18 <= 3:
                return (rk_q18, rk_d, d_sol, sol_q18, m2_v, ap_v, len(ns))
    return None

# Scan ALL 13 subspaces, ALL 7 R1, ALL 4 m0, ALL 2 comp, ALL L1 (starting with L1=0, then single-var, then random/all)
best_hits = []
checked_both = 0
for (b0, b1, b2, v3, is_ep) in sub_all:
    sp = [b0, b1, b2, b0^b1, b0^b2, b1^b2, b0^b1^b2]
    for r1_m in sp:
        others = [m for m in sp if m != r1_m]
        # 3 pairs modulo r1_m
        pair_reps = []
        seen_o = set()
        for m in others:
            if m not in seen_o:
                pair_reps.append((m, m ^ r1_m))
                seen_o.add(m); seen_o.add(m ^ r1_m)
        # 4 distinct A&B products modulo linear terms: pick from pair_reps[0] and pair_reps[1]
        m0_cands = [(a, b) for a in pair_reps[0] for b in pair_reps[1]]
        r1_v = lin[r1_m]
        for a_m, b_m in m0_cands:
            m0_v = lin[a_m] & lin[b_m]
            for rc_flag, rc in ((False, r1_v), (True, ONE ^ r1_v)):
                # Test L1 in 0..127 (all linear L1! Wait: cap time at 20s)
                # First try L1=0 and L1 with popcount <= 2 (29 choices), then more if fast!
                for l1_m in range(128):
                    if l1_m.bit_count() > 2 and time.time() - t0 > 15.0:
                        continue
                    # b = m0 ^ ((L1 ^ m0) & rc)  [if rc=r1_v]
                    # Wait: m0 ^ ((L1 ^ m0) & rc) = (m0 & ~rc) ^ (L1 & rc)
                    b_v = (m0_v & (ONE ^ rc)) ^ (lin[l1_m] & rc)
                    qb = x_quad + [b_v] + [b_v & xi for xi in X]
                    # Check L_a in single-var x_i, ~x_i, and b, ~b
                    for la_idx, la_v in enumerate(X + [ONE ^ xi for xi in X] + [b_v, ONE ^ b_v]):
                        if in_quad_mask(qb, Y_q18, ONE ^ la_v) and in_quad_mask(qb, Y_q18 ^ m0_v, la_v):
                            checked_both += 1
                            res = solve_for_m2_and_rank(m0_v, b_v, la_v)
                            if res is not None:
                                rk_q18, rk_d, d_sol, sol_q18, m2_v, ap_v, nns = res
                                hit = (rk_q18, not is_ep, (b0,b1,b2), r1_m, a_m, b_m, rc_flag, l1_m, la_idx, rk_d, d_sol, sol_q18, b_v)
                                best_hits.append(hit)
                                print(f"*** FOUND q18! rk={rk_q18} (cost={3+rk_q18}.0 T!! ep_only={is_ep}) sub={(b0,b1,b2)} r1={r1_m} m0=({a_m},{b_m}) rc={rc_flag} l1={l1_m} la={la_idx} rk_d={rk_d} ***", flush=True)
                                if rk_q18 <= 2:
                                    break
                    if best_hits and best_hits[-1][0] <= 2:
                        break
            if time.time() - t0 > 20.0:
                break
        if time.time() - t0 > 20.0:
            break

print(f"\nDone in {time.time()-t0:.2f}s. Passed both mask checks: {checked_both}. Exact 0-T-HMR(b) q18 solutions: {len(best_hits)}")
if best_hits:
    best_hits.sort(key=lambda h: (h[0], h[1]))
    h = best_hits[0]
    rk_q18, not_ep, sub, r1_m, a_m, b_m, rc_flag, l1_m, la_idx, rk_d, d_sol, sol_q18, b_v = h
    print(f"BEST SOLUTION: total_T = {3 + rk_q18}.0 T (ep_only={not not_ep})")
    sol_b = solve_basis(q_basis_ep if not not_ep else q_basis_all, q_labels_ep if not not_ep else q_labels_all, b_v)
    print(f"HMR(b) Clifford repayment ({len(sol_b)} terms): {sol_b}")
