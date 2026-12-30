"""Search for a q18 restore18 schedule whose HMR(b) cubic debt lies in the
60-dim deferred Clifford quadratic span Q_all (Cut0..Cut3 + reduced.py w22),
eliminating restore18's 0.5 T CANDC (6.5 T -> 6.0 T, or 5.0 T if rank-2 exists!).
"""
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import sys, time
import numpy as np
from itertools import combinations

t_start = time.time()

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

# 2. Build exact Q_all basis (and its parity-check nullspace!)
cuts = [
    ["q17", "w20", "w21", "w22", "w23", "w24", "w25"],
    ["q17", "q18", "w20", "w21", "w22", "w23", "w24", "w25"],
    ["q17", "q18", "q19", "w20", "w21", "w23", "w24", "w25"],
    ["q17", "q18", "q19", "q20", "q21", "w20", "w21", "w23", "w24"],
]
q_vecs = []
q_labels = []
seen = set()
def add_q(lbl, vec):
    if lbl not in seen:
        seen.add(lbl)
        q_vecs.append(vec)
        q_labels.append(lbl)

add_q(("1",), ONE)
for ws in cuts:
    for w in ws:
        add_q((w,), pack(S[w]))
    for w1, w2 in combinations(ws, 2):
        add_q(tuple(sorted((w1, w2))), pack(S[w1] & S[w2]))
for w in ["q17", "q18", "q19", "q20", "q21", "w20", "w21"]:
    add_q(tuple(sorted(("w22", w))), pack(S["w22"] & S[w]))

# Build row-reduced basis for Q_all: dict pivot_bit -> (vec, coeff_mask)
q_basis = {}
for idx, vec in enumerate(q_vecs):
    w = vec
    cm = 1 << idx
    while w:
        p = w.bit_length() - 1
        if p not in q_basis:
            q_basis[p] = (w, cm)
            break
        bv, bc = q_basis[p]
        w ^= bv
        cm ^= bc

print(f"N={N}, Q_all rank={len(q_basis)}/{N} (codim={N - len(q_basis)})")

def in_Q(v):
    w = v
    while w:
        p = w.bit_length() - 1
        if p not in q_basis:
            return False
        w ^= q_basis[p][0]
    return True

def solve_Q(v):
    w = v
    cm = 0
    while w:
        p = w.bit_length() - 1
        if p not in q_basis:
            return None
        bv, bc = q_basis[p]
        w ^= bv
        cm ^= bc
    return [q_labels[i] for i in range(len(q_labels)) if (cm >> i) & 1]

# 3. Precompute all 127 nonzero linear forms on x (7 vars), and all distinct rank-1 products m0 = A & B
lin = [0] * 128
for m in range(1, 128):
    lsb = m & -m
    lin[m] = lin[m ^ lsb] ^ X[lsb.bit_length() - 1]
# Also affine forms (with constant 1): 256 forms, index 0..255 where bit 7 = const
aff = [lin[m] for m in range(128)] + [lin[m] ^ ONE for m in range(128)]

# Distinct rank-1 quadratic products (modulo Q_0? No, keep actual products A & B with affine A, B!)
# Note: (A^1)&B = A&B ^ B, so up to linear terms, A & B only depends on linear parts (m1, m2) with 1<=m1<m2<128!
# Wait: m0 & R1 = (A & B) & R1; if A is shifted by 1, ((A^1)&B)&R1 = A&B&R1 ^ B&R1, and B&R1 is ALREADY in Cut0 subset of Q_all!
# SO membership of (A & B) & R1 in Q_all depends ONLY on the LINEAR parts of A, B, R1!!
# THAT'S AMAZING! There are only C(127, 2) = 8001 pairs (m1, m2) and 127 R1 (and symmetric in {m1, m2, r1}!!)!
# Wait: A & B & R1 is symmetric in (A, B, R1), and depends ONLY on the 3-dim linear subspace span{A, B, R1}?!
# Wait: (A^B)&B&R1 = A&B&R1 ^ B&R1 == A&B&R1 mod Q_all!
# YES!! Membership of (A & B & R1) in Q_all depends ONLY on the 3-dimensional subspace V = span{A, B, R1} of GF(2)^7!!
# How many 3-dim subspaces of GF(2)^7 are there?!
# (127 * 126 * 124) / (7 * 6 * 4) = 11,811!! ONLY 11,811 3-DIM SUBSPACES!!

print("Enumerating all 11,811 3-dim linear subspaces of GF(2)^7 for A & B & R1 in Q_all...")
# Represent each 3-dim subspace by its RREF basis (b0 > b1 > b2)
subspaces = []
for b0 in range(4, 128):
    p0 = b0.bit_length() - 1
    for b1 in range(2, 1 << p0):
        p1 = b1.bit_length() - 1
        if (b0 >> p1) & 1: continue
        for b2 in range(1, 1 << p1):
            p2 = b2.bit_length() - 1
            if ((b0 >> p2) & 1) or ((b1 >> p2) & 1): continue
            v3 = lin[b0] & lin[b1] & lin[b2]
            if in_Q(v3):
                subspaces.append((b0, b1, b2, v3))

print(f"Found {len(subspaces)} / 11811 3-dim subspaces where A&B&R1 is in Q_all! ({time.time()-t_start:.2f}s)")

# Wait: also check if A & B & R1 is ALREADY in Cut0 (degenerate on the 96 states)!
q0_basis = {}
for idx, vec in enumerate(q_vecs):
    if all(w in x_names or w == "1" for w in q_labels[idx]):
        w = vec
        while w:
            p = w.bit_length() - 1
            if p not in q0_basis:
                q0_basis[p] = w; break
            w ^= q0_basis[p]
def in_Q0(v):
    w = v
    while w:
        p = w.bit_length() - 1
        if p not in q0_basis: return False
        w ^= q0_basis[p]
    return True

non_trivial_sub = [s for s in subspaces if not in_Q0(s[3])]
print(f"  Of which in Cut0 (deg<=2 on 96 states): {len(subspaces) - len(non_trivial_sub)}")
print(f"  STRICTLY NEW deferred-Clifford triples (in Q_all \\ Cut0): {len(non_trivial_sub)}")

# Print a few strictly new triples!
for b0, b1, b2, v3 in non_trivial_sub[:10]:
    sol = solve_Q(v3)
    print(f"    triple ({b0},{b1},{b2}) -> {len(sol)} terms in Q_all: {sol[:6]}...")

# 4. NOW TEST EVERY (m0, R1, L1) FROM THESE SUBSPACES FOR A 5.0 T OR 6.0 T q18 CIRCUIT!!
# In restore18:
#   a = m0 = A & B (where A, B affine in span, wait: let's check both linear and affine shifts!)
#   b = m0 ^ ((L1 ^ m0) & R1)  (note: adding affine shifts to A, B, R1 only adds Cut0 terms to b, so b stays in Q_all!!)
#   a' = m0 ^ m2'(x, b)
#   q18 = quad(x, b, a') of symplectic rank <= 3 (6.0 T) or <= 2 (5.0 T)!!
# Wait: for a given (m0, b), when does there EXIST a rank-1 product m2'(x, b) such that q18 is quadratic in (x, b, a')?
# Notice: if q18 is quadratic in (x, b, a') with a' = m0 ^ m2'(x, b), then:
#   q18 = Q(x, b) ^ (L_a(x, b) & (m0 ^ m2'(x, b)))
# Let's first check a SUPER FAST condition:
#   Given (m0, b), compute the quadratic span Q(x, b) (dimension <= 1 + 8 + 28 = 37).
#   Wait: in restore18, L_a = x[6] = w25 (just ONE linear form in (x, b)!).
#   For ANY fixed linear form L_a in (x, b) (255 choices):
#     We need (q18 ^ L_a & m0) to equal Q(x, b) ^ (L_a & m2'(x, b))!
#     In particular, on {L_a == 0}: (q18) MUST lie in Q(x, b)|_{L_a==0}!!
#     WAIT A SECOND!! STOP EVERYTHING!!
#     On {L_a == 0}, L_a & a' == 0, SO q18 MUST BE QUADRATIC IN (x, b) ON {L_a == 0}!!
#     AND ON {L_a == 1}, q18 ^ m0 ^ Q(x, b) MUST BE A RANK-1 QUADRATIC m2'(x, b)!!
#     EVEN FASTER: FIRST CHECK WHICH (m0, b) EVEN HAVE A LINEAR FORM L_a(x, b) SUCH THAT q18 IS QUADRATIC IN (x, b) ON {L_a == 0}!!

# Wait: how many candidate (m0, b) come from our `subspaces`?
# For each subspace (b0, b1, b2) (all `len(subspaces)` of them):
#   Choose R1 in the 7 nonzero elements of span(b0, b1, b2), and {A, B} as a basis of span / R1 -> 7 * 1 = 7 choices of (m0_lin, R1_lin) per subspace!
#   Wait: shifting A, B, R1 by constants changes m0 by linear terms and R1 by 1 (R1^1 doesn't change span, wait: (L1^m0)&(R1^1) = (L1^m0)&R1 ^ L1 ^ m0 -> flips m0 in b = m0 ^ m1!).
#   Wait: for fixed (m0_lin, R1_lin), what are the possible b = m0 ^ ((L1 ^ m0) & R1)?
#   b = (m0 & (1^R1)) ^ (L1 & R1) (if R1 unshifted) or b = (m0 & R1) ^ (L1 & (1^R1))!
#   Notice L1 can be ANY of 256 affine forms on x!
#   Wait: let's test the `subspaces` systematically! First check how many subspaces exist!

print(f"\nTesting ALL {len(subspaces)} Q_all subspaces for 6.0 T / 5.0 T q18 restore18 schedules...")

# Helper: check if target y is in quad(x, b) on mask M
# Build quad basis of x (29 cols) once!
x_quad = [ONE] + X + [X[i] & X[j] for i, j in combinations(range(7), 2)]
# Pre-reduce x_quad? No, on a mask M we need to mask by M!

def check_quad_on_mask(cols, y, mask):
    basis = {}
    for c in cols:
        w = c & mask
        while w:
            p = w.bit_length() - 1
            if p not in basis:
                basis[p] = w; break
            w ^= basis[p]
    w = y & mask
    while w:
        p = w.bit_length() - 1
        if p not in basis:
            return False
        w ^= basis[p]
    return True

# Wait: for a given b (and arbitrary m0? No, b ALREADY fixes Q(x, b)!),
# notice the condition "there exists affine L_a(x, b) such that q18 is quadratic in (x, b) on {L_a == 0}"
# DEPENDS ONLY ON b (NOT ON m0 or m2'!!)!
# Wait: check restore18's b first to verify our test catches restore18!
r18_m0 = (X[0] ^ X[1] ^ X[3] ^ X[5]) & X[4]
r18_m1 = (X[0] ^ X[1] ^ X[2] ^ X[4] ^ X[6] ^ r18_m0) & (X[5] ^ X[6])
r18_b = r18_m0 ^ r18_m1
r18_qb = x_quad + [r18_b] + [r18_b & xi for xi in X]
assert check_quad_on_mask(r18_qb, Y_q18, ONE ^ X[6]), "Sanity check on restore18 failed!"
print("Sanity check on restore18 (L_a = x[6] = w25): PASS!")

# EVEN FASTER!! Look at the symmetry:
# For ANY subspace S = span(b0, b1, b2) in `subspaces`:
#   Let v3 = lin[b0] & lin[b1] & lin[b2] (in Q_all!).
#   Wait: b = (m0 & R1) ^ (quadratic in x)!
#   Wait: Q(x, b) = span(Q(x), b, b*x_0, ..., b*x_6)!
#   Does Q(x, b) depend on adding a LINEAR function of x to b? NO (adds Cut0 quadratic)!
#   Does Q(x, b) depend on adding a QUADRATIC function L1 & R1 to b? YES, because b*x_i gets L1*R1*x_i!
# Let's first test ALL subspaces with L_a in the 14 single-variable affine forms (x_i, ~x_i),
# AND for the non-trivial subspaces check broader L1!
# Wait: for fixed v3 = A & B & R1, notice `b = v3 ^ (L1 & R1)` (modulo linear in x, which doesn't change Q(x,b)!):
# Wait: in `restore18`, `m0 = A & B`, `b = m0 ^ ((L1 ^ m0) & R1) = m0&(1^R1) ^ L1&R1`!
# Look! `m0 & (1^R1) = A&B ^ A&B&R1`!
# So modulo Cut0 (`A&B` is in Cut0!), `b` has cubic part `v3`, AND `b` equals `v3 ^ (L1 & R1)` (plus `A&B` which IS in Cut0, wait: `A&B` TIMES `x_i` IS cubic!!).
# So `b = (A & B) ^ (A & B & R1) ^ (L1 & R1)` (or with R1 complemented: `b = (A & B & R1) ^ (L1 & (1^R1))`)!

# Wait: BEFORE testing random L1, let's check a MUCH SIMPLER thing first:
# Can we take restore18's EXACT b (or small tweak) and check ALL 256 L1 for our `len(subspaces)` subspaces?
# Wait: how many `subspaces` did we find? We'll see in the printout! Let's cap runtime to ~10s and print stats first.
found = []
# Check first if ANY b = v3 (purely cubic from subspace, L1=0, R1=0) or b = (A&B)&(1^R1) ^ (L1&R1) passes!
# Actually, let's test the 7-variable linear forms L_a = lin[la] (and ~lin[la])!
# First let's print how many subspaces exist, then search systematically on the best ones.
for idx_s, (b0, b1, b2, v3) in enumerate(subspaces):
    if time.time() - t_start > 12.0:
        print(f"Time cap reached at subspace {idx_s}/{len(subspaces)}")
        break
    # Try the 7 choices of R1 in span(b0, b1, b2)
    sp = [b0, b1, b2, b0^b1, b0^b2, b1^b2, b0^b1^b2]
    for r1_m in sp:
        # pick A, B completing basis with r1_m
        others = [m for m in sp if m != r1_m]
        a_m = others[0]
        b_m = next(m for m in others if m != a_m and m != (a_m ^ r1_m))
        m0_v = lin[a_m] & lin[b_m]
        r1_v = lin[r1_m]
        # Try complement of r1 too:
        for rc in (r1_v, ONE ^ r1_v):
            # Try L1 = 0 and a few fast L1? Better: check if for ANY L1 (128 choices),
            # b = (m0_v & rc) ^ (lin[l1] & (ONE ^ rc)) passes with L_a = x[i] or ~x[i]!
            # Wait: check L1=0 first across ALL subspaces (super fast!)
            b_cand = m0_v & rc
            qb = x_quad + [b_cand] + [b_cand & xi for xi in X]
            for xi in X:
                if check_quad_on_mask(qb, Y_q18, ONE ^ xi) or check_quad_on_mask(qb, Y_q18, xi):
                    found.append((b0, b1, b2, r1_m, rc == r1_v, 0, xi))
                    if len(found) <= 5:
                        print(f"  HIT (L1=0)! sub={(b0,b1,b2)} r1={r1_m} comp={rc!=r1_v}")

print(f"Quick L1=0 scan done in {time.time()-t_start:.2f}s, hits={len(found)}")
