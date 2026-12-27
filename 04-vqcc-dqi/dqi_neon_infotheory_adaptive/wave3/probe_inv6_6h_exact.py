# SPDX-License-Identifier: Apache-2.0
"""Test exact 6-helper (12-qubit total) inverse_six_deferred <= 20 T / <= 19 T!
  Step 1: w = N_3(a, b) using 6 raw GF(8) ANDs p[0..5], ALSO preloading t[0..2] = L(p) for 0 extra T!
  Step 2: w <- w^{-1} in GF(8) (3 T)
  Step 3 (Step A): can t ^= f_A(a, b, w) produce u = a*w (or (a+b)*w, or ANY invertible linear image of (a*w, b*w)!)
          in <= 5 ANDs of (a, b, w)?
  Step 4 (Step B): after swapping t <-> a and HMR(old_a), live wires are (u=a*w, b, w) (9 bits) + clean t (3 bits)!
          Can v = b*w be computed in <= 5 ANDs of (u, b, w)?!
Wait: CHECK Step B ALGEBRAICALLY FIRST!
  We know u^2 + u*v + k*v^2 = w, where v = b*w!
  We want v = b*w (a 3-bit output) as a function of (u, b, w) (9 bits, 64 valid triples (u, b, w) for (a,b) in GF(64))!
  Test whether ANY 3-bit linear image of v = b*w has quadratic representation in (u, b, w) with R <= 5 ANDs!
"""
import functools
import numpy as np

def mul8(a, b):
    r = 0
    for i in range(3):
        if (b >> i) & 1: r ^= a << i
    for i in range(4, 2, -1):
        if (r >> i) & 1: r ^= 11 << (i - 3)
    return r

def inv8(a):
    if a == 0: return 0
    for b in range(1, 8):
        if mul8(a, b) == 1: return b
    raise RuntimeError

def gf2_rank(M):
    A = M.copy()
    m, n = A.shape
    r = 0
    for c in range(n):
        piv = None
        for i in range(r, m):
            if A[i, c]: piv = i; break
        if piv is None: continue
        A[[r, piv]] = A[[piv, r]]
        for i in range(m):
            if i != r and A[i, c]: A[i] ^= A[r]
        r += 1
    return r

k = 1  # h^2 + h + 1 = 0 over GF(8)
RAW_MASKS = [(1,1), (2,2), (4,4), (3,3), (5,5), (6,6)]
def parity(x): return x.bit_count() & 1

A = np.zeros(64, dtype=int)
B = np.zeros(64, dtype=int)
W = np.zeros(64, dtype=int)
U = np.zeros(64, dtype=int)  # a*w
V = np.zeros(64, dtype=int)  # b*w
P = np.zeros((6, 64), dtype=np.uint8)
for x in range(64):
    a, b = x & 7, x >> 3
    n = mul8(a, a) ^ mul8(a, b) ^ mul8(k, mul8(b, b))
    w = inv8(n)
    A[x], B[x], W[x] = a, b, w
    U[x], V[x] = mul8(a, w), mul8(b, w)
    for t, (ma, mb) in enumerate(RAW_MASKS):
        P[t, x] = parity(a & ma) & parity(b & mb)

def bits_mat(arrs):
    return np.array([(arr >> i) & 1 for arr in arrs for i in range(3)], dtype=np.uint8)

X_ABW = bits_mat([A, B, W])
X_UBW = bits_mat([U, B, W])
Y_U = bits_mat([U])
Y_V = bits_mat([V])

# Build all linear + quadratic features of X_ABW and X_UBW!
def quad_feats(X):
    n = X.shape[0]
    rows = [np.ones(X.shape[1], dtype=np.uint8)] + [X[i] for i in range(n)]
    rows += [X[i] & X[j] for i in range(n) for j in range(i+1, n)]
    return np.vstack(rows)

Q_ABW = quad_feats(X_ABW)
Q_UBW = quad_feats(X_UBW)
print(f"Q_ABW: shape={Q_ABW.shape}, rank={gf2_rank(Q_ABW)}")
print(f"Q_UBW: shape={Q_UBW.shape}, rank={gf2_rank(Q_UBW)}")

# Check EXACT algebraic identities (nullspace of Q_ABW and Q_UBW)!
# Every nullspace vector of Q_ABW is a quadratic syzygy among (a, b, w) that vanishes identically on all 64 inputs!!
print(f"Quadratic syzygies in (a,b,w): {Q_ABW.shape[0] - gf2_rank(Q_ABW)}!")
print(f"Quadratic syzygies in (u,b,w): {Q_UBW.shape[0] - gf2_rank(Q_UBW)}!")

# Wait: test ALL rank-1 ANDs (u.X)&(v.X) over (u, b, w)! Wait: 9 bits -> 511*510/2 = 130,305 pairs!
# Even better: check if ANY nonzero linear combination of V (7 combos) has quadratic complexity <= 1 or 2 in (u, b, w)!
# Wait: V = b*w IS ALREADY quadratic in (b, w) (bilinear rank 6 for 3 bits, and each single bit has rank 2 in (b,w))!
# Because there are quadratic syzygies in (u, b, w) (from u^2 + u*(b*w) + k*(b*w)^2 = w, AND a*w = u -> u*b = a*b*w...),
# we can SUBTRACT syzygies from b*w to LOWER its quadratic rank!!
# Let's print ALL syzygies of Q_UBW and Q_ABW!
def nullspace_gf2(M):
    # Find row-nullspace: vectors v such that v @ M = 0 (mod 2)
    m, n = M.shape
    aug = np.hstack([M.copy(), np.eye(m, dtype=np.uint8)])
    r = 0
    for c in range(n):
        piv = None
        for i in range(r, m):
            if aug[i, c]: piv = i; break
        if piv is None: continue
        aug[[r, piv]] = aug[[piv, r]]
        for i in range(m):
            if i != r and aug[i, c]: aug[i] ^= aug[r]
        r += 1
    return aug[r:, n:]

ns_abw = nullspace_gf2(Q_ABW)
ns_ubw = nullspace_gf2(Q_UBW)
print(f"Found {len(ns_abw)} syzygies in (a,b,w), {len(ns_ubw)} syzygies in (u,b,w)!")

# Check for EVERY nonzero 3-bit output mask c in 1..7 of Y_V (and Y_U):
# What is the MINIMUM symplectic rank (2 * min ANDs) of (c . Y_V) + syzygy over ALL syzygies in ns_ubw?!
# Note: in GF(2), a quadratic form x^T Q x (symmetric upper-triangular) has alternating matrix A = Q + Q^T,
# and its exact minimum AND count is rank(A) / 2!
def alt_rank(vec, n=9):
    # vec has length 1 + n + n*(n-1)//2
    A = np.zeros((n, n), dtype=np.uint8)
    idx = 1 + n
    for i in range(n):
        for j in range(i+1, n):
            if vec[idx]:
                A[i, j] = A[j, i] = 1
            idx += 1
    return gf2_rank(A)

# Find one solution vector for each bit of Y_U in Q_ABW, and each bit of Y_V in Q_UBW
def solve_in_rows(Q, y):
    m, n = Q.shape
    # solve v @ Q = y
    aug = np.hstack([Q.T.copy(), y.reshape(-1, 1)])
    # standard RREF on columns
    A = aug.copy()
    pivs = []
    r = 0
    for c in range(m):
        piv = None
        for i in range(r, n):
            if A[i, c]: piv = i; break
        if piv is None: continue
        A[[r, piv]] = A[[piv, r]]
        for i in range(n):
            if i != r and A[i, c]: A[i] ^= A[r]
        pivs.append((r, c))
        r += 1
    for i in range(r, n):
        if A[i, m]: return None
    sol = np.zeros(m, dtype=np.uint8)
    for ri, ci in pivs:
        sol[ci] = A[ri, m]
    return sol

print("\n=== Minimum single-output-bit quadratic rank (ANDs = alt_rank/2) ===")
for name, Q, Y, ns in [("Y_U in (a,b,w) [mod P too!]", Q_ABW, Y_U, ns_abw),
                       ("Y_V in (u,b,w)", Q_UBW, Y_V, ns_ubw)]:
    sols = [solve_in_rows(Q, Y[o]) for o in range(3)]
    print(f"\n{name}: sols exist = {[s is not None for s in sols]}, len(ns)={len(ns)}")
    # For (a,b,w), we can ALSO add any of the 6 P vectors!
    extra = []
    if "mod P" in name:
        for j in range(6):
            sp = solve_in_rows(Q, P[j])
            assert sp is not None
            extra.append(sp)
    basis_free = np.vstack([ns] + ([np.array(extra)] if extra else [])) if (len(ns) or extra) else np.zeros((0, Q.shape[0]), dtype=np.uint8)
    # Remove dependent rows in basis_free
    bf_list = []
    for row in basis_free:
        if not bf_list or gf2_rank(np.vstack(bf_list + [row])) > len(bf_list):
            bf_list.append(row)
    print(f"  Total free syzygy+preload dims = {len(bf_list)}")
    if len(bf_list) <= 12:
        for mask in range(1, 8):
            base = np.zeros(Q.shape[0], dtype=np.uint8)
            for o in range(3):
                if (mask >> o) & 1: base ^= sols[o]
            best_r = 99
            for c in range(1 << len(bf_list)):
                v = base.copy()
                for bi in range(len(bf_list)):
                    if (c >> bi) & 1: v ^= bf_list[bi]
                ar = alt_rank(v, 9)
                if ar < best_r: best_r = ar
            print(f"  out_mask={mask:03b}: min alt_rank = {best_r} (min ANDs for this bit = {best_r//2})")
