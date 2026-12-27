"""Test 6-helper inv6 Step A: can AW ^ L(p[0..5]) be computed in <= 5 ANDs of (A, B, W)?
Also check: can (A*W, B*W) have ANY 6-helper <=19-T decomposition using CaDiCaL / Z3!
"""
import functools, operator
import numpy as np
import z3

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

def xor_all(lst):
    if not lst: return z3.BoolVal(False)
    return functools.reduce(z3.Xor, lst)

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

# GF(64) = GF(8)[h]/(h^2 + h + k)
k = 1  # Tr(1) = 1 in GF(8)
# 6 raw ANDs of GF(8) Karatsuba mul(a, b):
# a0b0, a1b1, a2b2, (a0^a1)(b0^b1), (a0^a2)(b0^b2), (a1^a2)(b1^b2)
RAW_MASKS = [(1,1), (2,2), (4,4), (3,3), (5,5), (6,6)]
def parity(x): return x.bit_count() & 1

A = np.zeros(64, dtype=int)
B = np.zeros(64, dtype=int)
W = np.zeros(64, dtype=int)
AW = np.zeros(64, dtype=int)
BW = np.zeros(64, dtype=int)
P = np.zeros((6, 64), dtype=np.uint8)
for x in range(64):
    a, b = x & 7, x >> 3
    n = mul8(a, a) ^ mul8(a, b) ^ mul8(k, mul8(b, b))
    w = inv8(n)
    A[x], B[x], W[x] = a, b, w
    AW[x], BW[x] = mul8(a, w), mul8(b, w)
    for t, (ma, mb) in enumerate(RAW_MASKS):
        P[t, x] = parity(a & ma) & parity(b & mb)

def bits_mat(arrs):
    return np.array([(arr >> i) & 1 for arr in arrs for i in range(3)], dtype=np.uint8)

X_ABW = bits_mat([A, B, W])   # (9, 64)
Y_AW  = bits_mat([AW])        # (3, 64)
Y_BW  = bits_mat([BW])        # (3, 64)

# First check: rank of linear+quad in (A, B, W) plus P!
Q_ABW = np.vstack([X_ABW] + [X_ABW[i] & X_ABW[j] for i in range(9) for j in range(i+1, 9)])
print("Rank of lin+quad(A,B,W):", gf2_rank(Q_ABW), "/ 45")
print("Rank of lin+quad(A,B,W) + P:", gf2_rank(np.vstack([Q_ABW, P])))
# Note: P is already in quad(A, B), which is a subset of Q_ABW!
# WAIT: P is ALREADY in quad(A, B), so adding L(P) to Y_AW DOES allow cancelling A*B terms!
# Let's check with Z3 if Y_AW[o] = L(A,B,W) ^ M_p[o]*P ^ sum_{t=0}^{R-1} c[o,t]*(u_t.(A,B,W))*(v_t.(A,B,W))
# has a solution for R = 4 or R = 5! (In-place Step A into temp initialized with M_p * P!)
def solve_stepA(R):
    s = z3.Solver()
    s.set("timeout", 15000)
    nin = 9
    U = [[z3.Bool(f"u_{t}_{i}") for i in range(nin)] for t in range(R)]
    V = [[z3.Bool(f"v_{t}_{i}") for i in range(nin)] for t in range(R)]
    C = [[z3.Bool(f"c_{o}_{t}") for t in range(R)] for o in range(3)]
    L = [[z3.Bool(f"l_{o}_{i}") for i in range(nin)] for o in range(3)]
    Mp = [[z3.Bool(f"mp_{o}_{j}") for j in range(6)] for o in range(3)]
    for x in range(1, 64):
        p = []
        for t in range(R):
            ux = xor_all([U[t][i] for i in range(nin) if X_ABW[i, x]])
            vx = xor_all([V[t][i] for i in range(nin) if X_ABW[i, x]])
            p.append(z3.And(ux, vx))
        for o in range(3):
            terms = [L[o][i] for i in range(nin) if X_ABW[i, x]]
            terms += [Mp[o][j] for j in range(6) if P[j, x]]
            terms += [z3.And(C[o][t], p[t]) for t in range(R)]
            s.add(xor_all(terms) == bool(Y_AW[o, x]))
    res = s.check()
    print(f"StepA (A,B,W) + L(P) -> AW with R={R}: {res}", flush=True)
    if res == z3.sat:
        m = s.model()
        for t in range(R):
            um = sum((1 << i) for i in range(nin) if z3.is_true(m[U[t][i]]))
            vm = sum((1 << i) for i in range(nin) if z3.is_true(m[V[t][i]]))
            cm = sum((1 << o) for o in range(3) if z3.is_true(m[C[o][t]]))
            print(f"  term {t}: u={um:#05x} v={vm:#05x} c={cm:#x}")
        for o in range(3):
            pm = sum((1 << j) for j in range(6) if z3.is_true(m[Mp[o][j]]))
            lm = sum((1 << i) for i in range(nin) if z3.is_true(m[L[o][i]]))
            print(f"  out {o}: Mp={pm:#04x} L={lm:#05x}")
        return True
    return False

# Wait: even better, check Agniv's trick! What if ONE of the 3 bits of AW uses aux as CONTROL,
# i.e. 1 or 2 bits of temp hold aux (which are read as controls AND later HMR'd!)?
# First test pure L(P) preload (0 extra aux bits needed, 0 extra HMR!):
for R in (4, 5):
    if solve_stepA(R): break

# Also check if ANY single linear combination c . AW is quadratic of rank <= 1 or 2 in (A,B,W) mod P!
print("\nChecking quadratic rank of every nonzero linear combo of (AW, BW) mod span(A,B,W,P)...")
# In fact, check the EXACT rank of the 3x3 symmetric/alternating matrices of AW[o] over (A, B, W)!
#Wait: for a 9-variable quadratic form q(x) = x^T Q x, over GF(2) its minimum AND count = rank(Q + Q^T)/2!
# Even faster: we have ALL 64 points! Wait: 9 bits -> 45 monomials on 64 points!
# Check whether Y_AW[o] lies in Q_ABW AT ALL, and find its exact unique representation in Q_ABW!
Q_full = np.vstack([Q_ABW, Y_AW, Y_BW])
print("Rank of Q_ABW + Y_AW + Y_BW:", gf2_rank(Q_full), "(vs Q_ABW alone:", gf2_rank(Q_ABW), ")")
# Find nullspace of Q_ABW (how many quadratic syzygies exist in (A,B,W)!)
# Wait: 45 monomials, rank = 45? Let's see!
