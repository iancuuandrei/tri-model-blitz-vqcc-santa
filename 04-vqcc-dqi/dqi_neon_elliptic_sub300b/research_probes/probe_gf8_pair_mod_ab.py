"""Test exact minimum non-bilinear AND count R for (a*g, b*g) mod raw(a, b) over GF(8)!
If R <= 9 (vs 10 in GF(4)->70T): 7 * 9 = 63 T (beats pair70 by -7 T/pair -> -518 T across border + phase_lift!).
If R == 8: 7 * 8 = 56 T (-14 T/pair -> -1,036 T!!).
Method: In GF(8), each of the 6 output bits of (a*g, b*g) is a quadratic form on 9 bits (a:3, b:3, g:3)
whose a*g and b*g blocks are fixed, g*g block is 0, and (a,b)*(a,b) block (a*b, optionally a*a, b*b) is FREE!
Wait: we can model this DIRECTLY as a bilinear-like / quadratic rank search in C++ OR PySAT CaDiCaL!
Even better: write a 3-second C++20/AVX-512 quadratic flip-graph + CaDiCaL test!
First, test with PySAT CaDiCaL / Z3 AND check what (a*g, b*g) mod raw(a,b) in GF(4) gives (verify R=5!).
"""
import itertools, time
from pysat.solvers import Cadical195

def mul8(a, b):
    r = 0
    for i in range(3):
        if (b >> i) & 1: r ^= a << i
    for i in range(4, 2, -1):
        if (r >> i) & 1: r ^= 11 << (i - 3)
    return r

def mul4(a, b):
    return ((a&1)&(b&1)) ^ (((a>>1)&1)&((b>>1)&1)) | ((((a&1)&((b>>1)&1)) ^ (((a>>1)&1)&(b&1)) ^ (((a>>1)&1)&((b>>1)&1))) << 1)

# Wait: for a quadratic form Q(x) = sum_{t=1}^R c_t (u_t.x)(v_t.x) over GF(2) on n bits (x = (a, b, g)):
# The alternating matrix of (u_t.x)(v_t.x) is A_t = u_t v_t^T + v_t u_t^T (rank 2 skew-symmetric!).
# For (a*g, b*g) mod (a,b)*(a,b):
#   Output o in 0..2d-1 has FIXED off-diagonal blocks:
#     (a, g) block = M_o (for o < d) or 0 (for o >= d)
#     (b, g) block = 0 (for o < d) or M_{o-d} (for o >= d)
#     (g, g) block = 0!
#   And FREE (a, b) x (a, b) skew-symmetric block (if allow_aa_bb) or ONLY (a x b) block (if only_ab)!
# WAIT A SECOND!!
# Let's check the EXACT symplectic/alternating rank of EVERY nonzero linear combination of the 6 output matrices first!
# If a linear combo of outputs has (a,g)/(b,g) block of rank r, then ANY skew-symmetric matrix extending it has rank >= 2r!
# Wait: for GF(8), each M_o is 3x3! Any nonzero linear combination of M_0, M_1, M_2 has rank 3 (invertible 3x3!).
# So for ANY nonzero output combo, the (a,b) x g block has rank 3 => total skew rank is >= 6 => needs >= 3 ANDs just for 1 bit!
# What about ALL 6 outputs together? Let's encode the EXACT matrix-equation problem in CaDiCaL (ZERO truth-table blowup!!)!
# For n = 3d bits (d=2 -> n=6, d=3 -> n=9), there are ONLY C(n, 2) - C(2d, 2) = d*(2d) + C(d, 2) FIXED matrix entries per output!
# Wait: for d=2 (GF(4)): 2*4 + 1 = 9 fixed entries per output x 4 outputs = 36 equations!
# For d=3 (GF(8)): 3*6 + 3 = 21 fixed entries per output x 6 outputs = 126 equations!
# THAT'S TINY FOR CADICAL!! (Only 126 quadratic matrix equations over GF(2)!)

def solve_pair_mod_ab(d, mul_fn, R, only_ab=True, timeout_s=15):
    """Exact CaDiCaL SAT: does there exist R quadratic terms (u_t.x)(v_t.x) on x=(a:d, b:d, g:d)
    matching (a*g, b*g) on all (a,g), (b,g), (g,g) pairs (and (a,a),(b,b)=0 if only_ab)?"""
    n = 3 * d
    # Build target skew entries T[o][(i, j)] for 0 <= i < j < n
    # Fixed pairs:
    #   (i in a/b, j in g): a=[0..d-1], b=[d..2d-1], g=[2d..3d-1]
    #   (i in g, j in g): target = 0
    #   if only_ab: (i in a, j in a): target = 0; (i in b, j in b): target = 0
    # Note: we allow arbitrary linear terms (diagonal i==j is free because x_i^2 = x_i is linear!).
    fixed_pairs = []
    for i in range(n):
        for j in range(i + 1, n):
            in_g_i, in_g_j = (i >= 2*d), (j >= 2*d)
            in_a_i, in_a_j = (i < d), (j < d)
            in_b_i, in_b_j = (d <= i < 2*d), (d <= j < 2*d)
            if in_g_j:  # (a,g), (b,g), or (g,g)
                fixed_pairs.append((i, j))
            elif only_ab and ((in_a_i and in_a_j) or (in_b_i and in_b_j)):
                fixed_pairs.append((i, j))
    # Target values T[o][idx]
    T = []
    for o in range(2 * d):
        row = []
        for i, j in fixed_pairs:
            val = 0
            if j >= 2*d and i < 2*d:
                gbit = j - 2*d
                if o < d and i < d:
                    val = (mul_fn(1 << i, 1 << gbit) >> o) & 1
                elif o >= d and d <= i < 2*d:
                    val = (mul_fn(1 << (i - d), 1 << gbit) >> (o - d)) & 1
            row.append(val)
        T.append(row)

    # Encode in CNF for CaDiCaL!
    # Variables:
    #   u[t][i] (t in 0..R-1, i in 0..n-1)
    #   v[t][i]
    #   c[o][t] (o in 0..2d-1, t in 0..R-1)
    #   e[t][p] = (u[t][i]&v[t][j]) ^ (u[t][j]&v[t][i])  for pair p=(i,j)
    #   s[o][t][p] = c[o][t] & e[t][p]
    #   XOR_t s[o][t][p] == T[o][p]
    nv = 0
    def new_v():
        nonlocal nv; nv += 1; return nv
    clauses = []
    def add_and(z, x, y):
        clauses.append([-z, x]); clauses.append([-z, y]); clauses.append([z, -x, -y])
    def add_xor2(z, x, y):
        clauses.append([-z, x, y]); clauses.append([-z, -x, -y])
        clauses.append([z, -x, y]); clauses.append([z, x, -y])
    def add_xor_chain(vars_list, target):
        # Chain XOR of vars_list == target
        cur = vars_list[0]
        for nxt in vars_list[1:]:
            z = new_v(); add_xor2(z, cur, nxt); cur = z
        clauses.append([cur] if target else [-cur])

    U = [[new_v() for _ in range(n)] for _ in range(R)]
    V = [[new_v() for _ in range(n)] for _ in range(R)]
    C = [[new_v() for _ in range(R)] for _ in range(2*d)]
    # Symmetry break: if u_t and v_t are both on g=0, wait: u_t must touch g or v_t must touch g (otherwise pure a,b term, useless!)
    # Even simpler: force v_t to have at least one bit in g (since every useful term must couple (a,b) with g!)
    for t in range(R):
        clauses.append([V[t][2*d + k] for k in range(d)])

    E = [[new_v() for _ in fixed_pairs] for _ in range(R)]
    for t in range(R):
        for pi, (i, j) in enumerate(fixed_pairs):
            a1 = new_v(); add_and(a1, U[t][i], V[t][j])
            a2 = new_v(); add_and(a2, U[t][j], V[t][i])
            add_xor2(E[t][pi], a1, a2)

    for o in range(2*d):
        for pi in range(len(fixed_pairs)):
            prods = []
            for t in range(R):
                z = new_v(); add_and(z, C[o][t], E[t][pi]); prods.append(z)
            add_xor_chain(prods, T[o][pi])

    t0 = time.monotonic()
    with Cadical195(bootstrap_with=clauses) as solver:
        # Run with conflict budget / time check via interrupt? Just solve!
        ok = solver.solve()
        dt = time.monotonic() - t0
        print(f"GF(2^{d}) R={R} only_ab={only_ab} (vars={nv}, cls={len(clauses)}): {'SAT' if ok else 'UNSAT'} in {dt:.2f}s", flush=True)
        if ok:
            m = set(x for x in solver.get_model() if x > 0)
            for t in range(R):
                um = sum((1<<i) for i in range(n) if U[t][i] in m)
                vm = sum((1<<i) for i in range(n) if V[t][i] in m)
                cm = sum((1<<o) for o in range(2*d) if C[o][t] in m)
                print(f"  t{t}: u={um:#05x} v={vm:#05x} c={cm:#04x}")
            return True
    return False

# 1. Sanity check GF(4): R=4 (expect UNSAT), R=5 (expect SAT!)
solve_pair_mod_ab(2, mul4, 4, only_ab=True)
solve_pair_mod_ab(2, mul4, 5, only_ab=True)
# 2. Test GF(8): R=10, R=9, R=8!
# Note: in GF(8), R=10 -> 7*10 = 70T (same as GF(4)!); R=9 -> 7*9 = 63T (-7 T/pair!!); R=8 -> 56T!!
# Test R=10 first (fast!), then R=9!
solve_pair_mod_ab(3, mul8, 10, only_ab=False)
solve_pair_mod_ab(3, mul8, 9, only_ab=False)
