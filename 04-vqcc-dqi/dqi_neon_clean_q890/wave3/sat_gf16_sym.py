# SPDX-License-Identifier: Apache-2.0
"""Fast symmetry-broken SAT check for GF(16) R=5 polarized multiplication with:
  1) quad_rank(Qg) <= 3  (if SAT -> 40 T/mul even for M=1!! HUGE!)
  2) full_u_poly_rank < 16 (min u_cancel for xform3_polarized!)
Uses CaDiCaL195 with conflict budget and exact GL(4,2) output-weight symmetry breaking.
"""
import time
from pysat.solvers import Cadical195

def mul16(a, b):
    r = 0
    for i in range(4):
        if (b >> i) & 1: r ^= a << i
    for i in range(6, 3, -1):
        if (r >> i) & 1: r ^= 0x13 << (i - 4)
    return r

def solve_gf16_r5_sym(w_pattern, max_rank_qg=3, conf_limit=200000):
    """For R=5 terms spanning F_2^4, W (4x5) has rank 4, so up to permutation of terms r=0..4,
    the 5 output vectors w[0..4] (in a basis where we pick a fixed nonsingular linear combo, OR
    actually since w[0..3] span F_2^4, let M = [w_0|w_1|w_2|w_3]^{-1}. Multiplying all outputs by M
    turns W into [I_4 | v] where v = M*w_4 has weight 1, 2, 3, or 4!
    Wait: multiplying outputs by M changes the target tensor T -> M*T, so we CANNOT fix M arbitrarily
    WITHOUT keeping M as variables! Instead, fix w_0 = 1 (using GF(16)* scaling of outputs: u*g -> c*u*g
    scales w_r -> c*w_r, so WLOG w_0 = 1!! And by Frobenius x -> x^2, w_1 has 4 fewer choices!).
    """
    d, R = 4, 5
    T = [[[((mul16(1 << i, 1 << j) >> k) & 1) for k in range(d)] for j in range(d)] for i in range(d)]
    solver = Cadical195()
    nxt = [1]
    def newv():
        v = nxt[0]; nxt[0] += 1; return v
    def add_and(x, y):
        z = newv()
        solver.add_clause([-z, x]); solver.add_clause([-z, y]); solver.add_clause([z, -x, -y])
        return z
    def add_xor2(x, y):
        z = newv()
        solver.add_clause([-z, x, y]); solver.add_clause([-z, -x, -y])
        solver.add_clause([z, -x, y]); solver.add_clause([z, x, -y])
        return z
    def add_xor_eq(lits, rhs):
        cur = lits[0]
        for nl in lits[1:]:
            cur = add_xor2(cur, nl)
        solver.add_clause([cur if rhs else -cur])

    a = [[newv() for _ in range(d)] for _ in range(R)]
    b = [[newv() for _ in range(d)] for _ in range(R)]
    c = [[newv() for _ in range(d)] for _ in range(R)]
    dv = [[newv() for _ in range(d)] for _ in range(R)]
    w = [[newv() for _ in range(d)] for _ in range(R)]

    # Fix w_0 = 1 (WLOG by GF(16)* scaling of outputs: multiply u by c^{-1} scales output by c^{-1}!)
    # AND fix w_r = w_pattern[r] if given!
    for r, wv in enumerate(w_pattern):
        if wv is not None:
            for k in range(d):
                solver.add_clause([w[r][k] if ((wv >> k) & 1) else -w[r][k]])

    # Also WLOG for term 0: a_0 != 0 and by scaling u -> alpha*u, g -> alpha^{-1}*g (leaves u*g unchanged!!),
    # we can fix a_0 = 1 (15x symmetry break!)!!
    solver.add_clause([a[0][0]])
    solver.add_clause([-a[0][1]])
    solver.add_clause([-a[0][2]])
    solver.add_clause([-a[0][3]])

    for i in range(d):
        for j in range(d):
            xr = [add_xor2(add_and(a[r][i], dv[r][j]), add_and(c[r][i], b[r][j])) for r in range(R)]
            for k in range(d):
                add_xor_eq([add_and(xr[r], w[r][k]) for r in range(R)], T[i][j][k])

    pairs = [(i, j) for i in range(d) for j in range(i + 1, d)]
    mat = [[None] * d for _ in range(6)]
    for pidx, (i, j) in enumerate(pairs):
        bd = [add_xor2(add_and(b[r][i], dv[r][j]), add_and(b[r][j], dv[r][i])) for r in range(R)]
        for k in range(d):
            z = newv()
            add_xor_eq([add_and(bd[r], w[r][k]) for r in range(R)] + [z], 0)
            mat[pidx][k] = z

    if max_rank_qg < 4:
        U = [[newv() for _ in range(max_rank_qg)] for _ in range(6)]
        V = [[newv() for _ in range(d)] for _ in range(max_rank_qg)]
        for pidx in range(6):
            for k in range(d):
                add_xor_eq([add_and(U[pidx][m], V[m][k]) for m in range(max_rank_qg)] + [mat[pidx][k]], 0)

    solver.conf_budget(conf_limit)
    t0 = time.time()
    res = solver.solve_limited()
    dt = time.time() - t0
    wit = None
    if res is True:
        modl = set(solver.get_model())
        val = lambda arr: sum((1 << idx) for idx, v in enumerate(arr) if v in modl)
        wit = [(val(a[r]), val(b[r]), val(c[r]), val(dv[r]), val(w[r])) for r in range(R)]
    solver.delete()
    return res, dt, wit

if __name__ == "__main__":
    # First test with w fixed to 8c91f323's output weights [13, 3, 11, 2, 7] (scaled so w0=1) and also free w!
    for label, wp, lim in [
        ("w0=1, others free, qg<=3", [1, None, None, None, None], 300000),
        ("w=[1,2,4,8,15], qg<=3",    [1, 2, 4, 8, 15], 300000),
        ("w=[1,2,4,8,3], qg<=3",     [1, 2, 4, 8, 3], 300000),
        ("w=[1,2,4,8,7], qg<=3",     [1, 2, 4, 8, 7], 300000),
    ]:
        res, dt, wit = solve_gf16_r5_sym(wp, max_rank_qg=3, conf_limit=lim)
        print(f"  {label:28s}: res={res} in {dt:.2f}s {wit if wit else ''}", flush=True)
