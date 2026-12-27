# SPDX-License-Identifier: Apache-2.0
"""Fast PySAT (CaDiCaL 1.9.5) algebraic complexity probes for:
  1. Polarized cross-rank R_pol(GF(2^6)) (bilinear R = 15 -> test R = 7, 8, 9, 10!)
  2. Polarized cross-rank of (x*y, x^2*y) over GF(8) and GF(16)
  3. Exact bilinear rank of GF(4) model of aligned.altered: (x*u, y*v, x^2*u + (x+y)^2*(u+v), y^2*v + (x+y)^2*(u+v))
"""
import time
from pysat.solvers import Cadical195

def mul_gf(a, b, n, mod):
    r = 0
    for i in range(n):
        if (b >> i) & 1:
            r ^= a << i
    for i in range(2 * n - 2, n - 1, -1):
        if (r >> i) & 1:
            r ^= mod << (i - n)
    return r

def test_polarized_rank(n, mod, R, max_conflicts=200000, label="", target_fn=None, out_bits=None):
    """Find R polarized cross-terms:
      sum_{r=0}^{R-1} (a_r.u + b_r.g)(c_r.u + d_r.g) w_{r,o} == target_o(u, g)  (cross part u_i * g_j only!)
    Notice: the cross part (u_i * g_j) of (a.u + b.g)(c.u + d.g) is:
      a_i * d_j ^ c_i * b_j  (a rank <= 2 matrix in GF(2)^{n x n}!)
    So polarized cross-rank <= R iff the `out_bits` target matrices M_o lie in the span of R matrices of rank <= 2!
    Equivalently: M_o = sum_{r=0}^{R-1} w_{r,o} * (a_r d_r^T + c_r b_r^T) over GF(2).
    """
    t0 = time.monotonic()
    if out_bits is None:
        out_bits = n
    # Build target n x n matrices M[o][i][j]
    M = [[[0] * n for _ in range(n)] for _ in range(out_bits)]
    for i in range(n):
        for j in range(n):
            val = target_fn(1 << i, 1 << j) if target_fn else mul_gf(1 << i, 1 << j, n, mod)
            for o in range(out_bits):
                M[o][i][j] = (val >> o) & 1

    # CNF encoding via Tseitin XORs
    nv = 0
    def new_var():
        nonlocal nv
        nv += 1
        return nv

    clauses = []
    def add_and(x, y):
        z = new_var()
        clauses.append([-z, x])
        clauses.append([-z, y])
        clauses.append([z, -x, -y])
        return z

    def add_xor_eq(lits, rhs):
        # Chain XOR in groups of 3
        cur = list(lits)
        while len(cur) > 3:
            a, b, c = cur.pop(), cur.pop(), cur.pop()
            z = new_var()
            # z == a ^ b ^ c
            for sa in (1, -1):
                for sb in (1, -1):
                    for sc in (1, -1):
                        sz = 1 if (sa * sb * sc == 1) else -1
                        # wait: parity of negatives: for z = a^b^c, forbidden assignments have odd # of true among {a,b,c,z}
                        pass
            # Exact 8 clauses for z == a ^ b ^ c:
            clauses.extend([
                [-z, a, b, c], [-z, a, -b, -c], [-z, -a, b, -c], [-z, -a, -b, c],
                [z, -a, -b, -c], [z, -a, b, c], [z, a, -b, c], [z, a, b, -c],
            ])
            cur.append(z)
        k = len(cur)
        for mask in range(1 << k):
            par = bin(mask).count("1") & 1
            if par != rhs:
                # Forbid this assignment (bit j = 1 means cur[j] is True -> literal is -cur[j])
                clauses.append([-cur[j] if ((mask >> j) & 1) else cur[j] for j in range(k)])

    a = [[new_var() for _ in range(n)] for _ in range(R)]
    b = [[new_var() for _ in range(n)] for _ in range(R)]
    c = [[new_var() for _ in range(n)] for _ in range(R)]
    d = [[new_var() for _ in range(n)] for _ in range(R)]
    w = [[new_var() for _ in range(out_bits)] for _ in range(R)]

    # X[r][i][j] = (a[r][i] & d[r][j]) ^ (c[r][i] & b[r][j])
    X = [[[None] * n for _ in range(n)] for _ in range(R)]
    for r in range(R):
        for i in range(n):
            for j in range(n):
                p1 = add_and(a[r][i], d[r][j])
                p2 = add_and(c[r][i], b[r][j])
                xr = new_var()
                clauses.extend([
                    [-xr, p1, p2], [-xr, -p1, -p2],
                    [xr, -p1, p2], [xr, p1, -p2],
                ])
                X[r][i][j] = xr

    # Target equations: sum_r w[r][o] * X[r][i][j] == M[o][i][j]
    for o in range(out_bits):
        for i in range(n):
            for j in range(n):
                terms = [add_and(w[r][o], X[r][i][j]) for r in range(R)]
                add_xor_eq(terms, M[o][i][j])

    with Cadical195(bootstrap_with=clauses) as s:
        s.conf_budget(max_conflicts)
        res = s.solve_limited()
        dt = time.monotonic() - t0
        status = "SAT" if res is True else ("UNSAT" if res is False else "TIMEOUT")
        print(f"[{label}] R={R:2d}: {status:7s} ({dt:.2f}s, vars={nv}, clauses={len(clauses)})", flush=True)
        if res is True:
            model = set(s.get_model())
            val = lambda v: 1 if v in model else 0
            sol = []
            for r in range(R):
                av = sum(val(a[r][i]) << i for i in range(n))
                bv = sum(val(b[r][i]) << i for i in range(n))
                cv = sum(val(c[r][i]) << i for i in range(n))
                dv = sum(val(d[r][i]) << i for i in range(n))
                wv = sum(val(w[r][o]) << o for o in range(out_bits))
                sol.append((av, bv, cv, dv, wv))
            # Verify all n*n cross pairs!
            for i in range(n):
                for j in range(n):
                    got = 0
                    for av, bv, cv, dv, wv in sol:
                        if (((av >> i) & 1) & ((dv >> j) & 1)) ^ (((cv >> i) & 1) & ((bv >> j) & 1)):
                            got ^= wv
                    exp = target_fn(1 << i, 1 << j) if target_fn else mul_gf(1 << i, 1 << j, n, mod)
                    assert got == exp, (i, j, got, exp)
            print(f"  VERIFIED WITNESS ({label}, R={R}): {sol}", flush=True)
            return sol
    return None

if __name__ == "__main__":
    # 1. GF(2^6) mod 0x43 (x^6 + x + 1): bilinear R=15! Test polarized R = 10, 9, 8!
    for R in (10, 9, 8):
        test_polarized_rank(6, 0x43, R, max_conflicts=150000, label="GF64_mul")

    # 2. GF(8) mod 0x0B (x^3 + x + 1): (x*y, x^2*y)
    sqpair8 = lambda x, y: mul_gf(x, y, 3, 0x0B) | (mul_gf(mul_gf(x, x, 3, 0x0B), y, 3, 0x0B) << 3)
    for R in (7, 6, 5):
        test_polarized_rank(3, 0x0B, R, max_conflicts=100000, label="GF8_sqpair", target_fn=sqpair8, out_bits=6)

    # 3. GF(16) mod 0x13 (x^4 + x + 1): (x*y, x^2*y)
    sqpair16 = lambda x, y: mul_gf(x, y, 4, 0x13) | (mul_gf(mul_gf(x, x, 4, 0x13), y, 4, 0x13) << 4)
    for R in (10, 9, 8):
        test_polarized_rank(4, 0x13, R, max_conflicts=150000, label="GF16_sqpair", target_fn=sqpair16, out_bits=8)

    # 4. GF(4) aligned.altered model: (x*u, y*v, x^2*u + (x+y)^2*(u+v), y^2*v + (x+y)^2*(u+v))
    #    4-bit inputs (x,y) and (u,v) -> 8-bit output! Bilinear separate = 4+4+3 = 11!
    def aligned_gf4(xy, uv):
        x, y = xy & 3, xy >> 2
        u, v = uv & 3, uv >> 2
        m = lambda a, b: mul_gf(a, b, 2, 7)
        xu, yv = m(x, u), m(y, v)
        cr = m(m(x ^ y, x ^ y), u ^ v)
        e0 = m(m(x, x), u) ^ cr
        e1 = m(m(y, y), v) ^ cr
        return xu | (yv << 2) | (e0 << 4) | (e1 << 6)
    for R in (10, 9, 8):
        test_polarized_rank(4, 7, R, max_conflicts=100000, label="GF4_aligned_pol", target_fn=aligned_gf4, out_bits=8)
