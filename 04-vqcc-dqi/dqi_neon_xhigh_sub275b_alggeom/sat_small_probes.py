"""Fast exact SAT probe for:
  1. GF(16) inverse at R=5 (const=0 and const=1) -> discover exact structure!
  2. GF(8) Wronskian (xy, xy^2) exact polarized cross-rank R_pol (test R=4, 5, 6)!
  3. GF(16) Wronskian (xy, xy^2) exact bilinear rank R_bil (test R=10, 11, 12, 13, 14)!
  4. GF(4) x GF(4) conjugate-swapped Wronskian (ac, bd, ad^2, bc^2) exact R_bil (test R=8..11)!
"""
import time
from pysat.solvers import Cadical195


def gf_mul_fn(n, mod):
    sz = 1 << n
    def mul(a, b):
        r = 0
        while b:
            if b & 1: r ^= a
            b >>= 1; a <<= 1
            if a & sz: a ^= mod
        return r
    return mul


def solve_gf_inv_sat(n, mod, R, allow_const=False, conflicts=500000):
    """Unrestricted general straight-line circuit for GF(2^n) inversion x -> x^{-1} (0->0) in R AND gates."""
    mul = gf_mul_fn(n, mod)
    N = 1 << n
    def finv(x):
        if x == 0: return 0
        r = 1
        p = x
        e = N - 2
        while e:
            if e & 1: r = mul(r, p)
            p = mul(p, p)
            e >>= 1
        return r

    invs = [finv(x) for x in range(N)]
    vcount = [0]
    def new_var():
        vcount[0] += 1
        return vcount[0]
    clauses = []

    def add_xor(lits):
        # XOR(lits) == 0
        # Split into 3-XOR using Tseitin
        if len(lits) == 0:
            return
        if len(lits) == 1:
            clauses.append([-lits[0]])
            return
        while len(lits) > 3:
            a, b = lits[0], lits[1]
            t = new_var()
            # t = a ^ b
            clauses.append([-a, -b, -t])
            clauses.append([-a, b, t])
            clauses.append([a, -b, t])
            clauses.append([a, b, -t])
            lits = [t] + lits[2:]
        if len(lits) == 2:
            a, b = lits
            clauses.append([-a, b])
            clauses.append([a, -b])
        else:
            a, b, c = lits
            clauses.append([-a, -b, -c])
            clauses.append([-a, b, c])
            clauses.append([a, -b, c])
            clauses.append([a, b, -c])

    def add_and(x, y, z):
        # z = x & y
        clauses.append([-x, -y, z])
        clauses.append([x, -z])
        clauses.append([y, -z])

    # Selector variables for gate g = 0..R-1:
    # Left input = cL[g] ^ sum_{s=0}^{n+g-1} a[g][s] * sig[s]
    # Right input = cR[g] ^ sum_{s=0}^{n+g-1} b[g][s] * sig[s]
    a_var = [[new_var() for _ in range(n + g)] for g in range(R)]
    b_var = [[new_var() for _ in range(n + g)] for g in range(R)]
    cL = [new_var() if allow_const else None for _ in range(R)]
    cR = [new_var() if allow_const else None for _ in range(R)]
    out_var = [[new_var() for _ in range(n + R)] for _ in range(n)]
    out_c = [new_var() if allow_const else None for _ in range(n)]

    # Symmetry breaking: force gate g to use at least one previous signal or order a_var?
    # For x=0..N-1:
    for x in range(N):
        # Signals s = 0..n-1 are constants (x>>s & 1)
        sig = [(True, (x >> s) & 1) for s in range(n)]
        for g in range(R):
            # Compute L_val, R_val
            def build_lin(coeffs, cvar):
                parity = 0
                lits = []
                if cvar is not None:
                    lits.append(cvar)
                for s, cv in enumerate(coeffs):
                    is_c, val = sig[s]
                    if is_c:
                        if val == 1:
                            lits.append(cv)
                    else:
                        p = new_var()
                        add_and(cv, val, p)
                        lits.append(p)
                if not lits:
                    return (True, parity)
                res = new_var()
                # res ^ XOR(lits) == parity
                if parity == 0:
                    add_xor([res] + lits)
                else:
                    add_xor([-res] + lits)
                return (False, res)

            Lv = build_lin(a_var[g], cL[g])
            Rv = build_lin(b_var[g], cR[g])
            if Lv[0] and Rv[0]:
                gv = (True, Lv[1] & Rv[1])
            elif Lv[0]:
                gv = Rv if Lv[1] == 1 else (True, 0)
            elif Rv[0]:
                gv = Lv if Rv[1] == 1 else (True, 0)
            else:
                z = new_var()
                add_and(Lv[1], Rv[1], z)
                gv = (False, z)
            sig.append(gv)

        # Output equations
        y = invs[x]
        for bit in range(n):
            target = (y >> bit) & 1
            lits = []
            if out_c[bit] is not None:
                lits.append(out_c[bit])
            for s, cv in enumerate(out_var[bit]):
                is_c, val = sig[s]
                if is_c:
                    if val == 1:
                        lits.append(cv)
                else:
                    p = new_var()
                    add_and(cv, val, p)
                    lits.append(p)
            if not lits:
                if target == 1:
                    clauses.append([])
            else:
                if target == 1:
                    lits[0] = -lits[0]
                add_xor(lits)

    t0 = time.monotonic()
    with Cadical195(bootstrap_with=clauses) as solver:
        solver.conf_budget(conflicts)
        res = solver.solve_limited()
        dt = time.monotonic() - t0
        st = solver.accum_stats()
        if res is True:
            model = set(l for l in solver.get_model() if l > 0)
            gates = []
            for g in range(R):
                am = sum((1 << s) for s, v in enumerate(a_var[g]) if v in model)
                bm = sum((1 << s) for s, v in enumerate(b_var[g]) if v in model)
                cl = 1 if (cL[g] is not None and cL[g] in model) else 0
                cr = 1 if (cR[g] is not None and cR[g] in model) else 0
                gates.append((am, cl, bm, cr))
            outs = []
            for bit in range(n):
                om = sum((1 << s) for s, v in enumerate(out_var[bit]) if v in model)
                oc = 1 if (out_c[bit] is not None and out_c[bit] in model) else 0
                outs.append((om, oc))
            # Verify all 2^n inputs!
            for x in range(N):
                sv = x
                for g, (am, cl, bm, cr) in enumerate(gates):
                    la = ((sv & am).bit_count() & 1) ^ cl
                    rb = ((sv & bm).bit_count() & 1) ^ cr
                    sv |= (la & rb) << (n + g)
                y = 0
                for bit, (om, oc) in enumerate(outs):
                    ob = ((sv & om).bit_count() & 1) ^ oc
                    y |= ob << bit
                assert y == invs[x], f"Verify fail at x={x}: got {y} want {invs[x]}"
            return "SAT", dt, st.get('conflicts', 0), (gates, outs)
        elif res is False:
            return "UNSAT", dt, st.get('conflicts', 0), None
        else:
            return "TIMEOUT", dt, st.get('conflicts', 0), None


def solve_bilinear_tensor_sat(nx, ny, nz, target_fn, R, polarized=False, conflicts=300000):
    """Solve for bilinear (or polarized cross-rank) decomposition of T: F2^nx x F2^ny -> F2^nz in R terms.
    target_fn(i, j) returns nz-bit int for basis pair (1<<i, 1<<j).
    If polarized=False: T(i,j) = XOR_r w[r] * a[r][i] * b[r][j].
    If polarized=True:  T(i,j) = XOR_r w[r] * (a[r][i]*b[r][j] ^ c[r][i]*d[r][j])  [arbitrary rank-2 cross matrix!].
    """
    vcount = [0]
    def new_var():
        vcount[0] += 1
        return vcount[0]
    clauses = []

    def add_xor(lits):
        if not lits: return
        if len(lits) == 1:
            clauses.append([-lits[0]])
            return
        while len(lits) > 3:
            a, b = lits[0], lits[1]
            t = new_var()
            clauses.append([-a, -b, -t]); clauses.append([-a, b, t])
            clauses.append([a, -b, t]); clauses.append([a, b, -t])
            lits = [t] + lits[2:]
        if len(lits) == 2:
            a, b = lits
            clauses.append([-a, b]); clauses.append([a, -b])
        else:
            a, b, c = lits
            clauses.append([-a, -b, -c]); clauses.append([-a, b, c])
            clauses.append([a, -b, c]); clauses.append([a, b, -c])

    def add_and(x, y, z):
        clauses.append([-x, -y, z]); clauses.append([x, -z]); clauses.append([y, -z])

    a = [[new_var() for _ in range(nx)] for _ in range(R)]
    b = [[new_var() for _ in range(ny)] for _ in range(R)]
    if polarized:
        c = [[new_var() for _ in range(nx)] for _ in range(R)]
        d = [[new_var() for _ in range(ny)] for _ in range(R)]
    w = [[new_var() for _ in range(nz)] for _ in range(R)]

    for i in range(nx):
        for j in range(ny):
            tgt = target_fn(i, j)
            mij = []
            for r in range(R):
                p1 = new_var()
                add_and(a[r][i], b[r][j], p1)
                if polarized:
                    p2 = new_var()
                    add_and(c[r][i], d[r][j], p2)
                    m = new_var()
                    add_xor([m, p1, p2])
                    mij.append(m)
                else:
                    mij.append(p1)
            for k in range(nz):
                bit = (tgt >> k) & 1
                lits = []
                for r in range(R):
                    q = new_var()
                    add_and(mij[r], w[r][k], q)
                    lits.append(q)
                if bit == 1:
                    lits[0] = -lits[0]
                add_xor(lits)

    t0 = time.monotonic()
    with Cadical195(bootstrap_with=clauses) as solver:
        solver.conf_budget(conflicts)
        res = solver.solve_limited()
        dt = time.monotonic() - t0
        st = solver.accum_stats()
        if res is True:
            return "SAT", dt, st.get('conflicts', 0)
        elif res is False:
            return "UNSAT", dt, st.get('conflicts', 0)
        return "TIMEOUT", dt, st.get('conflicts', 0)


if __name__ == "__main__":
    print("=== 1. GF(16) INVERSE R=5 (const=0 vs const=1) ===")
    for ac in (False, True):
        status, dt, conf, sol = solve_gf_inv_sat(4, 0x13, 5, allow_const=ac, conflicts=300000)
        print(f"  GF(16) inv R=5 allow_const={ac}: {status} ({dt:.2f}s, conf={conf})")
        if sol:
            gates, outs = sol
            print(f"    gates (am,cL,bm,cR) = {gates}")
            print(f"    outs  (om,oc)       = {outs}")

    print("\n=== 2. GF(8) WRONSKIAN (xy, xy^2) EXACT POLARIZED CROSS-RANK ===")
    mul3 = gf_mul_fn(3, 0x0b)
    def wr3(i, j):
        x, y = 1 << i, 1 << j
        return mul3(x, y) | (mul3(x, mul3(y, y)) << 3)
    for R in (4, 5, 6):
        status, dt, conf = solve_bilinear_tensor_sat(3, 3, 6, wr3, R, polarized=True, conflicts=200000)
        print(f"  GF(8) Wronskian R_pol={R}: {status} ({dt:.2f}s, conf={conf})")
        if status == "SAT":
            break

    print("\n=== 3. GF(4) x GF(4) SWAPPED WRONSKIAN (ac, bd, ad^2, bc^2) EXACT R_bil ===")
    mul2 = gf_mul_fn(2, 0x07)
    def wr4x4(i, j):
        # x = (a, b), y = (c, d)
        a, b = (1 << i) & 3, ((1 << i) >> 2) & 3
        c, d = (1 << j) & 3, ((1 << j) >> 2) & 3
        o0 = mul2(a, c)
        o1 = mul2(b, d)
        o2 = mul2(a, mul2(d, d))
        o3 = mul2(b, mul2(c, c))
        return o0 | (o1 << 2) | (o2 << 4) | (o3 << 6)
    for R in (8, 9, 10, 11, 12):
        status, dt, conf = solve_bilinear_tensor_sat(4, 4, 8, wr4x4, R, polarized=False, conflicts=150000)
        print(f"  GF(4)xGF(4) swapped Wronskian R_bil={R}: {status} ({dt:.2f}s, conf={conf})")
        if status == "SAT":
            break

    print("\n=== 4. GF(16) WRONSKIAN (xy, xy^2) EXACT R_bil ===")
    mul4 = gf_mul_fn(4, 0x13)
    def wr4(i, j):
        x, y = 1 << i, 1 << j
        return mul4(x, y) | (mul4(x, mul4(y, y)) << 4)
    for R in (10, 11, 12, 13):
        status, dt, conf = solve_bilinear_tensor_sat(4, 4, 8, wr4, R, polarized=False, conflicts=150000)
        print(f"  GF(16) Wronskian R_bil={R}: {status} ({dt:.2f}s, conf={conf})")
        if status == "SAT":
            break
