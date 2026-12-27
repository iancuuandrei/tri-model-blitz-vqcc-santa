"""Fast targeted CaDiCaL SAT probes for:
  1. 1x2 GF(8) multiplication (z*u, z*v): test R_bil = 9, 10, 11 (vs naive 12)
  2. 1x2 GF(16) multiplication (z*u, z*v): test R_bil = 15, 16, 17 (vs naive 18 -> 11*16=176 vs 198 for GF(2^24)!!)
  3. Optimal R_pol=5 GF(16) polarized multiplier with mc(Qg) <= 3 (vs current 4 -> saves 5 T/pt in xform3_polarized!!)
  4. LNS-SAT on GF(64) inverse: can we beat 17 ANDs (16 or 15!) by replacing subsets of gates or free-prefix?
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


class CNF:
    def __init__(self):
        self.nv = 0
        self.cl = []
    def v(self):
        self.nv += 1
        return self.nv
    def add_and(self, x, y, z):
        self.cl.append([-x, -y, z]); self.cl.append([x, -z]); self.cl.append([y, -z])
    def add_xor(self, lits, rhs=0):
        lits = list(lits)
        if not lits:
            if rhs: self.cl.append([])
            return
        if rhs:
            lits[0] = -lits[0]
        if len(lits) == 1:
            self.cl.append([-lits[0]])
            return
        while len(lits) > 3:
            a, b = lits[0], lits[1]
            t = self.v()
            self.cl.append([-a, -b, -t]); self.cl.append([-a, b, t])
            self.cl.append([a, -b, t]); self.cl.append([a, b, -t])
            lits = [t] + lits[2:]
        if len(lits) == 2:
            a, b = lits
            self.cl.append([-a, b]); self.cl.append([a, -b])
        else:
            a, b, c = lits
            self.cl.append([-a, -b, -c]); self.cl.append([-a, b, c])
            self.cl.append([a, -b, c]); self.cl.append([a, b, -c])


def test_1x2_mul_sat(m, mod, R, conflicts=300000):
    """Test bilinear rank R for (z*u, z*v) in GF(2^m): m x (2m) -> 2m."""
    mul = gf_mul_fn(m, mod)
    c = CNF()
    a = [[c.v() for _ in range(m)] for _ in range(R)]
    b = [[c.v() for _ in range(2 * m)] for _ in range(R)]
    w = [[c.v() for _ in range(2 * m)] for _ in range(R)]
    # Symmetry break: fix first m terms to have distinct nonzero a or just let CaDiCaL run
    for i in range(m):
        for j in range(2 * m):
            if j < m:
                tgt = mul(1 << i, 1 << j)
            else:
                tgt = mul(1 << i, 1 << (j - m)) << m
            p_ij = []
            for r in range(R):
                p = c.v()
                c.add_and(a[r][i], b[r][j], p)
                p_ij.append(p)
            for k in range(2 * m):
                lits = []
                for r in range(R):
                    q = c.v()
                    c.add_and(p_ij[r], w[r][k], q)
                    lits.append(q)
                c.add_xor(lits, (tgt >> k) & 1)
    t0 = time.monotonic()
    with Cadical195(bootstrap_with=c.cl) as s:
        s.conf_budget(conflicts)
        res = s.solve_limited()
        dt = time.monotonic() - t0
        cf = s.accum_stats().get('conflicts', 0)
        if res is True:
            mod_set = set(l for l in s.get_model() if l > 0)
            terms = []
            for r in range(R):
                am = sum((1 << i) for i in range(m) if a[r][i] in mod_set)
                bm = sum((1 << j) for j in range(2 * m) if b[r][j] in mod_set)
                wm = sum((1 << k) for k in range(2 * m) if w[r][k] in mod_set)
                terms.append((am, bm, wm))
            # Exhaustive verify
            for i in range(m):
                for j in range(2 * m):
                    tgt = mul(1 << i, 1 << j) if j < m else (mul(1 << i, 1 << (j - m)) << m)
                    got = 0
                    for am, bm, wm in terms:
                        if ((am >> i) & 1) and ((bm >> j) & 1):
                            got ^= wm
                    assert got == tgt
            return "SAT", dt, cf, terms
        return ("UNSAT" if res is False else "TIMEOUT"), dt, cf, None


def test_pol_gf16_low_qg(max_qg_dim=3, conflicts=500000):
    """Test if there exists ANY R_pol=5 polarized GF(16) multiplier whose Qg(g) has
    alternating-form span dimension <= max_qg_dim (currently 4 in CROSS_GF16_5 -> 20 T/pt)!
    If max_qg_dim == 3 is SAT, xform3_polarized drops from 95*m + 240 to 90*m + 240 (-5 T/pt)!!
    """
    mul = gf_mul_fn(4, 0x13)
    c = CNF()
    R = 5
    a = [[c.v() for _ in range(4)] for _ in range(R)]
    b = [[c.v() for _ in range(4)] for _ in range(R)]
    cc = [[c.v() for _ in range(4)] for _ in range(R)]
    d = [[c.v() for _ in range(4)] for _ in range(R)]
    w = [[c.v() for _ in range(4)] for _ in range(R)]

    # Cross equations: for all i, j in 0..3, XOR_r w[r][k] * (a[r][i]*d[r][j] ^ cc[r][i]*b[r][j]) == mul(1<<i, 1<<j)_k
    for i in range(4):
        for j in range(4):
            tgt = mul(1 << i, 1 << j)
            mij = []
            for r in range(R):
                p1 = c.v(); c.add_and(a[r][i], d[r][j], p1)
                p2 = c.v(); c.add_and(cc[r][i], b[r][j], p2)
                m = c.v(); c.add_xor([m, p1, p2], 0)
                mij.append(m)
            for k in range(4):
                lits = []
                for r in range(R):
                    q = c.v(); c.add_and(mij[r], w[r][k], q)
                    lits.append(q)
                c.add_xor(lits, (tgt >> k) & 1)

    # Qg alternating form for each output bit k in 0..3 and pair (p, q) 0 <= p < q < 4:
    # Qg_alt[k][pq] = XOR_r w[r][k] * (b[r][p]*d[r][q] ^ b[r][q]*d[r][p])
    pairs = [(p, q) for p in range(4) for q in range(p + 1, 4)]
    qg_alt = [[None] * 6 for _ in range(4)]
    for idx, (p, q) in enumerate(pairs):
        bd = []
        for r in range(R):
            t1 = c.v(); c.add_and(b[r][p], d[r][q], t1)
            t2 = c.v(); c.add_and(b[r][q], d[r][p], t2)
            t = c.v(); c.add_xor([t, t1, t2], 0)
            bd.append(t)
        for k in range(4):
            lits = []
            for r in range(R):
                u = c.v(); c.add_and(bd[r], w[r][k], u)
                lits.append(u)
            v = c.v()
            c.add_xor([v] + lits, 0)
            qg_alt[k][idx] = v

    # Enforce dim(span(qg_alt[0..3])) <= max_qg_dim:
    # For max_qg_dim == 3: there exists a NONZERO 4-bit vector alpha in F2^4 such that XOR_k alpha[k]*qg_alt[k][idx] == 0 for all idx=0..5!
    # More generally, there exist max_qg_dim basis vectors B[0..D-1][0..5] and coeffs C[k][s] such that qg_alt[k][idx] = XOR_s C[k][s]*B[s][idx]!
    B = [[c.v() for _ in range(6)] for _ in range(max_qg_dim)]
    C = [[c.v() for _ in range(max_qg_dim)] for _ in range(4)]
    for k in range(4):
        for idx in range(6):
            lits = [qg_alt[k][idx]]
            for s in range(max_qg_dim):
                u = c.v(); c.add_and(C[k][s], B[s][idx], u)
                lits.append(u)
            c.add_xor(lits, 0)

    t0 = time.monotonic()
    with Cadical195(bootstrap_with=c.cl) as s:
        s.conf_budget(conflicts)
        res = s.solve_limited()
        dt = time.monotonic() - t0
        cf = s.accum_stats().get('conflicts', 0)
        if res is True:
            mod_set = set(l for l in s.get_model() if l > 0)
            terms = []
            for r in range(R):
                am = sum((1 << i) for i in range(4) if a[r][i] in mod_set)
                bm = sum((1 << i) for i in range(4) if b[r][i] in mod_set)
                cm = sum((1 << i) for i in range(4) if cc[r][i] in mod_set)
                dm = sum((1 << i) for i in range(4) if d[r][i] in mod_set)
                wm = sum((1 << i) for i in range(4) if w[r][i] in mod_set)
                terms.append((am, bm, cm, dm, wm))
            return "SAT", dt, cf, terms
        return ("UNSAT" if res is False else "TIMEOUT"), dt, cf, None


if __name__ == "__main__":
    print("=== 1. OPTIMAL R_pol=5 GF(16) WITH LOW mc(Qg) <= 3, 2 ===")
    for d in (3, 2):
        st, dt, cf, sol = test_pol_gf16_low_qg(d, conflicts=400000)
        print(f"  GF(16) R_pol=5, mc(Qg)<={d}: {st} ({dt:.2f}s, conf={cf})")
        if sol:
            print(f"    WITNESS: {sol}")

    print("\n=== 2. 1x2 GF(8) MULTIPLICATION (z*u, z*v) R_bil < 12 ===")
    for R in (9, 10, 11):
        st, dt, cf, sol = test_1x2_mul_sat(3, 0x0b, R, conflicts=300000)
        print(f"  1x2 GF(8) R_bil={R}: {st} ({dt:.2f}s, conf={cf})")
        if sol:
            print(f"    WITNESS: {sol}")
            break

    print("\n=== 3. 1x2 GF(16) MULTIPLICATION (z*u, z*v) R_bil < 18 ===")
    for R in (15, 16, 17):
        st, dt, cf, sol = test_1x2_mul_sat(4, 0x13, R, conflicts=200000)
        print(f"  1x2 GF(16) R_bil={R}: {st} ({dt:.2f}s, conf={cf})")
        if sol:
            print(f"    WITNESS: {sol[:5]}... (len={len(sol)})")
            break
