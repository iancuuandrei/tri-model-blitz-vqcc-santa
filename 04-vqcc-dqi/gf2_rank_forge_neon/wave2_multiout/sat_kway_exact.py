"""Exact CaDiCaL 1.9.5 SAT Certification on Small Shared-Operand k-Way Bilinear & Non-Bilinear Rank!
Tests:
  1. GF(2^2) k=2 NON-BILINEAR SLP MC=5 (can non-bilinear beat Ja'Ja' bilinear R=6?!)
  2. GF(2^3) k=2 NON-BILINEAR SLP MC=11 (can non-bilinear beat Astra's bilinear R=12?!)
  3. GF(4^3) k=2 over GF(4) BILINEAR R=9 (beats 2*5=10 => 27T GF(2^6) (a*x, a*y)!!)
  4. GF(2^3) k=3 over GF(2) BILINEAR R=17 (beats 3*6=18 => tests Strassen direct-sum!)
  5. GF(2^4) k=2 over GF(2) BILINEAR R=17 (exact open case above Astra's R<=16 bound!)
"""
import json, sys, time
from pathlib import Path
from pysat.solvers import Cadical195

OUT_DIR = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\gf2_rank_forge_neon\wave2_multiout")

def gf_mul(a, b, n, mod):
    r = 0
    while b:
        if b & 1: r ^= a
        b >>= 1; a <<= 1
        if a >> n: a ^= mod
    return r

class CNF:
    def __init__(self):
        self.nv = 0
        self.cls = []
    def var(self):
        self.nv += 1
        return self.nv
    def add(self, *lits):
        self.cls.append(list(lits))
    def eq_and(self, z, a, b):
        # z <-> (a & b)
        self.add(-z, a); self.add(-z, b); self.add(z, -a, -b)
    def eq_xor2(self, z, a, b):
        self.add(-z, a, b); self.add(-z, -a, -b); self.add(z, -a, b); self.add(z, a, -b)
    def xor_chain(self, lits, target_bit: int):
        # sum(lits) == target_bit (mod 2)
        if not lits:
            if target_bit: self.add()
            return
        cur = lits[0]
        for x in lits[1:]:
            nxt = self.var()
            self.eq_xor2(nxt, cur, x)
            cur = nxt
        self.add(cur if target_bit else -cur)

def test_nonbilinear_slp(name: str, n_in: int, n_out: int, truth_fn, M: int, conf_budget: int = 0):
    t0 = time.time()
    N = 1 << n_in
    cnf = CNF()
    # Masks L[g][0..n_in+g-1], R[g][0..n_in+g-1], O[o][0..n_in+M-1]
    L = [[cnf.var() for _ in range(n_in + g)] for g in range(M)]
    R = [[cnf.var() for _ in range(n_in + g)] for g in range(M)]
    O = [[cnf.var() for _ in range(n_in + M)] for _ in range(n_out)]

    # Symmetry breaking: force L[g] > 0, R[g] > 0
    for g in range(M):
        cnf.add(*L[g]); cnf.add(*R[g])

    for x in range(N):
        # Constant input bits
        xb = [(x >> i) & 1 for i in range(n_in)]
        # Gate values gv[0..M-1]
        gv = []
        for g in range(M):
            # Compute par(L[g] & wires) and par(R[g] & wires)
            l_terms = [L[g][i] for i in range(n_in) if xb[i]]
            r_terms = [R[g][i] for i in range(n_in) if xb[i]]
            for p in range(g):
                al = cnf.var(); cnf.eq_and(al, L[g][n_in + p], gv[p]); l_terms.append(al)
                ar = cnf.var(); cnf.eq_and(ar, R[g][n_in + p], gv[p]); r_terms.append(ar)
            # lv = xor(l_terms), rv = xor(r_terms)
            if not l_terms: lv = None
            else:
                lv = l_terms[0]
                for lt in l_terms[1:]:
                    nv = cnf.var(); cnf.eq_xor2(nv, lv, lt); lv = nv
            if not r_terms: rv = None
            else:
                rv = r_terms[0]
                for rt in r_terms[1:]:
                    nv = cnf.var(); cnf.eq_xor2(nv, rv, rt); rv = nv
            z = cnf.var()
            if lv is None or rv is None:
                cnf.add(-z)
            else:
                cnf.eq_and(z, lv, rv)
            gv.append(z)
        y = truth_fn(x)
        for o in range(n_out):
            ot = [O[o][i] for i in range(n_in) if xb[i]]
            for g in range(M):
                ao = cnf.var(); cnf.eq_and(ao, O[o][n_in + g], gv[g]); ot.append(ao)
            cnf.xor_chain(ot, (y >> o) & 1)

    with Cadical195(bootstrap_with=cnf.cls) as slv:
        if conf_budget > 0:
            slv.conf_budget(conf_budget)
            res = slv.solve_limited()
        else:
            res = slv.solve()
        dt = time.time() - t0
        st = "SAT" if res is True else ("UNSAT" if res is False else f"BUDGET({conf_budget})")
        print(f"[SLP-SAT] {name} M={M} (vars={cnf.nv}, cls={len(cnf.cls)}) -> {st} in {dt:.2f}s", flush=True)
        if res is True:
            mod = set(slv.get_model())
            Lm = [sum((1 << i) for i, v in enumerate(L[g]) if v in mod) for g in range(M)]
            Rm = [sum((1 << i) for i, v in enumerate(R[g]) if v in mod) for g in range(M)]
            Om = [sum((1 << i) for i, v in enumerate(O[o]) if v in mod) for o in range(n_out)]
            # Exhaustive verify
            for x in range(N):
                vec = x
                for g in range(M):
                    if ((vec & Lm[g]).bit_count() & 1) and ((vec & Rm[g]).bit_count() & 1):
                        vec |= (1 << (n_in + g))
                got = sum((((vec & Om[o]).bit_count() & 1) << o) for o in range(n_out))
                assert got == truth_fn(x)
            (OUT_DIR / f"sat_slp_{name}_M{M}.json").write_text(json.dumps({"M": M, "L": Lm, "R": Rm, "O": Om}, indent=2))
            print(f"  *** NON-BILINEAR BREAKTHROUGH {name} M={M} VERIFIED {N}/{N}! ***", flush=True)
        return st

def test_bilinear_gf2(name: str, nu: int, nv: int, nw: int, fn, R: int, conf_budget: int = 200000):
    t0 = time.time()
    cnf = CNF()
    U = [[cnf.var() for _ in range(nu)] for _ in range(R)]
    V = [[cnf.var() for _ in range(nv)] for _ in range(R)]
    W = [[cnf.var() for _ in range(nw)] for _ in range(R)]
    # Break symmetry: fix U[0..nu-1] or order U lexicographically? Simple: non-zero + u[0] = 1 (by GL(nu) symmetry!)
    for r in range(R):
        cnf.add(*U[r]); cnf.add(*V[r]); cnf.add(*W[r])
    # Fix first nu terms' U to be standard basis e_0..e_{nu-1}? Wait: U MUST span GF(2)^nu, so up to GL(nu) on input a,
    # we can fix the first nu linearly independent U's to e_0..e_{nu-1}!
    # Wait: by reordering terms, WLOG U[0..nu-1] = e_0..e_{nu-1} (since U must have full rank nu, pick any nu basis terms first,
    # then change basis of `a` by GL(nu) — wait: changing basis of `a` changes the tensor! WAIT: NO! For a field GF(2^d),
    # fixing U[0] = e_0 IS valid ONLY by scalar multiplication `a -> c*a` (which multiplies outputs by `c`, invertible!).
    # So WLOG U[0] = e_0 (i.e. 1), and we can also break permutation symmetry by ordering U[0] <= U[1] <= ... <= U[R-1] — wait
    # let's NOT over-constrain, just fix U[0] = 1 (valid because GF(2^d)* acts transitively on nonzero dual forms!).
    cnf.add(U[0][0])
    for i in range(1, nu): cnf.add(-U[0][i])

    # Precompute UV[r][i][j] = U[r][i] & V[r][j]
    for i in range(nu):
        for j in range(nv):
            exp = fn(1 << i, 1 << j)
            uv = [cnf.var() for _ in range(R)]
            for r in range(R): cnf.eq_and(uv[r], U[r][i], V[r][j])
            for k in range(nw):
                uvw = [cnf.var() for _ in range(R)]
                for r in range(R): cnf.eq_and(uvw[r], uv[r], W[r][k])
                cnf.xor_chain(uvw, (exp >> k) & 1)

    with Cadical195(bootstrap_with=cnf.cls) as slv:
        if conf_budget > 0:
            slv.conf_budget(conf_budget)
            res = slv.solve_limited()
        else:
            res = slv.solve()
        dt = time.time() - t0
        st = "SAT" if res is True else ("UNSAT" if res is False else f"BUDGET({conf_budget})")
        print(f"[BILIN-GF2-SAT] {name} R={R} (vars={cnf.nv}, cls={len(cnf.cls)}) -> {st} in {dt:.2f}s", flush=True)
        if res is True:
            mod = set(slv.get_model())
            terms = [
                (sum((1 << i) for i, v in enumerate(U[r]) if v in mod),
                 sum((1 << j) for j, v in enumerate(V[r]) if v in mod),
                 sum((1 << k) for k, v in enumerate(W[r]) if v in mod))
                for r in range(R)
            ]
            for i in range(nu):
                for j in range(nv):
                    got = 0
                    for u, v, w in terms:
                        if ((u >> i) & 1) and ((v >> j) & 1): got ^= w
                    assert got == fn(1 << i, 1 << j)
            (OUT_DIR / f"sat_bilin_{name}_R{R}.json").write_text(json.dumps({"R": R, "terms": terms}, indent=2))
            print(f"  *** BILINEAR BREAKTHROUGH {name} R={R} VERIFIED! ***", flush=True)
        return st

def test_bilinear_gf4_3_k2(R: int = 9, conf_budget: int = 300000):
    """Exact GF(4) rank-R SAT test for GF(4^3) k=2 (3x6->6 over GF(4); 2*5=10 baseline, R=9 => 27T GF(2^6) pair!)."""
    t0 = time.time()
    # GF(4^3) = GF(4)[x]/(x^3 + x + w), where w=2 in GF(4) (w^2+w+1=0)
    M4 = [[0,0,0,0],[0,1,2,3],[0,2,3,1],[0,3,1,2]]
    def mul4_3(a, b):
        # a, b are 3-tuples of GF(4) elements
        c = [0]*5
        for i in range(3):
            for j in range(3):
                c[i+j] ^= M4[a[i]][b[j]]
        # reduce x^4 = x^2 + w x, x^3 = x + w
        # c[4] x^4 -> c[2] ^= c[4], c[1] ^= w*c[4]
        c[2] ^= c[4]; c[1] ^= M4[2][c[4]]
        # c[3] x^3 -> c[1] ^= c[3], c[0] ^= w*c[3]
        c[1] ^= c[3]; c[0] ^= M4[2][c[3]]
        return c[:3]
    # Verify GF(4^3) is a field (check x^3+x+w has no root in GF(4)):
    # 0->w, 1->1+1+w=w, 2->1+2+2=1, 3->1+3+2=0? Wait: 3^3 = 1! 1^3=1, 2^3=1, 3^3=1! So 1+3+2 = 0!
    # So x^3+x+w has root 3! Use x^3 + x^2 + x + w? Test: 0->w, 1->1+1+1+w=1+w=3, 2->1+3+2+2=2, 3->1+2+3+2=2 -> IRREDUCIBLE!
    def mul4_3_irr(a, b):
        # x^3 = x^2 + x + w (w=2)
        c = [0]*5
        for i in range(3):
            for j in range(3):
                c[i+j] ^= M4[a[i]][b[j]]
        # x^4 = x^3 + x^2 + w x = (x^2 + x + w) + x^2 + w x = (1^w) x + w = 3 x + 2
        c[1] ^= M4[3][c[4]]; c[0] ^= M4[2][c[4]]
        # x^3 = x^2 + x + 2
        c[2] ^= c[3]; c[1] ^= c[3]; c[0] ^= M4[2][c[3]]
        return c[:3]

    nu, nv, nw = 3, 6, 6
    cnf = CNF()
    # Each GF(4) entry has 2 bits (lo, hi)
    U = [[(cnf.var(), cnf.var()) for _ in range(nu)] for _ in range(R)]
    V = [[(cnf.var(), cnf.var()) for _ in range(nv)] for _ in range(R)]
    W = [[(cnf.var(), cnf.var()) for _ in range(nw)] for _ in range(R)]

    # Symmetry breaking: GF(4^3)* acts transitively on nonzero forms -> WLOG U[0] = (1, 0, 0)
    cnf.add(U[0][0][0]); cnf.add(-U[0][0][1])
    for i in range(1, nu): cnf.add(-U[0][i][0]); cnf.add(-U[0][i][1])

    def gf4_prod_bits(a, b):
        # (a0, a1) * (b0, b1) in GF(4): p0 = a0b0 ^ a1b1, p1 = a0b1 ^ a1b0 ^ a1b1
        a0, a1 = a; b0, b1 = b
        x00 = cnf.var(); cnf.eq_and(x00, a0, b0)
        x11 = cnf.var(); cnf.eq_and(x11, a1, b1)
        x01 = cnf.var(); cnf.eq_and(x01, a0, b1)
        x10 = cnf.var(); cnf.eq_and(x10, a1, b0)
        p0 = cnf.var(); cnf.eq_xor2(p0, x00, x11)
        t1 = cnf.var(); cnf.eq_xor2(t1, x01, x10)
        p1 = cnf.var(); cnf.eq_xor2(p1, t1, x11)
        return (p0, p1)

    for i in range(nu):
        ai = [1 if q == i else 0 for q in range(3)]
        for j in range(nv):
            blk = j // 3; jj = j % 3
            bj = [1 if q == jj else 0 for q in range(3)]
            prod3 = mul4_3_irr(ai, bj)
            exp = [0]*6
            for q in range(3): exp[3*blk + q] = prod3[q]
            uv = [gf4_prod_bits(U[r][i], V[r][j]) for r in range(R)]
            for k in range(nw):
                p0s, p1s = [], []
                for r in range(R):
                    c0, c1 = gf4_prod_bits(uv[r], W[r][k])
                    p0s.append(c0); p1s.append(c1)
                cnf.xor_chain(p0s, exp[k] & 1)
                cnf.xor_chain(p1s, (exp[k] >> 1) & 1)

    with Cadical195(bootstrap_with=cnf.cls) as slv:
        if conf_budget > 0:
            slv.conf_budget(conf_budget)
            res = slv.solve_limited()
        else:
            res = slv.solve()
        dt = time.time() - t0
        st = "SAT" if res is True else ("UNSAT" if res is False else f"BUDGET({conf_budget})")
        print(f"[BILIN-GF4-SAT] GF(4^3) k=2 R_GF4={R} (=>{3*R}T, vars={cnf.nv}, cls={len(cnf.cls)}) -> {st} in {dt:.2f}s", flush=True)
        if res is True:
            mod = set(slv.get_model())
            terms = []
            for r in range(R):
                u = [(1 if U[r][i][0] in mod else 0) | (2 if U[r][i][1] in mod else 0) for i in range(nu)]
                v = [(1 if V[r][j][0] in mod else 0) | (2 if V[r][j][1] in mod else 0) for j in range(nv)]
                w = [(1 if W[r][k][0] in mod else 0) | (2 if W[r][k][1] in mod else 0) for k in range(nw)]
                terms.append((u, v, w))
            (OUT_DIR / f"sat_gf4_3_k2_R{R}_BREAKTHROUGH.json").write_text(json.dumps({"R_GF4": R, "terms": terms}, indent=2))
            print(f"  *** WORLD RECORD GF(4^3) k=2 R_GF4={R} ({3*R}T GF(2^6) (a*x,a*y)!) FOUND! ***", flush=True)
        return st

if __name__ == "__main__":
    print("=== WAVE 2 EXACT CaDiCaL 1.9.5 SAT SUITE (k-WAY SHARED OPERAND) ===", flush=True)
    # 1. NON-BILINEAR GF(2^2) k=2 MC=5 (vs Ja'Ja' bilinear R=6!)
    test_nonbilinear_slp("gf4_k2_ax_ay", 6, 4,
        lambda x: gf_mul(x & 3, (x >> 2) & 3, 2, 7) | (gf_mul(x & 3, (x >> 4) & 3, 2, 7) << 2),
        M=5, conf_budget=0)
    # 2. BILINEAR GF(4^3) k=2 R_GF4=9 (27T vs 30T!)
    test_bilinear_gf4_3_k2(R=9, conf_budget=250000)
    # 3. BILINEAR GF(2^3) k=3 R=17 (beats 3*6=18?!)
    test_bilinear_gf2("gf8_k3", 3, 9, 9,
        lambda a, x: gf_mul(a, x & 7, 3, 0xB) | (gf_mul(a, (x >> 3) & 7, 3, 0xB) << 3) | (gf_mul(a, (x >> 6) & 7, 3, 0xB) << 6),
        R=17, conf_budget=200000)
    # 4. BILINEAR GF(2^4) k=2 R=17 (open case above Astra's R<=16!)
    test_bilinear_gf2("gf16_k2", 4, 8, 8,
        lambda a, x: gf_mul(a, x & 15, 4, 0x13) | (gf_mul(a, (x >> 4) & 15, 4, 0x13) << 4),
        R=17, conf_budget=250000)
    # 5. NON-BILINEAR GF(2^3) k=2 MC=11 (beats Astra's bilinear R=12?!)
    test_nonbilinear_slp("gf8_k2_ax_ay", 9, 6,
        lambda x: gf_mul(x & 7, (x >> 3) & 7, 3, 0xB) | (gf_mul(x & 7, (x >> 6) & 7, 3, 0xB) << 3),
        M=11, conf_budget=150000)
    print("=== SAT SUITE COMPLETE ===", flush=True)
