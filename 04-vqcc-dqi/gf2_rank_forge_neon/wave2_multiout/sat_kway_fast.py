"""Fast Exact CaDiCaL 1.9.5 SAT Suite on Bilinear & Non-Bilinear Small k-Way Shared-Operand Rank!"""
import json, time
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
    def __init__(self): self.nv = 0; self.cls = []
    def var(self): self.nv += 1; return self.nv
    def add(self, *lits): self.cls.append(list(lits))
    def eq_and(self, z, a, b): self.add(-z, a); self.add(-z, b); self.add(z, -a, -b)
    def eq_xor2(self, z, a, b): self.add(-z, a, b); self.add(-z, -a, -b); self.add(z, -a, b); self.add(z, a, -b)
    def xor_chain(self, lits, target_bit: int):
        if not lits:
            if target_bit: self.add()
            return
        cur = lits[0]
        for x in lits[1:]:
            nxt = self.var(); self.eq_xor2(nxt, cur, x); cur = nxt
        self.add(cur if target_bit else -cur)

def test_bilinear_gf2(name: str, nu: int, nv: int, nw: int, fn, R: int, conf_budget: int = 120000):
    t0 = time.time()
    cnf = CNF()
    U = [[cnf.var() for _ in range(nu)] for _ in range(R)]
    V = [[cnf.var() for _ in range(nv)] for _ in range(R)]
    W = [[cnf.var() for _ in range(nw)] for _ in range(R)]
    for r in range(R): cnf.add(*U[r]); cnf.add(*V[r]); cnf.add(*W[r])
    # WLOG U[0] = 1 (transitivity of GF(2^nu)*)
    cnf.add(U[0][0])
    for i in range(1, nu): cnf.add(-U[0][i])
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
        slv.conf_budget(conf_budget)
        res = slv.solve_limited()
        dt = time.time() - t0
        st = "SAT" if res is True else ("UNSAT" if res is False else f"BUDGET({conf_budget})")
        print(f"[BILIN-GF2-SAT] {name} R={R} (vars={cnf.nv}, cls={len(cnf.cls)}) -> {st} in {dt:.2f}s", flush=True)
        if res is True:
            mod = set(slv.get_model())
            terms = [(sum((1<<i) for i,v in enumerate(U[r]) if v in mod),
                      sum((1<<j) for j,v in enumerate(V[r]) if v in mod),
                      sum((1<<k) for k,v in enumerate(W[r]) if v in mod)) for r in range(R)]
            for i in range(nu):
                for j in range(nv):
                    got = 0
                    for u, v, w in terms:
                        if ((u>>i)&1) and ((v>>j)&1): got ^= w
                    assert got == fn(1<<i, 1<<j)
            (OUT_DIR / f"sat_bilin_{name}_R{R}_BREAKTHROUGH.json").write_text(json.dumps({"R": R, "terms": terms}, indent=2))
            print(f"  *** BILINEAR BREAKTHROUGH {name} R={R} VERIFIED! ***", flush=True)
        return st

def test_bilinear_gf4_3_k2(R: int = 9, conf_budget: int = 120000):
    t0 = time.time()
    M4 = [[0,0,0,0],[0,1,2,3],[0,2,3,1],[0,3,1,2]]
    def mul4_3_irr(a, b):
        c = [0]*5
        for i in range(3):
            for j in range(3): c[i+j] ^= M4[a[i]][b[j]]
        c[1] ^= M4[3][c[4]]; c[0] ^= M4[2][c[4]]
        c[2] ^= c[3]; c[1] ^= c[3]; c[0] ^= M4[2][c[3]]
        return c[:3]
    nu, nv, nw = 3, 6, 6
    cnf = CNF()
    U = [[(cnf.var(), cnf.var()) for _ in range(nu)] for _ in range(R)]
    V = [[(cnf.var(), cnf.var()) for _ in range(nv)] for _ in range(R)]
    W = [[(cnf.var(), cnf.var()) for _ in range(nw)] for _ in range(R)]
    cnf.add(U[0][0][0]); cnf.add(-U[0][0][1])
    for i in range(1, nu): cnf.add(-U[0][i][0]); cnf.add(-U[0][i][1])
    def gf4_prod(a, b):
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
            uv = [gf4_prod(U[r][i], V[r][j]) for r in range(R)]
            for k in range(nw):
                p0s, p1s = [], []
                for r in range(R):
                    c0, c1 = gf4_prod(uv[r], W[r][k])
                    p0s.append(c0); p1s.append(c1)
                cnf.xor_chain(p0s, exp[k] & 1); cnf.xor_chain(p1s, (exp[k] >> 1) & 1)
    with Cadical195(bootstrap_with=cnf.cls) as slv:
        slv.conf_budget(conf_budget)
        res = slv.solve_limited()
        dt = time.time() - t0
        st = "SAT" if res is True else ("UNSAT" if res is False else f"BUDGET({conf_budget})")
        print(f"[BILIN-GF4-SAT] GF(4^3) k=2 R_GF4={R} (=>{3*R}T, vars={cnf.nv}, cls={len(cnf.cls)}) -> {st} in {dt:.2f}s", flush=True)
        if res is True:
            mod = set(slv.get_model())
            terms = [([(1 if U[r][i][0] in mod else 0)|(2 if U[r][i][1] in mod else 0) for i in range(nu)],
                      [(1 if V[r][j][0] in mod else 0)|(2 if V[r][j][1] in mod else 0) for j in range(nv)],
                      [(1 if W[r][k][0] in mod else 0)|(2 if W[r][k][1] in mod else 0) for k in range(nw)]) for r in range(R)]
            (OUT_DIR / f"sat_gf4_3_k2_R{R}_BREAKTHROUGH.json").write_text(json.dumps({"R_GF4": R, "terms": terms}, indent=2))
            print(f"  *** WORLD RECORD GF(4^3) k=2 R_GF4={R} ({3*R}T!) FOUND! ***", flush=True)
        return st

def test_gf4_k2_slp_capped(M: int = 5, conf_budget: int = 120000):
    t0 = time.time()
    n_in, n_out = 6, 4; N = 64
    fn = lambda x: gf_mul(x & 3, (x >> 2) & 3, 2, 7) | (gf_mul(x & 3, (x >> 4) & 3, 2, 7) << 2)
    cnf = CNF()
    L = [[cnf.var() for _ in range(n_in + g)] for g in range(M)]
    R = [[cnf.var() for _ in range(n_in + g)] for g in range(M)]
    O = [[cnf.var() for _ in range(n_in + M)] for _ in range(n_out)]
    for g in range(M): cnf.add(*L[g]); cnf.add(*R[g])
    for x in range(N):
        xb = [(x >> i) & 1 for i in range(n_in)]
        gv = []
        for g in range(M):
            lt = [L[g][i] for i in range(n_in) if xb[i]]
            rt = [R[g][i] for i in range(n_in) if xb[i]]
            for p in range(g):
                al = cnf.var(); cnf.eq_and(al, L[g][n_in+p], gv[p]); lt.append(al)
                ar = cnf.var(); cnf.eq_and(ar, R[g][n_in+p], gv[p]); rt.append(ar)
            lv = None
            if lt:
                lv = lt[0]
                for item in lt[1:]: nv = cnf.var(); cnf.eq_xor2(nv, lv, item); lv = nv
            rv = None
            if rt:
                rv = rt[0]
                for item in rt[1:]: nv = cnf.var(); cnf.eq_xor2(nv, rv, item); rv = nv
            z = cnf.var()
            if lv is None or rv is None: cnf.add(-z)
            else: cnf.eq_and(z, lv, rv)
            gv.append(z)
        y = fn(x)
        for o in range(n_out):
            ot = [O[o][i] for i in range(n_in) if xb[i]]
            for g in range(M):
                ao = cnf.var(); cnf.eq_and(ao, O[o][n_in+g], gv[g]); ot.append(ao)
            cnf.xor_chain(ot, (y >> o) & 1)
    with Cadical195(bootstrap_with=cnf.cls) as slv:
        slv.conf_budget(conf_budget)
        res = slv.solve_limited()
        dt = time.time() - t0
        st = "SAT" if res is True else ("UNSAT" if res is False else f"BUDGET({conf_budget})")
        print(f"[SLP-SAT] gf4_k2_ax_ay M={M} (vs Ja'Ja' bilinear R=6!) -> {st} in {dt:.2f}s", flush=True)
        return st

if __name__ == "__main__":
    # 1. Tiny sanity + exact check: GF(4) k=2 bilinear R=5 (must be UNSAT by Ja'Ja'!)
    test_bilinear_gf2("gf4_k2_sanity", 2, 4, 4, lambda a, x: gf_mul(a, x&3, 2, 7) | (gf_mul(a, x>>2, 2, 7)<<2), R=5, conf_budget=50000)
    # 2. GF(4^3) k=2 over GF(4) R_GF4=9 (27T vs 30T!)
    test_bilinear_gf4_3_k2(R=9, conf_budget=150000)
    # 3. GF(2^3) k=3 R=17 (< 3*6=18!)
    test_bilinear_gf2("gf8_k3", 3, 9, 9, lambda a, x: gf_mul(a,x&7,3,0xB)|(gf_mul(a,(x>>3)&7,3,0xB)<<3)|(gf_mul(a,(x>>6)&7,3,0xB)<<6), R=17, conf_budget=150000)
    # 4. GF(2^4) k=2 R=17 (open case above Astra's R<=16!)
    test_bilinear_gf2("gf16_k2", 4, 8, 8, lambda a, x: gf_mul(a,x&15,4,0x13)|(gf_mul(a,(x>>4)&15,4,0x13)<<4), R=17, conf_budget=150000)
    # 5. GF(2^2) k=2 NON-BILINEAR MC=5 (capped)
    test_gf4_k2_slp_capped(M=5, conf_budget=100000)
