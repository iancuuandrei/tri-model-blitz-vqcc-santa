"""Fixed SAT test for general 1-Toffoli controlled transvections X -> X ^ c(k)*(v^T X)*u (v^T u = 0)
on L wires for zero-supported shift k in 0..K!
Uses None/True/False sentinel for constants (never colliding with 1-based SAT var IDs!).
"""
import time
from pysat.solvers import Solver

CONST0 = "C0"
CONST1 = "C1"

def test_transvection_sat(L, K, M, allow_gl2=False, max_conflicts=200000):
    nv = 0
    def new_var():
        nonlocal nv; nv += 1; return nv
    clauses = []
    def add_and(a, b):
        if a == CONST0 or b == CONST0: return CONST0
        if a == CONST1: return b
        if b == CONST1: return a
        z = new_var()
        clauses.append([-z, a]); clauses.append([-z, b]); clauses.append([z, -a, -b])
        return z
    def add_xor2(a, b):
        if a == CONST0: return b
        if b == CONST0: return a
        if a == CONST1:
            if b == CONST1: return CONST0
            z = new_var(); clauses.append([z, b]); clauses.append([-z, -b]); return z
        if b == CONST1:
            z = new_var(); clauses.append([z, a]); clauses.append([-z, -a]); return z
        z = new_var()
        clauses.append([-z, a, b]); clauses.append([-z, -a, -b])
        clauses.append([z, -a, b]); clauses.append([z, a, -b])
        return z
    def add_xor_list(vs):
        cur = CONST0
        for x in vs:
            cur = add_xor2(cur, x)
        return cur

    u = [[new_var() for _ in range(L)] for _ in range(M)]
    v = [[new_var() for _ in range(L)] for _ in range(M)]
    ks = list(range(0 if allow_gl2 else 1, K + 1))
    c = {(g, k): new_var() for g in range(M) for k in ks}

    for g in range(M):
        prods = [add_and(u[g][w], v[g][w]) for w in range(L)]
        dot = add_xor_list(prods)
        assert isinstance(dot, int)
        clauses.append([-dot])

    S = {}
    for k in ks:
        for i in range(L - k):
            for w in range(L):
                S[(k, 0, i, w)] = CONST1 if w == i else CONST0

    for g in range(M):
        for k in ks:
            for i in range(L - k):
                terms = [add_and(v[g][w], S[(k, g, i, w)]) for w in range(L)]
                dv = add_xor_list(terms)
                fire = add_and(c[(g, k)], dv)
                for w in range(L):
                    du = add_and(u[g][w], fire)
                    S[(k, g + 1, i, w)] = add_xor2(S[(k, g, i, w)], du)

    if not allow_gl2:
        for k in ks:
            for i in range(L - k):
                for w in range(L):
                    sw = S[(k, M, i, w)]
                    want = (w == i + k)
                    if sw == CONST0:
                        if want: return "TRIVIAL_UNSAT"
                    elif sw == CONST1:
                        if not want: return "TRIVIAL_UNSAT"
                    else:
                        clauses.append([sw] if want else [-sw])
    else:
        A = [[new_var() for _ in range(L)] for _ in range(L)]
        B = [[new_var() for _ in range(L)] for _ in range(L)]
        for r in range(L):
            for col in range(L):
                val = add_xor_list([add_and(A[r][mid], B[mid][col]) for mid in range(L)])
                clauses.append([val] if r == col else [-val])
        for k in ks:
            for i in range(L - k):
                for w in range(L):
                    sw = S[(k, M, i, w)]
                    aw = A[i + k][w]
                    if sw == CONST0:
                        clauses.append([-aw])
                    elif sw == CONST1:
                        clauses.append([aw])
                    else:
                        clauses.append([-sw, aw]); clauses.append([sw, -aw])

    with Solver(name='cadical153', bootstrap_with=clauses) as s:
        s.conf_budget(max_conflicts)
        res = s.solve_limited()
        if res is None: return "TIMEOUT"
        if not res: return "UNSAT"
        model = set(s.get_model())
        gates = []
        for g in range(M):
            um = sum((1 << w) for w in range(L) if u[g][w] in model)
            vm = sum((1 << w) for w in range(L) if v[g][w] in model)
            cm = sum((1 << k) for k in ks if c[(g, k)] in model)
            gates.append((um, vm, cm))
        A_mat = None
        if allow_gl2:
            A_mat = [sum((1 << w) for w in range(L) if A[r][w] in model) for r in range(L)]
        return ("SAT", gates, A_mat)

for L in (4, 5, 6):
    for allow_gl2 in (False, True):
        for M in range(L - 1, L + 2):
            t0 = time.time()
            r = test_transvection_sat(L, L - 1, M, allow_gl2=allow_gl2, max_conflicts=200000)
            dt = time.time() - t0
            if isinstance(r, tuple):
                print(f"L={L} gl2={allow_gl2} M={M}: SAT ({dt:.2f}s) gates={[(bin(u),bin(v),bin(cm)) for u,v,cm in r[1]]}", flush=True)
                break
            else:
                print(f"L={L} gl2={allow_gl2} M={M}: {r} ({dt:.2f}s)", flush=True)
