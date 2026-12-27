"""Test TWO breakthroughs for NORM zero-supported shift:
1. Ancilla-assisted CSWAP shift (W = L + A wires, output on any L wires, A wires end at 0).
2. GENERAL 1-Toffoli controlled transvections X -> X ^ c(k)*(v^T X)*u (with v^T u = 0 mod 2) on L wires!
   Note: ANY controlled transvection costs EXACTLY 1 Toffoli (conjugate CCX(c, a, b) by CNOTs)!
   Wait: check if 1-Toffoli controlled transvections beat the CSWAP floor (L=4->3?, L=6->6?, L=11->14?)!
"""
import time
from pysat.solvers import Solver

def test_ancilla_cswap(L, K, A, M, max_conflicts=100000):
    W = L + A
    pairs = [(a, b) for a in range(W) for b in range(a + 1, W)]
    P = len(pairs)
    nv = 0
    def new_var():
        nonlocal nv; nv += 1; return nv
    p_var = [[new_var() for _ in range(P)] for _ in range(M)]
    ks = list(range(K + 1))
    c_var = [[new_var() for _ in range(K + 1)] for _ in range(M)]
    edge_idx = {}
    for e, (a, b) in enumerate(pairs):
        edge_idx[(a, b)] = e; edge_idx[(b, a)] = e
    mv = {(g, k, e): new_var() for g in range(M) for k in ks for e in range(P)}
    pos = {(k, t, i, w): new_var() for k in ks for t in range(M + 1) for i in range(L - k) for w in range(W)}
    # Output placement: logical position lg in 0..L-1 maps to distinct physical wire pi[lg] in 0..W-1
    pi = [[new_var() for _ in range(W)] for _ in range(L)]
    clauses = []
    for g in range(M):
        clauses.append(p_var[g])
        for e1 in range(P):
            for e2 in range(e1 + 1, P):
                clauses.append([-p_var[g][e1], -p_var[g][e2]])
        if g > 0:
            for e in range(P):
                clauses.append([-p_var[g - 1][e], -p_var[g][e]])
    for g in range(M):
        for k in ks:
            for e in range(P):
                m = mv[(g, k, e)]
                clauses.append([-m, p_var[g][e]])
                clauses.append([-m, c_var[g][k]])
                clauses.append([m, -p_var[g][e], -c_var[g][k]])
    for k in ks:
        for i in range(L - k):
            for w in range(W):
                clauses.append([pos[(k, 0, i, w)]] if w == i else [-pos[(k, 0, i, w)]])
    for lg in range(L):
        clauses.append(pi[lg])
        for w1 in range(W):
            for w2 in range(w1 + 1, W):
                clauses.append([-pi[lg][w1], -pi[lg][w2]])
    for w in range(W):
        for l1 in range(L):
            for l2 in range(l1 + 1, L):
                clauses.append([-pi[l1][w], -pi[l2][w]])
    for k in ks:
        for i in range(L - k):
            for w in range(W):
                clauses.append([-pos[(k, M, i, w)], pi[i + k][w]])
                clauses.append([pos[(k, M, i, w)], -pi[i + k][w]])
    for g in range(M):
        for k in ks:
            touch = [new_var() for _ in range(W)]
            for w in range(W):
                inc = [mv[(g, k, edge_idx[(w, u)])] for u in range(W) if u != w]
                clauses.append([-touch[w]] + inc)
                for m in inc:
                    clauses.append([touch[w], -m])
            for i in range(L - k):
                for w in range(W):
                    pw = pos[(k, g, i, w)]
                    clauses.append([-pw, touch[w], pos[(k, g + 1, i, w)]])
                    clauses.append([pw, touch[w], -pos[(k, g + 1, i, w)]])
                    for u in range(W):
                        if u == w: continue
                        m = mv[(g, k, edge_idx[(w, u)])]
                        clauses.append([-pw, -m, pos[(k, g + 1, i, u)]])
                        clauses.append([pw, -m, -pos[(k, g + 1, i, u)]])
    with Solver(name='cadical153', bootstrap_with=clauses) as s:
        s.conf_budget(max_conflicts)
        res = s.solve_limited()
        if res is None: return "TIMEOUT"
        if not res: return "UNSAT"
        model = set(s.get_model())
        seq = []
        for g in range(M):
            for e in range(P):
                if p_var[g][e] in model:
                    a, b = pairs[e]
                    truth = sum((1 << k) for k in ks if c_var[g][k] in model)
                    seq.append((a, b, truth))
                    break
        perm_out = [next(w for w in range(W) if pi[lg][w] in model) for lg in range(L)]
        return ("SAT", seq, perm_out)

print("=== TEST 1: Ancilla-assisted CSWAP ===")
for L, A, M in [(4, 1, 3), (4, 2, 3), (5, 1, 4), (5, 2, 4)]:
    t0 = time.time()
    r = test_ancilla_cswap(L, L - 1, A, M, max_conflicts=150000)
    print(f"L={L} A={A} M={M}: {r} ({time.time()-t0:.2f}s)", flush=True)

# === TEST 2: General 1-Toffoli controlled transvections over GF(2)^L! ===
# For each gate g in 0..M-1:
#   Fixed vectors u_g, v_g in GF(2)^L with dot(u_g, v_g) == 0 (mod 2),
#   and k-dependent firing bit c_{g,k} in {0, 1}.
#   Wait: we can also allow a FINAL fixed invertible linear map A_fin in GL(L, 2) (0 Toffolis, pure CNOTs!)
#   Wait: if we allow final CNOTs (A_fin), then for k=0 we can absorb A_fin into the outputs!
#   Let's track the L-k column vectors of state S[k, t, i, w] in GF(2):
#   At t=0: S[k, 0, i, w] = (i == w) for i in 0..L-1-k.
#   At gate g: for each k, i:
#     p_{k,g,i} = c_{g,k} & XOR_{w} (v_{g,w} & S[k,g,i,w])
#     S[k,g+1,i,w] = S[k,g,i,w] ^ (u_{g,w} & p_{k,g,i})
#   At t=M: S[k, M, i, w] = (w == i + k) (or A_fin[i+k, w] if allow_gl2=True)!
def test_transvection_sat(L, K, M, allow_gl2=False, max_conflicts=200000):
    nv = 0
    def new_var():
        nonlocal nv; nv += 1; return nv
    clauses = []
    def add_and(a, b):
        z = new_var()
        clauses.append([-z, a]); clauses.append([-z, b]); clauses.append([z, -a, -b])
        return z
    def add_xor2(a, b):
        z = new_var()
        clauses.append([-z, a, b]); clauses.append([-z, -a, -b])
        clauses.append([z, -a, b]); clauses.append([z, a, -b])
        return z
    def add_xor_list(vs):
        if not vs: return None
        cur = vs[0]
        for x in vs[1:]:
            cur = add_xor2(cur, x)
        return cur

    u = [[new_var() for _ in range(L)] for _ in range(M)]
    v = [[new_var() for _ in range(L)] for _ in range(M)]
    ks = list(range(0 if allow_gl2 else 1, K + 1))
    c = {(g, k): new_var() for g in range(M) for k in ks}

    # Constraint: dot(u[g], v[g]) == 0 mod 2 (so gate is an involution / 1-Toffoli transvection!)
    for g in range(M):
        prods = [add_and(u[g][w], v[g][w]) for w in range(L)]
        dot = add_xor_list(prods)
        clauses.append([-dot])

    # State S[k, t, i, w]
    S = {}
    for k in ks:
        for i in range(L - k):
            for w in range(L):
                S[(k, 0, i, w)] = 1 if w == i else 0  # constant int 0/1!

    for g in range(M):
        for k in ks:
            for i in range(L - k):
                # dot_v = XOR_w (v[g][w] & S[k,g,i,w])
                terms = []
                for w in range(L):
                    sw = S[(k, g, i, w)]
                    if sw == 0:
                        continue
                    elif sw == 1:
                        terms.append(v[g][w])
                    else:
                        terms.append(add_and(v[g][w], sw))
                if not terms:
                    # gate cannot affect item i
                    for w in range(L):
                        S[(k, g + 1, i, w)] = S[(k, g, i, w)]
                else:
                    dv = add_xor_list(terms)
                    fire = add_and(c[(g, k)], dv)
                    for w in range(L):
                        sw = S[(k, g, i, w)]
                        du = add_and(u[g][w], fire)
                        if sw == 0:
                            S[(k, g + 1, i, w)] = du
                        elif sw == 1:
                            # 1 ^ du = -du
                            z = new_var()
                            clauses.append([z, du]); clauses.append([-z, -du])
                            S[(k, g + 1, i, w)] = z
                        else:
                            S[(k, g + 1, i, w)] = add_xor2(sw, du)

    if not allow_gl2:
        for k in ks:
            for i in range(L - k):
                for w in range(L):
                    sw = S[(k, M, i, w)]
                    want = 1 if w == i + k else 0
                    if isinstance(sw, int):
                        if sw != want:
                            return "TRIVIAL_UNSAT"
                    else:
                        clauses.append([sw] if want else [-sw])
    else:
        # Target is S[k, M, i, w] == A[i+k][w] where A is any invertible LxL binary matrix!
        # Invertibility: exist B such that A * B = I!
        A = [[new_var() for _ in range(L)] for _ in range(L)]
        B = [[new_var() for _ in range(L)] for _ in range(L)]
        for r in range(L):
            for col in range(L):
                prods = [add_and(A[r][mid], B[mid][col]) for mid in range(L)]
                val = add_xor_list(prods)
                clauses.append([val] if r == col else [-val])
        for k in ks:
            for i in range(L - k):
                for w in range(L):
                    sw = S[(k, M, i, w)]
                    aw = A[i + k][w]
                    if sw == 0:
                        clauses.append([-aw])
                    elif sw == 1:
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
        return ("SAT", gates)

print("\n=== TEST 2: General 1-Toffoli controlled transvections (GF(2)^L) ===")
for L in (4, 5, 6):
    for allow_gl2 in (False, True):
        for M in range(L - 1, L + 2):
            t0 = time.time()
            r = test_transvection_sat(L, L - 1, M, allow_gl2=allow_gl2, max_conflicts=150000)
            dt = time.time() - t0
            if isinstance(r, tuple):
                print(f"L={L} gl2={allow_gl2} M={M}: SAT ({dt:.2f}s) gates={[(bin(u),bin(v),bin(cm)) for u,v,cm in r[1]]}", flush=True)
                break
            else:
                print(f"L={L} gl2={allow_gl2} M={M}: {r} ({dt:.2f}s)", flush=True)
