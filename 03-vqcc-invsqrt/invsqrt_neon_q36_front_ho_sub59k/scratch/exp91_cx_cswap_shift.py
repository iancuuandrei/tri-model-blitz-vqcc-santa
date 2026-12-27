"""TEST WHETHER CX-CONJUGATED CSWAP / CCX (RANK-1 INVOLUTIONS I + c_t(k) * u_t v_t^T, v_t^T u_t = 0)
BEATS THE PURE-CSWAP MINIMUM ON L=4 (M=3?), L=5 (M=4?), L=6 (M=6?)!!
Every gate is 1 Toffoli (CCX or CSWAP) surrounded by CNOTs — 0 extra Toffolis!
"""
from pysat.solvers import Cadical195
import time

def solve_linear_shift(L, K, M, timeout_s=20.0):
    """Find M rank-1 involutions G_t = I + u_t v_t^T (over GF(2)^L with v_t . u_t = 0)
    and per-k firing bits f[k][t] such that for every k in 1..K and every basis vector e_i (i < L-k),
    applying G_1^{f[k][0]} ... G_M^{f[k][M-1]} maps e_i -> e_{i+k}!
    """
    t0 = time.time()
    s = Cadical195()
    nxt = 1
    def newv():
        nonlocal nxt
        v = nxt; nxt += 1; return v

    u = [[newv() for _ in range(L)] for _ in range(M)]
    v = [[newv() for _ in range(L)] for _ in range(M)]

    def add_xor(vs, tgt):
        if not vs: s.add_clause([-tgt]); return
        cur = vs[0]
        for x in vs[1:]:
            nv = newv()
            s.add_clause([-cur, -x, -nv]); s.add_clause([cur, x, -nv])
            s.add_clause([cur, -x, nv]); s.add_clause([-cur, x, nv])
            cur = nv
        s.add_clause([-cur, tgt]); s.add_clause([cur, -tgt])

    # Enforce v_t . u_t = 0 (so G_t is invertible involution = 1 CCX conjugated by CNOTs!)
    for t in range(M):
        prods = []
        for j in range(L):
            p = newv()
            s.add_clause([-p, u[t][j]]); s.add_clause([-p, v[t][j]]); s.add_clause([-u[t][j], -v[t][j], p])
            prods.append(p)
        z = newv(); add_xor(prods, z); s.add_clause([-z])

    fires = {}
    for k in range(1, K + 1):
        fire = [newv() for _ in range(M)]
        fires[k] = fire
        n_items = L - k
        # State vec[t][i][j] = coordinate j of image of e_i after step t
        for i in range(n_items):
            cur = [newv() for _ in range(L)]
            for j in range(L):
                s.add_clause([cur[j]] if j == i else [-cur[j]])
            for t in range(M):
                # dot = v_t . cur
                dots = []
                for j in range(L):
                    p = newv()
                    s.add_clause([-p, v[t][j]]); s.add_clause([-p, cur[j]]); s.add_clause([-v[t][j], -cur[j], p])
                    dots.append(p)
                dot = newv(); add_xor(dots, dot)
                # act = fire[t] & dot
                act = newv()
                s.add_clause([-act, fire[t]]); s.add_clause([-act, dot]); s.add_clause([-fire[t], -dot, act])
                nxt_v = [newv() for _ in range(L)]
                for j in range(L):
                    # nxt_v[j] = cur[j] ^ (act & u[t][j])
                    au = newv()
                    s.add_clause([-au, act]); s.add_clause([-au, u[t][j]]); s.add_clause([-act, -u[t][j], au])
                    add_xor([cur[j], au], nxt_v[j])
                cur = nxt_v
            # Target: e_{i+k}
            for j in range(L):
                s.add_clause([cur[j]] if j == i + k else [-cur[j]])

    status = "TIMEOUT"; sol = None
    while time.time() - t0 < timeout_s:
        s.conf_budget(50000)
        ok = s.solve_limited()
        if ok is True:
            mod = set(s.get_model())
            us = ["".join(str(int(u[t][j] in mod)) for j in range(L)) for t in range(M)]
            vs = ["".join(str(int(v[t][j] in mod)) for j in range(L)) for t in range(M)]
            fs = {k: "".join(str(int(fires[k][t] in mod)) for t in range(M)) for k in range(1, K + 1)}
            status = "SAT"; sol = (us, vs, fs); break
        if ok is False:
            status = "UNSAT"; break
    dt = time.time() - t0
    s.delete()
    print(f"CX-CCX Shift L={L} K={K} M={M}: {status:7s} ({dt:.2f}s)", flush=True)
    if sol:
        us, vs, fs = sol
        for t in range(M):
            print(f"  step {t}: u={us[t]} v={vs[t]}", flush=True)
        for k, fv in fs.items():
            print(f"  k={k}: {fv}", flush=True)

for L, K, M in [(4, 3, 3), (5, 4, 4), (6, 5, 6), (7, 6, 7), (7, 6, 8)]:
    solve_linear_shift(L, K, M, timeout_s=15.0)
