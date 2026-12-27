#!/usr/bin/env python3
"""
Exact unrestricted-depth 1-sided polarized MC SAT prover:
Tests whether f(x, y) + Q_x(x) (where Q_x(x) is ANY arbitrary Boolean function of x alone!)
can be computed in M AND gates of ARBITRARY DEPTH!
Why this is NUCLEAR:
- For GF(8): bilinear = 6, depth-1 1-sided proved UNSAT at M=5.
  If depth-2+ 1-sided hits M=5 -> 7 * 5 = 35 T per mul12 on shared-x batches (Synthesis, xform, Pass)!
- Also tests GF(4) 1-sided at M=2 (sanity: wait, 2-bit polarized is 2 + 1 = 3, 1-sided at M=2?).
- Also tests GF(8) 2-way shared-operand (x*y, x*z) at M=11 (bilinear=12) depth-2+!
"""
import time, threading
from pysat.solvers import Cadical195

def gf_mul(a, b, deg, poly):
    res = 0
    for i in range(deg):
        if (b >> i) & 1:
            res ^= a << i
    for i in range(2 * deg - 2, deg - 1, -1):
        if (res >> i) & 1:
            res ^= poly << (i - deg)
    return res

def solve_one_sided(name, m_x, m_y, truth_outputs, M, max_depth=None, timeout_sec=90):
    """
    Inputs: x (m_x bits, low), y (m_y bits, high). Total n_in = m_x + m_y.
    Each output o must equal: linear_comb(x, y, g_0..g_{M-1}) ^ q_x[o][x],
    where q_x[o][x] is a FREE Boolean variable for each (o, x) with q_x[o][0] = 0!
    Wait: that allows Q_x(x) to be ANY arbitrary function of x (quadratic, cubic, ANYTHING)!
    If UNSAT even with arbitrary Q_x(x), that's an even stronger impossibility theorem!
    If SAT, we inspect Q_x(x) and its MC!
    """
    t0 = time.time()
    n_in = m_x + m_y
    O = len(truth_outputs)
    Nx = 1 << m_x
    Ny = 1 << m_y

    v_cnt = 0
    def new_var():
        nonlocal v_cnt
        v_cnt += 1
        return v_cnt

    clauses = []
    def add_xor2(a, b, out):
        clauses.append([-a, -b, -out])
        clauses.append([a, b, -out])
        clauses.append([a, -b, out])
        clauses.append([-a, b, out])

    def add_and2(a, b, out):
        clauses.append([-out, a])
        clauses.append([-out, b])
        clauses.append([-a, -b, out])

    def add_xor_chain(vars_list):
        cur = vars_list[0]
        for nxt in vars_list[1:]:
            o = new_var()
            add_xor2(cur, nxt, o)
            cur = o
        return cur

    def add_lex_lt(xs, ys):
        eq = None
        for k in range(len(xs)):
            x, y = xs[k], ys[k]
            if eq is None:
                clauses.append([-x, y])
                if k < len(xs) - 1:
                    en = new_var()
                    clauses.append([-en, -x, y]); clauses.append([-en, x, -y])
                    clauses.append([en, x, y]); clauses.append([en, -x, -y])
                    eq = en
                else:
                    clauses.append([-x]); clauses.append([y])
            else:
                clauses.append([-eq, -x, y])
                if k < len(xs) - 1:
                    en = new_var()
                    clauses.append([-en, eq]); clauses.append([-en, -x, y]); clauses.append([-en, x, -y])
                    clauses.append([en, -eq, x, y]); clauses.append([en, -eq, -x, -y])
                    eq = en
                else:
                    clauses.append([-eq, -x]); clauses.append([-eq, y])

    a_vars, b_vars, prev_counts = [], [], []
    for i in range(M):
        pc = 0 if max_depth == 1 else i
        prev_counts.append(pc)
        a_vars.append([new_var() for _ in range(n_in + pc)])
        b_vars.append([new_var() for _ in range(n_in + pc)])
        clauses.append(list(a_vars[i]))
        add_lex_lt(a_vars[i], b_vars[i])

    # Notice: linear terms in x can be absorbed into q_x[o][x], so u_vars only need y-bits and g-bits!
    # Wait: keep y-bits (m_y) + M gates in u_vars, plus q_x[o][x] for x in 1..Nx-1 (q_x[o][0]=0 since f(0,0)=0 and gates(0,0)=0).
    u_y = [[new_var() for _ in range(m_y)] for _ in range(O)]
    u_g = [[new_var() for _ in range(M)] for _ in range(O)]
    qx = [[None] + [new_var() for _ in range(1, Nx)] for _ in range(O)]

    # Evaluate on all (x, y) != (0, 0)
    for y in range(Ny):
        for x in range(Nx):
            if x == 0 and y == 0:
                continue
            t = x | (y << m_x)
            in_bits = [(t >> j) & 1 for j in range(n_in)]
            g_t = []
            for i in range(M):
                pc = prev_counts[i]
                l_terms = [a_vars[i][j] for j in range(n_in) if in_bits[j]]
                r_terms = [b_vars[i][j] for j in range(n_in) if in_bits[j]]
                for k in range(pc):
                    la = new_var(); add_and2(a_vars[i][n_in + k], g_t[k], la); l_terms.append(la)
                    rb = new_var(); add_and2(b_vars[i][n_in + k], g_t[k], rb); r_terms.append(rb)
                lv = add_xor_chain(l_terms)
                rv = add_xor_chain(r_terms)
                gv = new_var(); add_and2(lv, rv, gv)
                g_t.append(gv)
            for o in range(O):
                target = truth_outputs[o][t]
                o_terms = [u_y[o][j] for j in range(m_y) if (y >> j) & 1]
                if x != 0:
                    o_terms.append(qx[o][x])
                for k in range(M):
                    ug = new_var(); add_and2(u_g[o][k], g_t[k], ug); o_terms.append(ug)
                if len(o_terms) == 1:
                    clauses.append([o_terms[0] if target else -o_terms[0]])
                else:
                    cur = o_terms[0]
                    for nxt in o_terms[1:-1]:
                        nv = new_var(); add_xor2(cur, nxt, nv); cur = nv
                    last = o_terms[-1]
                    if target == 1:
                        clauses.append([cur, last]); clauses.append([-cur, -last])
                    else:
                        clauses.append([cur, -last]); clauses.append([-cur, last])

    print(f"[{name}] M={M}, depth={max_depth}: vars={v_cnt}, clauses={len(clauses)}, build={time.time()-t0:.2f}s", flush=True)
    ts = time.time()
    solver = Cadical195(bootstrap_with=clauses)
    timed_out = [False]
    def on_to():
        timed_out[0] = True
        solver.interrupt()
    tm = threading.Timer(timeout_sec, on_to)
    tm.start()
    try:
        res = solver.solve_limited(expect_interrupt=True)
    finally:
        tm.cancel()
    dt = time.time() - ts
    status = "SAT" if res is True else ("UNSAT" if res is False else ("TIMEOUT" if timed_out[0] else "UNKNOWN"))
    print(f"[{name}] M={M}, depth={max_depth} -> {status} in {dt:.2f}s", flush=True)
    if res is True:
        model = set(solver.get_model())
        depths = [0] * n_in
        for i in range(M):
            la = [1 if v in model else 0 for v in a_vars[i]]
            rb = [1 if v in model else 0 for v in b_vars[i]]
            d = 1 + max([depths[j] for j in range(len(la)) if la[j] or rb[j]] + [0])
            depths.append(d)
            print(f"  gate {i} (d={d}): L={la}, R={rb}", flush=True)
        for o in range(O):
            qvec = [0] + [1 if qx[o][x] in model else 0 for x in range(1, Nx)]
            print(f"  out {o}: qx={qvec}", flush=True)
    solver.delete()
    return status

if __name__ == "__main__":
    # GF(4) 1-sided at M=2 (depth unrestricted): should be UNSAT (or SAT? wait: polarized GF(4) has R=2, MC(Qy)=1 -> 2+1=3!)
    gf4 = [[] for _ in range(2)]
    for t in range(16):
        x, y = t & 3, t >> 2
        p = gf_mul(x, y, 2, 0b111)
        for k in range(2): gf4[k].append((p >> k) & 1)
    solve_one_sided("GF4_1sided", 2, 2, gf4, 2, max_depth=None, timeout_sec=15)

    # GF(8) 1-sided at M=5 (depth unrestricted!)
    gf8 = [[] for _ in range(3)]
    for t in range(64):
        x, y = t & 7, t >> 3
        p = gf_mul(x, y, 3, 0b1011)
        for k in range(3): gf8[k].append((p >> k) & 1)
    solve_one_sided("GF8_1sided", 3, 3, gf8, 5, max_depth=None, timeout_sec=120)
