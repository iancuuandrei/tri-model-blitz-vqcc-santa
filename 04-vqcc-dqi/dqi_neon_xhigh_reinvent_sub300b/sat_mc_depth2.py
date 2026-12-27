#!/usr/bin/env python3
"""
Exact unrestricted-depth multiplicative complexity (MC) SAT prover for:
  1. GF(8) multiplication: M=6 (sanity) and M=5 (breakthrough check!)
  2. GF(8) paired (x*y, x^2*y): M=7 (sanity) and M=6 (breakthrough check!)
  3. GF(4) paired (x*y, x^2*y): M=4 vs M=3 (check!)
  4. GF(16) multiplication: M=8 (depth-2+ bounded / unrestricted!)
Uses PySAT CaDiCaL195 with exact zero-loss symmetry breaking (c_i = d_i = 0).
"""
import time, sys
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

def build_and_solve(name, n_in, truth_outputs, M, max_depth=None, timeout_sec=60, fix_first_x_orbit=False):
    """
    n_in: number of input bits
    truth_outputs: list of O arrays, each of length 2^n_in (0/1)
    M: number of AND gates
    max_depth: None for unrestricted depth (each gate i can read all gates 0..i-1),
               or integer d >= 1 (e.g., 1 = depth-1 non-bilinear, 2 = depth-2).
    Note: By exact theorem, c_i = d_i = 0 WLOG (since affine terms are free).
    Also gate 0..M-1 can be ordered; for unrestricted depth we allow gate i to read 0..i-1.
    """
    t0 = time.time()
    O = len(truth_outputs)
    N = 1 << n_in
    # Points t = 1..N-1 (t=0 is automatically 0 for all wires!)
    pts = list(range(1, N))

    v_cnt = 0
    def new_var():
        nonlocal v_cnt
        v_cnt += 1
        return v_cnt

    clauses = []
    def add_xor2(a, b, out):
        # out = a ^ b
        clauses.append([-a, -b, -out])
        clauses.append([a, b, -out])
        clauses.append([a, -b, out])
        clauses.append([-a, b, out])

    def add_and2(a, b, out):
        # out = a & b
        clauses.append([-out, a])
        clauses.append([-out, b])
        clauses.append([-a, -b, out])

    def add_xor_chain(vars_list):
        if not vars_list:
            return None
        cur = vars_list[0]
        for nxt in vars_list[1:]:
            o = new_var()
            add_xor2(cur, nxt, o)
            cur = o
        return cur

    # Decide which previous gates each gate i can read
    # If max_depth == 1: no previous gates
    # If max_depth == 2: partition gates into layer 1 (no prev gates) and layer 2 (reads layer 1)
    # Wait: even better for unrestricted depth: gate i reads all 0..i-1.
    # For max_depth == 2 with k1 layer-1 gates, pass allowed_prev list or just unrestricted!
    # Allocate structural variables:
    # a[i][j] for gate i left input weight on wire j (0 <= j < n_in + prev_i)
    # b[i][j] for gate i right input weight on wire j
    # u[o][j] for output o weight on wire j (0 <= j < n_in + M)
    a_vars = []
    b_vars = []
    prev_counts = []
    for i in range(M):
        if max_depth == 1:
            pc = 0
        else:
            pc = i
        prev_counts.append(pc)
        a_vars.append([new_var() for _ in range(n_in + pc)])
        b_vars.append([new_var() for _ in range(n_in + pc)])

    u_vars = [[new_var() for _ in range(n_in + M)] for _ in range(O)]

    # Symmetry breaking:
    # 1. Each gate's left & right inputs are nonzero; in fact L_i != R_i (since L_i & L_i = L_i is linear!)
    #    We enforce lex(a[i]) < lex(b[i]) (strict!) on the coefficient vectors -> guarantees L_i != R_i and breaks swap!
    # 2. If max_depth == 1, enforce lex(a[0]) <= lex(a[1]) <= ...
    # 3. For unrestricted depth, gate 0 must have nonzero a[0], b[0] with lex(a[0]) < lex(b[0]).
    #    Also if fix_first_x_orbit (for GF(2^m) mul with x,y symmetry):
    #    Wait: don't over-constrain! Only exact WLOG lex(a[i]) < lex(b[i])!
    def add_lex_lt(xs, ys):
        # Enforce xs < ys lexicographically (MSB at index 0)
        # eq[k] means xs[0..k-1] == ys[0..k-1]
        eq = None
        for k in range(len(xs)):
            x, y = xs[k], ys[k]
            if eq is None:
                # x <= y: (-x | y)
                clauses.append([-x, y])
                if k < len(xs) - 1:
                    # eq_next <-> (x == y)
                    en = new_var()
                    clauses.append([-en, -x, y])
                    clauses.append([-en, x, -y])
                    clauses.append([en, x, y])
                    clauses.append([en, -x, -y])
                    eq = en
                else:
                    # strict at last bit: -x and y
                    clauses.append([-x])
                    clauses.append([y])
            else:
                # eq -> (x <= y): (-eq | -x | y)
                clauses.append([-eq, -x, y])
                if k < len(xs) - 1:
                    en = new_var()
                    # en <-> (eq & (x == y))
                    clauses.append([-en, eq])
                    clauses.append([-en, -x, y])
                    clauses.append([-en, x, -y])
                    clauses.append([en, -eq, x, y])
                    clauses.append([en, -eq, -x, -y])
                    eq = en
                else:
                    # strict: eq -> (-x & y)
                    clauses.append([-eq, -x])
                    clauses.append([-eq, y])

    for i in range(M):
        # Both inputs must be nonzero (well, lex_lt ensures b != 0; also enforce a != 0!)
        clauses.append(list(a_vars[i]))
        add_lex_lt(a_vars[i], b_vars[i])

    # For each truth-table point t in 1..N-1:
    # g_val[t][i] is the value of gate i on input t
    for t in pts:
        # Known input bits of t
        in_bits = [(t >> j) & 1 for j in range(n_in)]
        g_t = []
        for i in range(M):
            pc = prev_counts[i]
            # L_i(t) = xor_{j<n_in, in_bits[j]=1} a[i][j]  ^  xor_{k<pc} (a[i][n_in+k] & g_t[k])
            l_terms = [a_vars[i][j] for j in range(n_in) if in_bits[j]]
            r_terms = [b_vars[i][j] for j in range(n_in) if in_bits[j]]
            for k in range(pc):
                la = new_var()
                add_and2(a_vars[i][n_in + k], g_t[k], la)
                l_terms.append(la)
                rb = new_var()
                add_and2(b_vars[i][n_in + k], g_t[k], rb)
                r_terms.append(rb)
            lv = add_xor_chain(l_terms)
            rv = add_xor_chain(r_terms)
            gv = new_var()
            add_and2(lv, rv, gv)
            g_t.append(gv)
        # Output constraints
        for o in range(O):
            target = truth_outputs[o][t]
            o_terms = [u_vars[o][j] for j in range(n_in) if in_bits[j]]
            for k in range(M):
                ug = new_var()
                add_and2(u_vars[o][n_in + k], g_t[k], ug)
                o_terms.append(ug)
            # Enforce xor(o_terms) == target
            if len(o_terms) == 1:
                clauses.append([o_terms[0] if target else -o_terms[0]])
            else:
                cur = o_terms[0]
                for nxt in o_terms[1:-1]:
                    nv = new_var()
                    add_xor2(cur, nxt, nv)
                    cur = nv
                last = o_terms[-1]
                if target == 1:
                    # cur ^ last = 1
                    clauses.append([cur, last])
                    clauses.append([-cur, -last])
                else:
                    # cur ^ last = 0
                    clauses.append([cur, -last])
                    clauses.append([-cur, last])

    print(f"[{name}] M={M}, depth={max_depth}: vars={v_cnt}, clauses={len(clauses)}, build={time.time()-t0:.2f}s", flush=True)
    ts = time.time()
    solver = Cadical195(bootstrap_with=clauses)
    # Use interrupt with threading.Timer if timeout_sec is set
    import threading
    timed_out = [False]
    def on_timeout():
        timed_out[0] = True
        solver.interrupt()
    timer = threading.Timer(timeout_sec, on_timeout)
    timer.start()
    try:
        res = solver.solve_limited(expect_interrupt=True)
    finally:
        timer.cancel()
    dt = time.time() - ts
    status = "SAT" if res is True else ("UNSAT" if res is False else ("TIMEOUT" if timed_out[0] else "UNKNOWN"))
    print(f"[{name}] M={M}, depth={max_depth} -> {status} in {dt:.2f}s", flush=True)
    model_info = None
    if res is True:
        model = set(solver.get_model())
        gates = []
        for i in range(M):
            la = [1 if v in model else 0 for v in a_vars[i]]
            rb = [1 if v in model else 0 for v in b_vars[i]]
            gates.append((la, rb))
        outs = [[1 if v in model else 0 for v in u_vars[o]] for o in range(O)]
        # Verify on ALL 2^n_in inputs!
        ok = True
        for t in range(N):
            wires = [(t >> j) & 1 for j in range(n_in)]
            for i in range(M):
                la, rb = gates[i]
                lv = 0
                for j, bit in enumerate(la):
                    if bit: lv ^= wires[j]
                rv = 0
                for j, bit in enumerate(rb):
                    if bit: rv ^= wires[j]
                wires.append(lv & rv)
            for o in range(O):
                ov = 0
                for j, bit in enumerate(outs[o]):
                    if bit: ov ^= wires[j]
                if ov != truth_outputs[o][t]:
                    ok = False
                    break
        # Compute actual max depth
        depths = [0] * n_in
        for i in range(M):
            la, rb = gates[i]
            d = 1 + max([depths[j] for j in range(len(la)) if la[j] or rb[j]] + [0])
            depths.append(d)
        print(f"  VERIFIED={ok}, actual_depth={max(depths[n_in:])}", flush=True)
        model_info = (gates, outs, max(depths[n_in:]))
    solver.delete()
    return status, model_info

if __name__ == "__main__":
    # 1. GF(4) paired (x*y, x^2*y): 4 inputs, 4 outputs (poly x^2+x+1 = 0b111)
    gf4_pair = [[] for _ in range(4)]
    for t in range(16):
        x, y = t & 3, t >> 2
        p1 = gf_mul(x, y, 2, 0b111)
        x2 = gf_mul(x, x, 2, 0b111)
        p2 = gf_mul(x2, y, 2, 0b111)
        for k in range(2):
            gf4_pair[k].append((p1 >> k) & 1)
            gf4_pair[2 + k].append((p2 >> k) & 1)
    build_and_solve("GF4_paired", 4, gf4_pair, 4, max_depth=None, timeout_sec=15)
    build_and_solve("GF4_paired", 4, gf4_pair, 3, max_depth=None, timeout_sec=15)

    # 2. GF(8) multiplication: 6 inputs, 3 outputs (poly x^3+x+1 = 0b1011)
    gf8_mul = [[] for _ in range(3)]
    for t in range(64):
        x, y = t & 7, t >> 3
        p = gf_mul(x, y, 3, 0b1011)
        for k in range(3):
            gf8_mul[k].append((p >> k) & 1)
    build_and_solve("GF8_mul", 6, gf8_mul, 6, max_depth=None, timeout_sec=20)
    build_and_solve("GF8_mul", 6, gf8_mul, 5, max_depth=None, timeout_sec=90)

    # 3. GF(8) paired (x*y, x^2*y): 6 inputs, 6 outputs
    gf8_pair = [[] for _ in range(6)]
    for t in range(64):
        x, y = t & 7, t >> 3
        p1 = gf_mul(x, y, 3, 0b1011)
        x2 = gf_mul(x, x, 3, 0b1011)
        p2 = gf_mul(x2, y, 3, 0b1011)
        for k in range(3):
            gf8_pair[k].append((p1 >> k) & 1)
            gf8_pair[3 + k].append((p2 >> k) & 1)
    build_and_solve("GF8_paired", 6, gf8_pair, 7, max_depth=None, timeout_sec=30)
    build_and_solve("GF8_paired", 6, gf8_pair, 6, max_depth=None, timeout_sec=120)
