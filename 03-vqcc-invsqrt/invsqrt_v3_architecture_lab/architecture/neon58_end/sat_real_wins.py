import os, sys, time
sys.path.insert(0, os.path.abspath("architecture/neon58_end/src"))
sys.path.insert(0, os.path.abspath("architecture/neon58_end/src/vendor"))

import numpy as np
from pysat.solvers import Cadical153

# Build exact (v, u) bin care sets
v_arr = np.repeat(np.arange(128, dtype=np.int64), 256)
u_arr = np.tile(np.arange(-128, 128, dtype=np.int64) * 4096, 128)
d_arr = 257 + 2 * v_arr
use = (u_arr <= (1 << 27) // (d_arr - 1) + 16) & (u_arr + 4095 >= -(1 << 27) // (d_arr + 1) - 16)
v_arr, d_arr, u_arr = v_arr[use], d_arr[use], u_arr[use]
bits = {f"q{15+i}": (v_arr >> i) & 1 for i in range(7)}
acc = (1 << 27) + u_arr
for t in range(18, 10, -1):
    bits[f"w{t+9}"] = (acc >= 0).astype(np.int64)
    acc -= np.where(acc >= 0, d_arr << t, -(d_arr << t))

def get_pts(in_names, out_name):
    keys = np.zeros(len(v_arr), dtype=np.int64)
    for j, nm in enumerate(in_names):
        keys |= bits[nm] << j
    mp = {}
    for k, val in zip(keys, bits[out_name]):
        k = int(k); val = int(val)
        assert k not in mp or mp[k] == val
        mp[k] = val
    pts = sorted(mp.keys())
    X = [[(pt >> j) & 1 for j in range(len(in_names))] for pt in pts]
    Y = [mp[pt] for pt in pts]
    return X, Y

def solve_q18_schema(X, Y, mode="zero_candc", conf_limit=200000):
    """
    Exact SAT for 2-ancilla shear schema on q18 (n=7 inputs):
      a0 = L0(x) & R0(x)
      b  = a0 ^ (L1(x [, a0]) & R1(x [, a0]))
      a1 = a0 ^ (L2(x, b) & R2(x, b))
      out = Lin(x, b, a1) ^ P3(x, b, a1) ^ P4(x, b, a1) ^ P5(x, b, a1)
    Modes:
      - "zero_candc": L1, R1 depend ONLY on x (NOT a0)! -> 6.0 T total, 0 CANDC!
      - "share_q19": a0 FIXED to w24 & (w23 ^ w25) = x[5] & (x[4] ^ x[6]),
                     L1 depends on (x, a0), R1 depends ONLY on x (so cubic debt is a0 * R1(x), paid by CZ(q, R1(x), g) in q19 for 0 T!)
                     -> 6.0 T total, 0 CANDC!
      - "share_q19_2int": a0 = w24&(w23^w25), b = L1(x,a0)&R1(x,a0) (no overwrite!), 3 output prods -> 5.0 T total!
    """
    m = len(X)
    n = len(X[0])
    nxt = 1
    def nv():
        nonlocal nxt
        v = nxt; nxt += 1; return v
    cnf = []
    def add_xor(lhs, terms):
        if not terms:
            cnf.append([-lhs]); return
        cur = terms[0]
        for t in terms[1:]:
            z = nv()
            cnf.append([-z, -cur, -t]); cnf.append([-z, cur, t])
            cnf.append([z, -cur, t]); cnf.append([z, cur, -t])
            cur = z
        cnf.append([-lhs, cur]); cnf.append([lhs, -cur])
    def add_and(o, a, b):
        cnf.append([-o, a]); cnf.append([-o, b]); cnf.append([o, -a, -b])

    # Variables for coefficients
    if mode == "zero_candc":
        cL0 = [nv() for _ in range(1 + n)]
        cR0 = [nv() for _ in range(1 + n)]
        cL1 = [nv() for _ in range(1 + n)]     # NO a0!
        cR1 = [nv() for _ in range(1 + n)]     # NO a0!
        cL2 = [nv() for _ in range(1 + n + 1)] # x + b
        cR2 = [nv() for _ in range(1 + n + 1)] # x + b
        n_out = n + 2 # x + b + a1
    elif mode == "share_q19":
        # a0 = x[5] & (x[4] ^ x[6]) is FIXED!
        cL0 = cR0 = None
        cL1 = [nv() for _ in range(1 + n + 1)] # x + a0
        cR1 = [nv() for _ in range(1 + n)]     # x ONLY! So cubic debt is a0 * R1(x)!!
        cL2 = [nv() for _ in range(1 + n + 1)] # x + b
        cR2 = [nv() for _ in range(1 + n + 1)] # x + b
        n_out = n + 2 # x + b + a1
    elif mode == "share_q19_5t":
        # a0 = x[5] & (x[4] ^ x[6]), b = m1(x, a0), NO m2p, 3 output prods in (x, a0, b) -> 5.0 T!
        cL0 = cR0 = None
        cL1 = [nv() for _ in range(1 + n + 1)]
        cR1 = [nv() for _ in range(1 + n + 1)]
        cL2 = cR2 = None
        n_out = n + 2 # x + a0 + b

    # 3 output products P3, P4, P5 on n_out wires + linear part
    pL = [[nv() for _ in range(1 + n_out)] for _ in range(3)]
    pR = [[nv() for _ in range(1 + n_out)] for _ in range(3)]
    cLin = [nv() for _ in range(1 + n_out)]

    def eval_form_row(coeffs, vals):
        # coeffs[0] is const, coeffs[1+i] multiplies vals[i] (either int 0/1 or SAT var)
        terms = [coeffs[0]]
        for i, val in enumerate(vals):
            if val == 0: continue
            elif val == 1: terms.append(coeffs[1 + i])
            else:
                t = nv(); add_and(t, coeffs[1 + i], val); terms.append(t)
        res = nv(); add_xor(res, terms)
        return res

    for r in range(m):
        xr = X[r]
        if mode == "zero_candc":
            L0 = eval_form_row(cL0, xr); R0 = eval_form_row(cR0, xr)
            a0 = nv(); add_and(a0, L0, R0)
            L1 = eval_form_row(cL1, xr); R1 = eval_form_row(cR1, xr)
            m1 = nv(); add_and(m1, L1, R1)
            b = nv(); add_xor(b, [a0, m1])
            L2 = eval_form_row(cL2, xr + [b]); R2 = eval_form_row(cR2, xr + [b])
            m2 = nv(); add_and(m2, L2, R2)
            a1 = nv(); add_xor(a1, [a0, m2])
            wires = xr + [b, a1]
        elif mode == "share_q19":
            a0_val = xr[5] & (xr[4] ^ xr[6])
            L1 = eval_form_row(cL1, xr + [a0_val]); R1 = eval_form_row(cR1, xr)
            m1 = nv(); add_and(m1, L1, R1)
            if a0_val:
                b = nv(); cnf.append([-b, -m1]); cnf.append([b, m1]) # b = 1 ^ m1
            else:
                b = m1
            L2 = eval_form_row(cL2, xr + [b]); R2 = eval_form_row(cR2, xr + [b])
            m2 = nv(); add_and(m2, L2, R2)
            if a0_val:
                a1 = nv(); cnf.append([-a1, -m2]); cnf.append([a1, m2])
            else:
                a1 = m2
            wires = xr + [b, a1]
        elif mode == "share_q19_5t":
            a0_val = xr[5] & (xr[4] ^ xr[6])
            L1 = eval_form_row(cL1, xr + [a0_val]); R1 = eval_form_row(cR1, xr + [a0_val])
            b = nv(); add_and(b, L1, R1)
            wires = xr + [a0_val, b]

        o_terms = [cLin[0]]
        for i, val in enumerate(wires):
            if val == 0: continue
            elif val == 1: o_terms.append(cLin[1 + i])
            else:
                t = nv(); add_and(t, cLin[1 + i], val); o_terms.append(t)
        for p in range(3):
            Lp = eval_form_row(pL[p], wires); Rp = eval_form_row(pR[p], wires)
            pv = nv(); add_and(pv, Lp, Rp); o_terms.append(pv)
        ov = nv(); add_xor(ov, o_terms)
        cnf.append([ov] if Y[r] else [-ov])

    t0 = time.time()
    solver = Cadical153(bootstrap_with=cnf)
    solver.conf_budget(conf_limit)
    sat = solver.solve_limited(expect_interrupt=True)
    dt = time.time() - t0
    if sat is True:
        mdl = set(solver.get_model())
        rd = lambda arr: None if arr is None else [1 if v in mdl else 0 for v in arr]
        sol = dict(cL0=rd(cL0), cR0=rd(cR0), cL1=rd(cL1), cR1=rd(cR1),
                   cL2=rd(cL2), cR2=rd(cR2), pL=[rd(z) for z in pL], pR=[rd(z) for z in pR], cLin=rd(cLin))
        solver.delete()
        return "SAT", dt, sol
    res = "UNSAT" if sat is False else "TIMEOUT"
    solver.delete()
    return res, dt, None

X18, Y18 = get_pts(["q17","w20","w21","w22","w23","w24","w25"], "q18")
print(f"q18 table: {len(X18)} rows, 7 inputs")
for mode, lim in [("share_q19_5t", 150000), ("share_q19", 250000), ("zero_candc", 250000)]:
    st, dt, sol = solve_q18_schema(X18, Y18, mode=mode, conf_limit=lim)
    print(f"  q18 mode={mode:14s}: {st:7s} in {dt:.2f}s", flush=True)
    if sol:
        print("  SOLUTION FOUND!!", sol)
        import json
        open(f"architecture/neon58_end/sol_{mode}.json", "w").write(json.dumps(sol, indent=2))
