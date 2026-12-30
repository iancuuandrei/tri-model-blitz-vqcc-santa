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

def get_pts(in_names, out_name, mask_idx=None):
    if mask_idx is None:
        mask_idx = np.ones(len(v_arr), dtype=bool)
    keys = np.zeros(int(mask_idx.sum()), dtype=np.int64)
    for j, nm in enumerate(in_names):
        keys |= bits[nm][mask_idx] << j
    mp = {}
    for k, val in zip(keys, bits[out_name][mask_idx]):
        k = int(k); val = int(val)
        assert k not in mp or mp[k] == val
        mp[k] = val
    pts = sorted(mp.keys())
    X = [[(pt >> j) & 1 for j in range(len(in_names))] for pt in pts]
    Y = [mp[pt] for pt in pts]
    return X, Y

def solve_mc_sat(X, Y, k_and, timeout=5.0, depth_limit=None):
    """Exact SAT encoding for k-AND XOR-AND circuit computing partial Boolean function (X, Y).
    Gate g in 0..k_and-1:
      L_g = cL_{g,0} ^ sum_{i < n+g} cL_{g,i+1} * v_i
      R_g = cR_{g,0} ^ sum_{i < n+g} cR_{g,i+1} * v_i
      v_{n+g} = L_g & R_g
    Output:
      out = cO_0 ^ sum_{i < n+k_and} cO_{i+1} * v_i == Y
    """
    m = len(X)
    n = len(X[0])
    nxt = 1
    def new_var():
        nonlocal nxt
        v = nxt; nxt += 1; return v

    cnf = []
    def add_xor(lhs, terms):
        # lhs == xor(terms) using Tseitin chain
        if not terms:
            cnf.append([-lhs])
            return
        cur = terms[0]
        for t in terms[1:]:
            nv = new_var()
            # nv == cur ^ t
            cnf.append([-nv, -cur, -t])
            cnf.append([-nv, cur, t])
            cnf.append([nv, -cur, t])
            cnf.append([nv, cur, -t])
            cur = nv
        # lhs == cur
        cnf.append([-lhs, cur])
        cnf.append([lhs, -cur])

    def add_and(out, a, b):
        cnf.append([-out, a])
        cnf.append([-out, b])
        cnf.append([out, -a, -b])

    # Coefficient variables
    cL = [[new_var() for _ in range(1 + n + g)] for g in range(k_and)]
    cR = [[new_var() for _ in range(1 + n + g)] for g in range(k_and)]
    cO = [new_var() for _ in range(1 + n + k_and)]

    # Symmetry breaking: force gate g to not be constant or trivial? Skip for completeness, or force output uses last gate
    if k_and > 0:
        cnf.append([cO[1 + n + k_and - 1]])

    # Optional: restrict gates 0..k_int-1 to be internal, and gates k_int..k_and-1 to not depend on each other (output rank)
    if depth_limit is not None:
        # depth_limit = k_int: gates g >= k_int only depend on inputs + gates < k_int!
        k_int = depth_limit
        for g in range(k_int, k_and):
            for prev in range(k_int, g):
                cnf.append([-cL[g][1 + n + prev]])
                cnf.append([-cR[g][1 + n + prev]])
            cnf.append([cO[1 + n + g]])

    # For each row r in 0..m-1
    for r in range(m):
        xr = X[r]
        gate_vals = []
        for g in range(k_and):
            # L_g terms: cL[g][0], plus cL[g][1+j] where xr[j]==1, plus (cL[g][1+n+p] & gate_vals[p])
            l_terms = [cL[g][0]] + [cL[g][1 + j] for j in range(n) if xr[j]]
            r_terms = [cR[g][0]] + [cR[g][1 + j] for j in range(n) if xr[j]]
            for p in range(g):
                if depth_limit is not None and g >= depth_limit and p >= depth_limit:
                    continue
                tl = new_var(); add_and(tl, cL[g][1 + n + p], gate_vals[p]); l_terms.append(tl)
                tr = new_var(); add_and(tr, cR[g][1 + n + p], gate_vals[p]); r_terms.append(tr)
            Lv = new_var(); add_xor(Lv, l_terms)
            Rv = new_var(); add_xor(Rv, r_terms)
            gv = new_var(); add_and(gv, Lv, Rv)
            gate_vals.append(gv)
        # Output row r
        o_terms = [cO[0]] + [cO[1 + j] for j in range(n) if xr[j]]
        for p in range(k_and):
            to = new_var(); add_and(to, cO[1 + n + p], gate_vals[p]); o_terms.append(to)
        ov = new_var(); add_xor(ov, o_terms)
        cnf.append([ov] if Y[r] else [-ov])

    t0 = time.time()
    solver = Cadical153(bootstrap_with=cnf)
    solver.conf_budget(int(timeout * 15000))
    sat = solver.solve_limited(expect_interrupt=True)
    elapsed = time.time() - t0
    if sat is True:
        model = set(solver.get_model())
        def rd(arr): return [1 if v in model else 0 for v in arr]
        sol = ([rd(g) for g in cL], [rd(g) for g in cR], rd(cO))
        solver.delete()
        return "SAT", elapsed, sol
    elif sat is False:
        solver.delete()
        return "UNSAT", elapsed, None
    else:
        solver.delete()
        return "TIMEOUT", elapsed, None

tests = [
    ("w23 (6 in, 48 cares) k=3", ["q21","q20","q19","q18","q17","w22"], "w23", None, 3, None, 6.0),
    ("q19 (6 in, 48 cares) k=3", ["q18","w21","w22","w23","w24","w25"], "q19", None, 3, None, 6.0),
    ("Q(0,1) w21 (49 cares) k=2", ["q15","q16","q17","q18","q19","w20"], "w21", (bits["q21"]==0)&(bits["q20"]==1), 2, None, 5.0),
    ("Q(0,0) w21 (57 cares) k=3", ["q15","q16","q17","q18","q19","w20"], "w21", (bits["q21"]==0)&(bits["q20"]==0), 3, None, 8.0),
    ("H_1 w21 (86 cares) k=3", ["q15","q16","q17","q18","q19","q20","w20"], "w21", (bits["q21"]==1), 3, None, 8.0),
    ("q18 (96 cares) k=5, int=2", ["q17","w20","w21","w22","w23","w24","w25"], "q18", None, 5, 2, 8.0),
]

for label, ins, out, msk, k, dl, to in tests:
    X, Y = get_pts(ins, out, msk)
    status, dt, sol = solve_mc_sat(X, Y, k, timeout=to, depth_limit=dl)
    print(f"{label:32s}: {status:7s} in {dt:.2f}s", flush=True)
    if sol:
        print("   FOUND SOLUTION!", sol)
