# SPDX-License-Identifier: Apache-2.0
"""Fast exact minimum-AND synthesis for L = 7 LIFT.populate(C[2], C[3]) AND L = 7 RECOVER(c1):
  1. LIFT.populate(C[2], C[3]) on (a3, a2, a1, a0, c1, c0) [6 inputs, 44 care rows, 2 outputs]:
     - Uses bounded-conflict CaDiCaL195 XOR-AND multiplicative complexity solver (k = 3, 4, 5, 6)!
     - Also verifies joint exactness on BOTH T_old and T_new across ALL 522,761 reachable P!
  2. RECOVER(c1) on T_new ONLY [L = 7]:
     - Tests exact arithmetic `3*(2*a5+1)^2` / `3*(2*a6+1)^2` (ONLY 5 or 6 bits of |T_new|!!)
       and counts exact AND gates (1x rev ONLY!!)!
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np

HERE = Path(__file__).resolve().parent
ARCH = HERE.parent
O35_MAIN = ARCH / "o35_main"
for _p in (O35_MAIN, HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from pysat.solvers import Cadical195


def solve_mc_bounded(X, Y, k, conf_limit=200000):
    """Exact multiplicative-complexity XOR-AND SAT solver using CaDiCaL195 with conflict budget (NO hangs!).
    X: (M, n) uint8 inputs; Y: (M, m) uint8 targets (each entry 0 or 1); k: number of AND gates.
    Gate g in 0..k-1: t_g = (l0 ^ sum_{j < n+g} L[g,j]*v_j) & (r0 ^ sum_{j < n+g} R[g,j]*v_j)
    Output o in 0..m-1: y_o = o0 ^ sum_{j < n+k} O[o,j]*v_j
    """
    M, n = X.shape
    m = Y.shape[1]
    nxt = 1
    def nv():
        nonlocal nxt
        v = nxt; nxt += 1; return v

    # Allocate parameter vars
    L_c = [nv() for _ in range(k)]
    R_c = [nv() for _ in range(k)]
    L = [[nv() for _ in range(n + g)] for g in range(k)]
    R = [[nv() for _ in range(n + g)] for g in range(k)]
    O_c = [nv() for _ in range(m)]
    O = [[nv() for _ in range(n + k)] for _ in range(m)]

    clauses = []

    def add_xor(lits, rhs):
        """Encode XOR(lits) == rhs using Tseitin chain (3-XOR blocks)."""
        if not lits:
            if rhs:
                clauses.append([])  # unsat
            return
        cur = lits[0]
        for lit in lits[1:-1]:
            aux = nv()
            # aux == cur ^ lit
            clauses.append([-aux, cur, lit])
            clauses.append([-aux, -cur, -lit])
            clauses.append([aux, -cur, lit])
            clauses.append([aux, cur, -lit])
            cur = aux
        if len(lits) == 1:
            clauses.append([cur if rhs else -cur])
        else:
            b = lits[-1]
            # cur ^ b == rhs
            if rhs:
                clauses.append([cur, b])
                clauses.append([-cur, -b])
            else:
                clauses.append([-cur, b])
                clauses.append([cur, -b])

    def add_and_var(a, b):
        z = nv()
        clauses.append([-z, a])
        clauses.append([-z, b])
        clauses.append([z, -a, -b])
        return z

    # Symmetry breaking: enforce gate g >= 1 is not trivially redundant (optional: skip for speed on small k)
    for row in range(M):
        # Known input bits X[row, 0..n-1]
        t_vars = []
        for g in range(k):
            # Left input linear form evaluated on row
            l_terms = [L_c[g]]
            r_terms = [R_c[g]]
            for j in range(n):
                if X[row, j]:
                    l_terms.append(L[g][j])
                    r_terms.append(R[g][j])
            for j in range(g):
                l_terms.append(add_and_var(L[g][n + j], t_vars[j]))
                r_terms.append(add_and_var(R[g][n + j], t_vars[j]))
            lv = nv(); rv = nv()
            add_xor(l_terms + [lv], 0)
            add_xor(r_terms + [rv], 0)
            tv = add_and_var(lv, rv)
            t_vars.append(tv)
        for o in range(m):
            o_terms = [O_c[o]]
            for j in range(n):
                if X[row, j]:
                    o_terms.append(O[o][j])
            for j in range(k):
                o_terms.append(add_and_var(O[o][n + j], t_vars[j]))
            add_xor(o_terms, int(Y[row, o]))

    t0 = time.time()
    with Cadical195(bootstrap_with=clauses) as solver:
        solver.conf_budget(conf_limit)
        sat = solver.solve_limited()
        dt = time.time() - t0
        if sat is True:
            mod = set(v for v in solver.get_model() if v > 0)
            sol = dict(
                k=k,
                gates=[
                    (
                        int(L_c[g] in mod),
                        [j for j in range(n + g) if L[g][j] in mod],
                        int(R_c[g] in mod),
                        [j for j in range(n + g) if R[g][j] in mod],
                    )
                    for g in range(k)
                ],
                outs=[
                    (int(O_c[o] in mod), [j for j in range(n + k) if O[o][j] in mod])
                    for o in range(m)
                ],
            )
            return sol, True, dt
        return None, sat, dt


def eval_sol(sol, X):
    M, n = X.shape
    vals = [X[:, j].astype(np.uint8) for j in range(n)]
    for lc, lidx, rc, ridx in sol["gates"]:
        lv = np.full(M, lc, dtype=np.uint8)
        for j in lidx: lv ^= vals[j]
        rv = np.full(M, rc, dtype=np.uint8)
        for j in ridx: rv ^= vals[j]
        vals.append(lv & rv)
    outs = []
    for oc, oidx in sol["outs"]:
        ov = np.full(M, oc, dtype=np.uint8)
        for j in oidx: ov ^= vals[j]
        outs.append(ov)
    return np.column_stack(outs)


def fmt_sol(sol, in_names, out_names):
    names = list(in_names)
    lines = []
    for gi, (lc, lidx, rc, ridx) in enumerate(sol["gates"]):
        ls = (["1"] if lc else []) + [names[j] for j in lidx]
        rs = (["1"] if rc else []) + [names[j] for j in ridx]
        gn = f"g{gi}"
        lines.append(f"  {gn} = ({' ^ '.join(ls) or '0'}) & ({' ^ '.join(rs) or '0'})")
        names.append(gn)
    for oi, (oc, oidx) in enumerate(sol["outs"]):
        os_ = (["1"] if oc else []) + [names[j] for j in oidx]
        lines.append(f"  {out_names[oi]} = {' ^ '.join(os_) or '0'}")
    return "\n".join(lines)


def main():
    # Build exact L = 7 table for h7_ex_capped1528 (and check across ALL 522,761 reachable P!)
    L = 7; B = 12; half = 2048
    t = np.arange(-half, half, dtype=np.int64)
    p_mid = (t.astype(float) + 0.5) / float(1 << 18)
    hp = np.minimum(1528, np.rint((2.0**26) * (0.375 * p_mid**2 + 0.3125 * p_mid**3)).astype(np.int64))

    P = np.arange(-262144, 262144, dtype=np.int64)
    To = P >> L; Lin = P & 127; h = hp[To + half]; H = P + h
    reach = (H >= -262144) & (H < 262144) & ((H ^ P) >= 0)
    S = Lin[reach] + h[reach]; C = S >> L; Lo = S & 127
    To = To[reach]; Tn = To + C
    mo = np.where(To < 0, ~To, To); mn = np.where(Tn < 0, ~Tn, Tn)
    sn = (Tn < 0).astype(np.int64)
    c0 = C & 1; c1 = (C >> 1) & 1; C2 = C >> 2  # 0..3

    # 1. Exact care table for LIFT.populate(C[2], C[3]) on (a3, a2, a1, a0, c1, c0) [6 inputs]!
    ao4 = mo >> 7; an4 = mn >> 7
    tab = np.full(64, -1, dtype=np.int64)
    for a4 in (ao4, an4):
        kk = (a4 << 2) | (c1 << 1) | c0
        for kv, cv in zip(kk, C2):
            if tab[kv] == -1: tab[kv] = cv
            else: assert tab[kv] == cv, f"Conflict at {kv}!"
    ks = np.where(tab >= 0)[0]
    X = np.column_stack([((ks >> b) & 1) for b in (5, 4, 3, 2, 1, 0)]).astype(np.uint8)
    Y = np.column_stack([((tab[ks] >> 1) & 1), (tab[ks] & 1)]).astype(np.uint8)
    in_names = ["a3", "a2", "a1", "a0", "c1", "c0"]
    out_names = ["C3", "C2"]
    print(f"=== 1. SAT SYNTHESIS: L = 7 LIFT.populate(C[3], C[2]) ({len(ks)} care rows, 6 inputs) ===", flush=True)
    for k_and in (3, 4, 5, 6, 7):
        sol, sat, dt = solve_mc_bounded(X, Y, k_and, conf_limit=250000)
        print(f"  k={k_and}: sat={sat} ({dt:.2f}s)", flush=True)
        if sat is True:
            assert np.array_equal(eval_sol(sol, X), Y)
            print(fmt_sol(sol, in_names, out_names), flush=True)
            break

    # 2. Check L = 7 RECOVER(c1) on T_new ONLY (ONLY 5 or 6 bits of |T_new|!!)!
    print("\n=== 2. L = 7 T_new-ONLY RECOVER(c1) ARITHMETIC & SAT ===", flush=True)
    l6 = (Lo >> 6) & 1; l5 = (Lo >> 5) & 1
    a6 = mn >> 5  # 6 bits: 0..63!
    a5 = mn >> 6  # 5 bits: 0..31!
    # Check exact arithmetic:
    # For L=7: h(T) ≈ 1536 * (|T|/2048)^2 = 3 * |T|^2 / 8192!
    # C = (h(T) - L_out + 127) >> 7, C[1] = (C >> 1) & 1!
    # With a6 = |T_new| >> 5 (|T_new| ≈ 32*a6 + 16):
    #   h(T_new) ≈ 3 * (32*a6 + 16)^2 / 8192 = 3 * (2*a6 + 1)^2 / 32!
    #   Divide by 64 (units of l6 = 64, c0 = 128, c1 = 256):
    #   q2(a6) = (3*(2*a6 + 1)^2 + bias) >> 11  ->  c1 == ((q2(a6) - (l6 + 2*c0)) >> 2) & 1 !!
    b2 = l6 + 2 * c0
    for bias in range(600, 1400, 16):
        q2 = (3 * (2 * a6 + 1) ** 2 + bias) >> 11
        pred = ((q2 - b2) >> 2) & 1
        e = int(np.sum(pred != c1))
        if e <= 5:
            print(f"  a6+l6+c0 (8b!) `(3*(2*a6+1)^2 + {bias}) >> 11`: c1 errs = {e}!", flush=True)

    # Check a5 + l6 + l5 + c0 (8b!) with `q3(a5) = (3*(2*a5+1)^2 + bias) >> 8` -> `((q3 - (l5 + 2*l6 + 4*c0)) >> 3) & 1`!
    b3 = l5 + 2 * l6 + 4 * c0
    best5 = (10**9, 0)
    for bias in range(100, 500, 2):
        q3 = (3 * (2 * a5 + 1) ** 2 + bias) >> 8
        pred = ((q3 - b3) >> 3) & 1
        e = int(np.sum(pred != c1))
        if e < best5[0]: best5 = (e, bias)
    print(f"  a5+l6+l5+c0 (8b!) `(3*(2*a5+1)^2 + {best5[1]}) >> 8`: c1 errs = {best5[0]}!", flush=True)

    # Check SAT directly on L = 7 RECOVER(c1) [a6, l6, c0] (215 care rows, 8 inputs, 1 output)
    # Wait: even better, check `q2(a6) mod 8` (ONLY 3 bits on 6 inputs a6[0..5] = 64 rows!!)!
    valid6 = np.ones((64, 8), dtype=bool)
    for r in range(8):
        ok = (((r - b2) >> 2) & 1) == c1
        valid6[a6[~ok], r] = False
    print(f"  a6=0..63 valid r in 0..7: {int(np.sum(np.any(valid6, axis=1)))}/64 (min={valid6.sum(1).min()}, mean={valid6.sum(1).mean():.2f})!", flush=True)
    # Check `q3(a5) mod 16` (4 bits on ONLY 5 inputs a5[0..4] = 32 rows!!)!
    valid5 = np.ones((32, 16), dtype=bool)
    for r in range(16):
        ok = (((r - b3) >> 3) & 1) == c1
        valid5[a5[~ok], r] = False
    print(f"  a5=0..31 valid r in 0..15: {int(np.sum(np.any(valid5, axis=1)))}/32 (min={valid5.sum(1).min()}, mean={valid5.sum(1).mean():.2f})!", flush=True)

    # Check exact truncated formula on a6 = 8*U3 + V3 (U3 = 3b, V3 = 3b)!
    # 3*(16*U + 2*V + 1)^2 / 2048 = (24*U^2 + 6*U*V + 3*U + ...) / 64!
    # Wait: U3 is ONLY **3 BITS** (u2, u1, u0) -> U3^2 has ONLY 3 products!!
    U3 = a6 >> 3; V3 = a6 & 7
    u2 = (U3 >> 2) & 1; u1 = (U3 >> 1) & 1; u0 = U3 & 1
    v2 = (V3 >> 2) & 1; v1 = (V3 >> 1) & 1; v0 = V3 & 1
    for lbl, expr in [
        ("Full U3^2 + U3*V3 (3 + 9 = 12 prods)", 24*U3*U3 + 6*U3*V3 + 3*U3),
        ("Drop u0*V3, u1*v0 (3 + 5 = 8 prods)",  24*U3*U3 + 6*(4*u2*(4*v2+2*v1+v0) + 2*u1*(4*v2+2*v1)) + 3*U3),
        ("Drop u0*V3, u1*v0, u2*v0, u1*v1 (3 + 3 = 6 prods!)", 24*U3*U3 + 6*(4*u2*(4*v2+2*v1) + 2*u1*(4*v2)) + 3*U3),
        ("ONLY 3+2 = 5 prods (u2*(v2,v1))!",     24*U3*U3 + 6*(4*u2*(4*v2+2*v1)) + 3*U3),
    ]:
        best = (10**9, 0)
        for b64 in range(12, 80, 1):
            q2_t = (expr + b64) >> 6
            e = int(np.sum((((q2_t - b2) >> 2) & 1) != c1))
            if e < best[0]: best = (e, b64)
        print(f"  L7 RECOVER {lbl:52s}: errs={best[0]:5d} (b64={best[1]})", flush=True)


if __name__ == "__main__":
    main()
