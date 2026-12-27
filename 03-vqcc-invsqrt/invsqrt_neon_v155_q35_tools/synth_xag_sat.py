#!/usr/bin/env python3
"""synth_xag_sat.py — Clean-from-Source Apache-2.0 CaDiCaL SAT XAG Synthesizer for Partial Boolean Functions!

Given truth-table samples (X: (M, n) uint8, y: (M,) uint8), finds minimum-AND XOR-AND circuits (XAG)
with optional structural constraints:
  - mode='depth2': depth-2 XAG (gates 0..r-2 are depth-1 linear*linear; gate r-1 may read gates 0..r-2 on L, linear on R -> r Tof at budget=1!)
  - mode='pebble1': every gate's R input is strictly linear in primary inputs (zero 4x recursion!)
  - mode='general': unrestricted minimum-AND XAG

Outputs JSON compatible with bool_opt.py / emit_prog_1out:
  {"inputs": [...], "gates": [{"left": [...], "right": [...]}, ...], "outputs": [[...]]}
"""
import json
import sys
import time
import numpy as np
from pysat.solvers import Solver


def _pick_solver():
    for name in ("cadical195", "cadical153", "g4", "m22"):
        try:
            with Solver(name=name) as s:
                s.add_clause([1])
                if s.solve():
                    return name
        except Exception:
            continue
    raise RuntimeError("No pysat solver available!")


def _add_xor_eq(cnf, out_v, lits, next_var):
    """Add Tseitin clauses enforcing out_v == XOR(lits) (where lits is list of positive var ids).
    Returns updated next_var."""
    if not lits:
        cnf.append([-out_v])
        return next_var
    if len(lits) == 1:
        a = lits[0]
        cnf.append([-out_v, a])
        cnf.append([out_v, -a])
        return next_var
    cur = lits[0]
    for idx in range(1, len(lits)):
        b = lits[idx]
        if idx == len(lits) - 1:
            t = out_v
        else:
            t = next_var
            next_var += 1
        # t == cur ^ b
        cnf.append([-t, -cur, -b])
        cnf.append([-t, cur, b])
        cnf.append([t, -cur, b])
        cnf.append([t, cur, -b])
        cur = t
    return next_var


def synth_xag(X, y, max_r=8, mode="pebble1", timeout_s=30.0, solver_name=None):
    """Synthesize minimum-AND XAG matching y[p] on all rows X[p] (M x n uint8).
    Returns dict {"gates": [...], "outputs": [...]} or None."""
    X = np.asarray(X, dtype=np.uint8)
    y = np.asarray(y, dtype=np.uint8)
    M, n = X.shape
    if solver_name is None:
        solver_name = _pick_solver()

    # Check r = 0 (purely affine!) first via GF(2) elimination
    aug = np.hstack([X, np.ones((M, 1), dtype=np.uint8), y[:, None]]).copy()
    piv = []
    row = 0
    for col in range(n + 1):
        hits = np.nonzero(aug[row:, col])[0]
        if len(hits) == 0:
            continue
        p = row + hits[0]
        if p != row:
            aug[[row, p]] = aug[[p, row]]
        other = np.nonzero(aug[:, col])[0]
        other = other[other != row]
        aug[other] ^= aug[row]
        piv.append(col)
        row += 1
        if row == M:
            break
    if not aug[row:, -1].any():
        sol = np.zeros(n + 1, dtype=np.uint8)
        for i, col in enumerate(piv):
            sol[col] = aug[i, -1]
        out_form = [j for j in range(n) if sol[j]] + ([-1] if sol[n] else [])
        return {"gates": [], "outputs": [out_form]}

    # Check r = 1..max_r via SAT
    t_start = time.time()
    for r in range(1, max_r + 1):
        if time.time() - t_start > timeout_s:
            break
        cnf = []
        nv = 1
        # Allocate selector vars:
        # L_c[g], R_c[g] for constant 1; L[g][j], R[g][j] for j in 0..n+g-1
        L_c = []; R_c = []; L = []; R = []
        for g in range(r):
            L_c.append(nv); nv += 1
            R_c.append(nv); nv += 1
            lg = []; rg = []
            for j in range(n + g):
                lg.append(nv); nv += 1
                rg.append(nv); nv += 1
            L.append(lg); R.append(rg)
            # Structural mode constraints!
            if mode == "pebble1":
                for j in range(n, n + g):
                    cnf.append([-rg[j]])  # R is strictly linear in primary inputs!
            elif mode == "depth2":
                for j in range(n, n + g):
                    cnf.append([-rg[j]])  # R strictly linear!
                if g < r - 1:
                    for j in range(n, n + g):
                        cnf.append([-lg[j]])  # gates 0..r-2 strictly depth-1!
            elif mode == "depth1":
                for j in range(n, n + g):
                    cnf.append([-lg[j]])
                    cnf.append([-rg[j]])
            # Symmetry breaking: gate g must be nontrivial (at least one non-const var in L and R)
            cnf.append(lg)
            cnf.append(rg)

        # Output selectors: O_c, O[0..n+r-1]
        O_c = nv; nv += 1
        O = [nv + j for j in range(n + r)]; nv += n + r

        # Per-pattern evaluation constraints
        for p in range(M):
            xp = X[p]
            g_val = []
            for g in range(r):
                # Left input = L_c[g] ^ XOR_{j<n, xp[j]==1} L[g][j] ^ XOR_{j>=n} (L[g][j] & g_val[j-n])
                l_terms = [L_c[g]] + [L[g][j] for j in range(n) if xp[j]]
                r_terms = [R_c[g]] + [R[g][j] for j in range(n) if xp[j]]
                for k_prev in range(g):
                    j = n + k_prev
                    if not (mode == "depth1" or (mode == "depth2" and g < r - 1)):
                        t = nv; nv += 1
                        a, b = L[g][j], g_val[k_prev]
                        cnf.append([-t, a]); cnf.append([-t, b]); cnf.append([t, -a, -b])
                        l_terms.append(t)
                    if mode == "general":
                        t = nv; nv += 1
                        a, b = R[g][j], g_val[k_prev]
                        cnf.append([-t, a]); cnf.append([-t, b]); cnf.append([t, -a, -b])
                        r_terms.append(t)
                lv = nv; nv += 1
                nv = _add_xor_eq(cnf, lv, l_terms, nv)
                rv = nv; nv += 1
                nv = _add_xor_eq(cnf, rv, r_terms, nv)
                gv = nv; nv += 1
                cnf.append([-gv, lv]); cnf.append([-gv, rv]); cnf.append([gv, -lv, -rv])
                g_val.append(gv)
            # Output = O_c ^ XOR_{j<n, xp[j]==1} O[j] ^ XOR_{k<r} (O[n+k] & g_val[k]) == y[p]
            o_terms = [O_c] + [O[j] for j in range(n) if xp[j]]
            for k_prev in range(r):
                t = nv; nv += 1
                a, b = O[n + k_prev], g_val[k_prev]
                cnf.append([-t, a]); cnf.append([-t, b]); cnf.append([t, -a, -b])
                o_terms.append(t)
            ov = nv; nv += 1
            nv = _add_xor_eq(cnf, ov, o_terms, nv)
            cnf.append([ov] if y[p] else [-ov])

        with Solver(name=solver_name, bootstrap_with=cnf) as s:
            if s.solve():
                model = set(s.get_model())
                gates = []
                for g in range(r):
                    lf = ([-1] if L_c[g] in model else []) + [j for j in range(n + g) if L[g][j] in model]
                    rf = ([-1] if R_c[g] in model else []) + [j for j in range(n + g) if R[g][j] in model]
                    gates.append({"left": lf, "right": rf})
                of = ([-1] if O_c in model else []) + [j for j in range(n + r) if O[j] in model]
                prog = {"gates": gates, "outputs": [of]}
                # Verify 100% exact on X, y!
                assert verify_xag(prog, X, y) == 0
                return prog
    return None


def verify_xag(prog, X, y):
    X = np.asarray(X, dtype=np.uint8)
    y = np.asarray(y, dtype=np.uint8)
    M, n = X.shape
    vals = [X[:, j].copy() for j in range(n)]
    for gt in prog["gates"]:
        lv = np.zeros(M, dtype=np.uint8)
        for j in gt["left"]:
            if j == -1: lv ^= 1
            else: lv ^= vals[j]
        rv = np.zeros(M, dtype=np.uint8)
        for j in gt["right"]:
            if j == -1: rv ^= 1
            else: rv ^= vals[j]
        vals.append(lv & rv)
    out = np.zeros(M, dtype=np.uint8)
    for j in prog["outputs"][0]:
        if j == -1: out ^= 1
        else: out ^= vals[j]
    return int(np.count_nonzero(out != y))


if __name__ == "__main__":
    # Quick smoke test on 4-bit AND & majority
    xs = np.arange(16, dtype=np.uint8)
    X = np.column_stack([(xs >> b) & 1 for b in range(4)])
    y_and4 = (xs == 15).astype(np.uint8)
    t0 = time.time()
    p = synth_xag(X, y_and4, max_r=4, mode="pebble1")
    print(f"4-bit AND pebble1: {len(p['gates'])} ANDs in {time.time()-t0:.2f}s -> {p}", flush=True)
    y_maj = ((X.sum(axis=1) >= 3)).astype(np.uint8)
    t0 = time.time()
    p2 = synth_xag(X, y_maj, max_r=5, mode="depth2")
    print(f"4-bit >=3 depth2: {len(p2['gates'])} ANDs in {time.time()-t0:.2f}s -> {p2}", flush=True)
