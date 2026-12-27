# SPDX-License-Identifier: Apache-2.0
"""Exact XAG synthesis with k AND gates (free XOR / NOT) by SAT (own code, PySAT).

f: dict {input tuple (0/1 ints, length n): output bit} (care set; everything else don't-care).
Gate i (i = 0..k-1): g_i = La_i AND Lb_i, L = c ^ XOR_j a_j x_j ^ XOR_{l<i} b_l g_l.
Output: y = c ^ XOR_j a_j x_j ^ XOR_l b_l g_l.
synth(f, n, k) -> circuit dict or None.  min_ands(f, n, kmax) -> (k, circuit).
evaluate(circ, xs) -> outputs (for checking).
"""
from __future__ import annotations

import itertools

from pysat.formula import IDPool
from pysat.solvers import Solver


def _xor_chain(clauses, pool, lits):
    """returns a literal equal to XOR of lits (list of ints), adding Tseitin clauses."""
    if not lits:
        return None
    cur = lits[0]
    for l in lits[1:]:
        v = pool.id()
        # v = cur xor l
        clauses += [[-v, cur, l], [-v, -cur, -l], [v, -cur, l], [v, cur, -l]]
        cur = v
    return cur


def _and_sel(clauses, pool, sel, val):
    """literal equal to sel AND val (val a literal or a python bool)."""
    if val is True:
        return sel
    if val is False:
        return None
    v = pool.id()
    clauses += [[-v, sel], [-v, val], [v, -sel, -val]]
    return v


def synth(f, n, k, time_limit=None, solver_name='cadical153'):
    pool = IDPool()
    clauses = []

    def lin_vars(nprev):
        c = pool.id()
        a = [pool.id() for _ in range(n)]
        b = [pool.id() for _ in range(nprev)]
        return c, a, b

    gates = [(lin_vars(i), lin_vars(i)) for i in range(k)]
    outv = lin_vars(k)
    # symmetry breaking light: nothing
    for xin, yv in f.items():
        gv = []
        for i in range(k):
            ins = []
            for (c, a, b) in gates[i]:
                terms = [c]
                for j in range(n):
                    if xin[j]:
                        terms.append(a[j])
                for l in range(i):
                    t = _and_sel(clauses, pool, b[l], gv[l])
                    if t is not None:
                        terms.append(t)
                ins.append(_xor_chain(clauses, pool, terms))
            g = pool.id()
            la, lb = ins
            clauses += [[-g, la], [-g, lb], [g, -la, -lb]]
            gv.append(g)
        c, a, b = outv
        terms = [c]
        for j in range(n):
            if xin[j]:
                terms.append(a[j])
        for l in range(k):
            t = _and_sel(clauses, pool, b[l], gv[l])
            if t is not None:
                terms.append(t)
        y = _xor_chain(clauses, pool, terms)
        clauses.append([y] if yv else [-y])
    with Solver(name=solver_name, bootstrap_with=clauses) as s:
        ok = s.solve()
        if not ok:
            return None
        model = set(l for l in s.get_model() if l > 0)

    def rd(lv):
        c, a, b = lv
        return dict(c=int(c in model), a=[int(x in model) for x in a], b=[int(x in model) for x in b])
    circ = dict(n=n, k=k, gates=[(rd(g[0]), rd(g[1])) for g in gates], out=rd(outv))
    return circ


def evaluate(circ, xin):
    n, k = circ['n'], circ['k']
    gv = []

    def lv(L):
        v = L['c']
        for j in range(n):
            v ^= L['a'][j] & xin[j]
        for l, bl in enumerate(L['b']):
            v ^= bl & gv[l]
        return v
    for (La, Lb) in circ['gates']:
        gv.append(lv(La) & lv(Lb))
    return lv(circ['out'])


def min_ands(f, n, kmax=8, verbose=False):
    # linear?
    for k in range(0, kmax + 1):
        c = synth(f, n, k)
        if verbose:
            print(f'  k={k}: {"SAT" if c else "UNSAT"}', flush=True)
        if c is not None:
            assert all(evaluate(c, x) == y for x, y in f.items())
            return k, c
    return None, None
