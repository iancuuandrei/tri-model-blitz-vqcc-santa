# SPDX-License-Identifier: Apache-2.0
"""Exact multiplicative-complexity synthesis (XOR-AND circuits) of a partial Boolean function with pysat/CaDiCaL.

A circuit with K AND gates: gate j = A_j & B_j, where A_j and B_j are affine (constant + XOR of a subset of the
inputs and of the earlier gates). The output is affine in the inputs and all gates. Satisfiable for K means the
function (on its care set) has an XOR-AND circuit with K ANDs, i.e. K Toffolis to XOR it into a clean target.
"""
import itertools, sys, time
import numpy as np
from pysat.solvers import Solver
from pysat.card import CardEnc


class Enc:
    def __init__(self):
        self.n = 0
        self.cl = []

    def var(self):
        self.n += 1
        return self.n

    def xor_eq(self, lits, rhs_var=None, const=0):
        """Constrain XOR(lits) ^ const == rhs_var (or == 0 if rhs None) using a Tseitin chain."""
        acc = None
        for l in lits:
            if acc is None:
                acc = l
                continue
            t = self.var()
            # t = acc xor l
            self.cl += [[-t, acc, l], [-t, -acc, -l], [t, -acc, l], [t, acc, -l]]
            acc = t
        if rhs_var is None:
            if acc is None:
                if const:
                    self.cl.append([])  # unsat
                return
            self.cl.append([-acc] if const == 0 else [acc])
            return
        if acc is None:
            self.cl.append([-rhs_var] if const == 0 else [rhs_var])
            return
        if const:
            self.cl += [[rhs_var, acc], [-rhs_var, -acc]]
        else:
            self.cl += [[-rhs_var, acc], [rhs_var, -acc]]

    def and2(self, a, b):
        t = self.var()
        self.cl += [[-t, a], [-t, b], [t, -a, -b]]
        return t


def synth(rows, vals, K, nin, timeout=None, verbose=False):
    """rows: list of input tuples (0/1), vals: list of target bits. Returns circuit dict or None."""
    E = Enc()
    # structure variables
    A = [[E.var() for _ in range(nin + j + 1)] for j in range(K)]  # index 0 = const, 1..nin inputs, then gates
    B = [[E.var() for _ in range(nin + j + 1)] for j in range(K)]
    O = [E.var() for _ in range(nin + K + 1)]
    # symmetry breaking: each gate's A and B nonconstant-ish; output uses the last gate
    if K:
        E.cl.append([O[nin + K]])
    for j in range(K):
        # A_j lexicographically <= B_j is hard; at least require some nonconstant term in each side
        E.cl.append(A[j][1:])
        E.cl.append(B[j][1:])
        # every gate except the last is used later (by a gate or the output)
        if j < K - 1:
            uses = [A[jj][1 + nin + j] for jj in range(j + 1, K)] + [B[jj][1 + nin + j] for jj in range(j + 1, K)] + [O[1 + nin + j]]
            E.cl.append(uses)
    for r, v in zip(rows, vals):
        g = []
        for j in range(K):
            la, lb = [], []
            ca = A[j][0]
            cb = B[j][0]
            la.append(ca)
            lb.append(cb)
            for i in range(nin):
                if r[i]:
                    la.append(A[j][1 + i])
                    lb.append(B[j][1 + i])
            for l in range(j):
                la.append(E.and2(A[j][1 + nin + l], g[l]))
                lb.append(E.and2(B[j][1 + nin + l], g[l]))
            av = E.var(); bv = E.var()
            E.xor_eq(la, av)
            E.xor_eq(lb, bv)
            gv = E.and2(av, bv)
            g.append(gv)
        lo = [O[0]] + [O[1 + i] for i in range(nin) if r[i]] + [E.and2(O[1 + nin + l], g[l]) for l in range(K)]
        E.xor_eq(lo, None, const=v)
    s = Solver(name='cadical195', bootstrap_with=E.cl)
    t0 = time.time()
    ok = s.solve()
    if verbose:
        print(f'  K={K}: vars {E.n} clauses {len(E.cl)} -> {ok} ({time.time() - t0:.1f}s)', flush=True)
    if not ok:
        s.delete()
        return None
    m = set(l for l in s.get_model() if l > 0)
    s.delete()
    circ = dict(nin=nin, gates=[dict(A=[i for i, x in enumerate(A[j]) if x in m], B=[i for i, x in enumerate(B[j]) if x in m]) for j in range(K)],
                out=[i for i, x in enumerate(O) if x in m])
    return circ


def evaluate(circ, rows):
    nin = circ['nin']
    res = []
    for r in rows:
        vals = [1] + list(r)
        for g in circ['gates']:
            a = 0
            for i in g['A']:
                a ^= vals[i]
            b = 0
            for i in g['B']:
                b ^= vals[i]
            vals.append(a & b)
        o = 0
        for i in circ['out']:
            o ^= vals[i]
        res.append(o)
    return res


def minimize(rows, vals, nin, kmax=12, verbose=True):
    for K in range(0, kmax + 1):
        c = synth(rows, vals, K, nin, verbose=verbose)
        if c is not None:
            assert evaluate(c, rows) == list(vals)
            return K, c
    return None, None
