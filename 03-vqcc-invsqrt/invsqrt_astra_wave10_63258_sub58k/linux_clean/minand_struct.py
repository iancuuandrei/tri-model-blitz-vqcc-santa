# SPDX-License-Identifier: Apache-2.0
"""Min-AND CEGAR synthesis (encoding adapted from vendor/invsqrt_fk_minand_sb.py, Apache-2.0, ThemBones
lineage) with an extra structural restriction: gate t may read only the earlier gates in allowed[t].
Block structures (pairs plus a final triple) are schedulable with two temporaries at one Toffoli per AND."""
import json
import sys
import time
from pysat.formula import IDPool
from pysat.solvers import Solver


def blocks_allowed(k):
    out, g = [], 0
    while k - g > 3:
        out.append([g, g + 1])
        g += 2
    out.append(list(range(g, k)))
    allowed = {}
    for blk in out:
        for pos, t in enumerate(blk):
            allowed[t] = set(blk[:pos])
    return allowed


def encode(pats, n, m, k, ret_rows=False, allowed=None):
    pool = IDPool()
    cls = []
    T = pool.id("T")
    cls.append([T])
    F = -T

    def xor2(a, b):
        c = pool.id()
        cls.extend([[-a, -b, -c], [a, b, -c], [a, -b, c], [-a, b, c]])
        return c

    def and2(a, b):
        c = pool.id()
        cls.extend([[-c, a], [-c, b], [c, -a, -b]])
        return c

    def xor_list(lits):
        if not lits:
            return F
        acc = lits[0]
        for x in lits[1:]:
            acc = xor2(acc, x)
        return acc
    coef = {}
    for t in range(k):
        for side in "LR":
            for j in range(n + t):                   # no constant (reduction 1)
                coef[(t, side, j)] = pool.id(("c", t, side, j))
    for o in range(m):
        for j in range(1 + n + k):
            coef[("o", o, j)] = pool.id(("o", o, j))
    if allowed is not None:
        # structural restriction: gate t may read only the earlier gates in allowed[t]
        for t in range(k):
            for s in range(t):
                if s not in allowed[t]:
                    for side in "LR":
                        cls.append([-coef[(t, side, n + s)]])
    # reduction 2: reduced echelon pair per gate
    for t in range(k):
        M = n + t
        piv = {}
        for side in "LR":
            seen = None                              # literal: some 1 strictly before j
            for j in range(M):
                x = coef[(t, side, j)]
                p = pool.id(("p", t, side, j))
                # p <-> x & ~seen
                if seen is None:
                    cls.extend([[-p, x], [p, -x]])
                else:
                    cls.extend([[-p, x], [-p, -seen], [p, -x, seen]])
                ns = pool.id(("s", t, side, j))      # ns <-> seen | x
                if seen is None:
                    cls.extend([[-ns, x], [ns, -x]])
                else:
                    cls.extend([[-ns, seen, x], [ns, -seen], [ns, -x]])
                seen = ns
                piv[(side, j)] = p
            cls.append([seen])                       # non-zero
        sL = None
        for j in range(M):
            pl, pr = piv[("L", j)], piv[("R", j)]
            # pivot(R) > pivot(L): pr -> some pl before j
            if sL is None:
                cls.append([-pr])
            else:
                cls.append([-pr, sL])
            cls.append([-pl, -coef[(t, "R", j)]])    # R zero at L's pivot
            cls.append([-pr, -coef[(t, "L", j)]])    # L zero at R's pivot
            nsl = pool.id(("sl", t, j))
            if sL is None:
                cls.extend([[-nsl, pl], [nsl, -pl]])
            else:
                cls.extend([[-nsl, sL, pl], [nsl, -sL], [nsl, -pl]])
            sL = nsl
    def row_clauses(p, ys):
        start = len(cls)
        g = []
        for t in range(k):
            vals = []
            for side in "LR":
                terms = [coef[(t, side, i)] for i in range(n) if p[i]]
                terms += [and2(coef[(t, side, n + s)], g[s]) for s in range(t)]
                vals.append(xor_list(terms))
            g.append(and2(vals[0], vals[1]))
        for o in range(m):
            terms = [coef[("o", o, 0)]] + [coef[("o", o, 1 + i)] for i in range(n) if p[i]]
            terms += [and2(coef[("o", o, 1 + n + s)], g[s]) for s in range(k)]
            v = xor_list(terms)
            cls.append([v] if ys[o] else [-v])
        out = cls[start:]
        del cls[start:]
        return out
    if ret_rows:
        return cls, coef, row_clauses
    for p, ys in pats.items():
        cls.extend(row_clauses(p, ys))
    return cls, coef


def evaluate(prog, n, p):
    vals = list(p)
    for g in prog["gates"]:
        a = 0
        for j in g["left"]:
            a ^= vals[j]
        b = 0
        for j in g["right"]:
            b ^= vals[j]
        vals.append(a & b)
    outs = []
    for lst in prog["outputs"]:
        o = 0
        for j in lst:
            o ^= 1 if j == -1 else vals[j]
        outs.append(o)
    return tuple(outs)


def extract(mdl, coef, n, m, k):
    prog = dict(gates=[], outputs=[])
    for t in range(k):
        sides = [[j for j in range(n + t) if coef[(t, side, j)] in mdl] for side in "LR"]
        prog["gates"].append(dict(left=sides[0], right=sides[1]))
    for o in range(m):
        lst = ([-1] if coef[("o", o, 0)] in mdl else [])
        lst += [i for i in range(n) if coef[("o", o, 1 + i)] in mdl]
        lst += [n + s_ for s_ in range(k) if coef[("o", o, 1 + n + s_)] in mdl]
        prog["outputs"].append(lst)
    return prog


def solve_cegar(pats, n, m, k, solver, start=24, add=8, seed=1, allowed=None):
    """Counterexample-guided: rows are added incrementally; UNSAT on a subset is UNSAT on all rows."""
    import random
    rnd = random.Random(seed)
    keys = list(pats)
    rnd.shuffle(keys)
    base, coef, row_clauses = encode(pats, n, m, k, ret_rows=True, allowed=allowed)
    used = set()
    with Solver(name=solver, bootstrap_with=base) as s:
        for p in keys[:start]:
            s.append_formula(row_clauses(p, pats[p])); used.add(p)
        while True:
            if not s.solve():
                return None, len(used)
            mdl = set(l for l in s.get_model() if l > 0)
            prog = extract(mdl, coef, n, m, k)
            bad = [p for p in keys if p not in used and evaluate(prog, n, p) != pats[p]]
            if not bad:
                return prog, len(used)
            for p in bad[:add]:
                s.append_formula(row_clauses(p, pats[p])); used.add(p)


