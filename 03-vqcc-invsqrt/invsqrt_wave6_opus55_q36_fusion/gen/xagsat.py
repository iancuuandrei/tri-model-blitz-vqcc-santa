# SPDX-License-Identifier: Apache-2.0
"""Exact XOR-AND-graph synthesis by SAT (own encoding, PySAT).

A program is a list of AND gates; each gate multiplies two affine forms of the inputs and of the
earlier gates. Outputs are affine forms (constant allowed). This is the standard multiplicative
complexity model: XOR and NOT are free, each AND costs one Toffoli (compute) and is erased by a
measurement. synth(pats, n, m, k) returns a program in the format used by program.via, or None.
pats: {input tuple: output tuple} on the care set only.
"""

import itertools
from pysat.formula import IDPool
from pysat.solvers import Solver


def blocks_of(k):
    out = []
    g = 0
    while k - g > 3:
        out.append([g, g + 1])
        g += 2
    out.append(list(range(g, k)))
    return out


def synth(pats, n, m, k, solver="cadical153", budget=None, points=None, chain=False, blocks=False, maxlits=None):
    pool = IDPool()
    cls = []
    T = pool.id("T")
    cls.append([T])

    def xor2(a, b):
        c = pool.id()
        cls.extend([[-a, -b, -c], [a, b, -c], [a, -b, c], [-a, b, c]])
        return c

    def and2(a, b):
        c = pool.id()
        cls.extend([[-c, a], [-c, b], [c, -a, -b]])
        return c

    def xor_list(lits):
        lits = [l for l in lits if l is not None]
        if not lits:
            return -T
        acc = lits[0]
        for x in lits[1:]:
            acc = xor2(acc, x)
        return acc

    # selection variables
    sel = {}
    for g in range(k):
        for side in (0, 1):
            for j in range(n + g):
                sel[(g, side, j)] = pool.id(("s", g, side, j))
    out = {}
    for o in range(m):
        for j in range(-1, n + k):
            out[(o, j)] = pool.id(("o", o, j))
    # symmetry breaking: left uses a lower pivot than right; forms non-empty
    for g in range(k):
        for side in (0, 1):
            cls.append([sel[(g, side, j)] for j in range(n + g)])
        # lexicographic: the highest selected index of the left form < highest of the right form
        # (weak form: if right selects nothing above j then left selects nothing at or above j)
        for j in range(n + g):
            above_r = [sel[(g, 1, jj)] for jj in range(j, n + g)]
            # if left selects j then right selects something >= j+1 ... use: left_j -> OR_{jj>j} right_jj
            cls.append([-sel[(g, 0, j)]] + [sel[(g, 1, jj)] for jj in range(j + 1, n + g)])
    # every gate used later or in an output (no dead gates)
    for g in range(k):
        users = [out[(o, n + g)] for o in range(m)]
        for h in range(g + 1, k):
            users += [sel[(h, s, n + g)] for s in (0, 1)]
        cls.append(users)
    if chain:
        # schedulable with two temporaries (with recomputation): gate g reads at most gate g-1,
        # the final gate (computed straight into the target) at most gates k-2 and k-1.
        for g in range(k):
            allowed = {g - 1} if g < k - 1 else {k - 2, k - 3}
            for j in range(g):
                if j not in allowed:
                    cls.append([-sel[(g, 0, n + j)]])
                    cls.append([-sel[(g, 1, n + j)]])
    if blocks:
        # independent blocks: pairs (b reads a) and a final block of up to three (c reads a, b);
        # schedulable with two temporaries at exactly k ANDs
        allowed = {g: set() for g in range(k)}
        for blk in blocks_of(k):
            for pos, g in enumerate(blk):
                allowed[g] = set(blk[:pos])
        for g in range(k):
            for j in range(g):
                if j not in allowed[g]:
                    cls.append([-sel[(g, 0, n + j)]])
                    cls.append([-sel[(g, 1, n + j)]])
    if maxlits is not None:
        from pysat.card import CardEnc, EncType
        for g in range(k):
            for side in (0, 1):
                lits = [sel[(g, side, j)] for j in range(n + g)]
                enc = CardEnc.atmost(lits=lits, bound=maxlits, top_id=pool.top, encoding=EncType.seqcounter)
                pool.occupy(pool.top + 1, enc.nv)
                pool.top = max(pool.top, enc.nv)
                cls.extend(enc.clauses)
    keys = list(pats) if points is None else points
    for p in keys:
        ys = pats[p]
        vals = [T if b else -T for b in p]
        for g in range(k):
            sides = []
            for side in (0, 1):
                lits = []
                for j in range(n):
                    if p[j]:
                        lits.append(sel[(g, side, j)])
                for j in range(g):
                    lits.append(and2(sel[(g, side, n + j)], vals[n + j]))
                sides.append(xor_list(lits))
            vals.append(and2(sides[0], sides[1]))
        for o in range(m):
            lits = [out[(o, -1)]]
            for j in range(n):
                if p[j]:
                    lits.append(out[(o, j)])
            for j in range(k):
                lits.append(and2(out[(o, n + j)], vals[n + j]))
            r = xor_list(lits)
            cls.append([r] if ys[o] else [-r])
    with Solver(name=solver, bootstrap_with=cls) as s:
        if budget is not None:
            s.conf_budget(budget)
            ok = s.solve_limited()
        else:
            ok = s.solve()
        if not ok:
            return None if ok is False else "unknown"
        mdl = set(l for l in s.get_model() if l > 0)
    prog = dict(gates=[], outputs=[])
    for g in range(k):
        prog["gates"].append(
            dict(left=[j for j in range(n + g) if sel[(g, 0, j)] in mdl],
                 right=[j for j in range(n + g) if sel[(g, 1, j)] in mdl])
        )
    for o in range(m):
        prog["outputs"].append([j for j in range(-1, n + k) if out[(o, j)] in mdl])
    return prog


def evaluate(prog, p):
    vals = list(p)
    for g in prog["gates"]:
        a = 0
        for j in g["left"]:
            a ^= vals[j]
        b = 0
        for j in g["right"]:
            b ^= vals[j]
        vals.append(a & b)
    res = []
    for lst in prog["outputs"]:
        o = 0
        for j in lst:
            o ^= 1 if j == -1 else vals[j]
        res.append(o)
    return tuple(res)


def check(prog, pats):
    return all(evaluate(prog, p) == y for p, y in pats.items())


def normalize(prog, n):
    """Rewrite gates whose factors are nested (L subset of R or R subset of L) into disjoint-carrier form:
    L (L xor R') = L xor L R', so the gate becomes L R' and every later reference absorbs L."""
    gates = [dict(left=list(g["left"]), right=list(g["right"])) for g in prog["gates"]]
    outputs = [list(o) for o in prog["outputs"]]
    for gi, g in enumerate(gates):
        L, R = set(g["left"]), set(g["right"])
        add = None
        if L <= R:
            add = L
            R = R - L
        elif R <= L:
            add = R
            L = L - R
        if add is None:
            continue
        assert L and R, "degenerate gate"
        g["left"], g["right"] = sorted(L), sorted(R)
        ref = n + gi

        def fix(lst):
            s = set(lst)
            if ref in s:
                s ^= add
            return sorted(s)

        for h in gates[gi + 1:]:
            h["left"] = fix(h["left"])
            h["right"] = fix(h["right"])
        outputs = [fix(o) for o in outputs]
    out = dict(gates=gates, outputs=outputs)
    return out
