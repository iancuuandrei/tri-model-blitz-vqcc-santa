# SPDX-License-Identifier: Apache-2.0
"""DAG schedule and emission excerpt of invsqrt_fw_chiprog. See NOTICE."""
import heapq
def _deps(prog, n):
    out = []
    for g in prog["gates"]:
        out.append(sorted({x - n for x in g["left"] + g["right"] if x >= n}))
    return out


def schedule(prog, n, budget, zero_outs=False):
    """Dijkstra over (live temps, contributed gates): returns (cost, actions) or None. Actions: ("C", g) compute into
    a temp, ("E", g) erase, ("O", g) XOR live g into its outputs, ("D", g) CCX g straight into each of its outputs.
    zero_outs: the outputs start at 0, so a gate that IS an output (output = that gate alone) may be computed into
    the output wire ("S", g: no temporary; it stays live there and is never erased)."""
    if zero_outs:
        return _schedule_store(prog, n, budget)
    G = len(prog["gates"])
    deps = _deps(prog, n)
    users = [set() for _ in range(G)]
    for g, d in enumerate(deps):
        for x in d:
            users[x].add(g)
    outs_of = [set() for _ in range(G)]
    for k, lst in enumerate(prog["outputs"]):
        for x in lst:
            if x >= n:
                outs_of[x - n].add(k)
    need = frozenset(g for g in range(G) if outs_of[g])
    start = (frozenset(), frozenset())
    dist = {start: 0}
    prev = {}
    pq = [(0, 0, start)]
    tie = 0
    while pq:
        d, _, st = heapq.heappop(pq)
        if d != dist.get(st):
            continue
        live, done = st
        if not live and done == need:
            acts = []
            while st != start:
                st, a = prev[st]
                acts.append(a)
            return d, acts[::-1]
        moves = []
        for g in range(G):
            ok = all(x in live for x in deps[g])
            if g in live:
                if ok:
                    moves.append(((live - {g}, done), 0, ("E", g)))
                if g in need and g not in done:
                    moves.append(((live, done | {g}), 0, ("O", g)))
            elif ok:
                if len(live) < budget:
                    moves.append(((live | {g}, done), 1, ("C", g)))
                if g in need and g not in done and not users[g]:
                    moves.append(((live, done | {g}), len(outs_of[g]), ("D", g)))
        for nst, w, a in moves:
            nd = d + w
            if nd < dist.get(nst, 10 ** 9):
                dist[nst] = nd
                prev[nst] = (st, a)
                tie += 1
                heapq.heappush(pq, (nd, tie, nst))
    return None


def _schedule_store(prog, n, budget):
    """schedule() with output storage (outputs start at 0)."""
    G = len(prog["gates"])
    deps = _deps(prog, n)
    users = [set() for _ in range(G)]
    for g, d in enumerate(deps):
        for x in d:
            users[x].add(g)
    outs_of = [set() for _ in range(G)]
    store_of = {}
    for k, lst in enumerate(prog["outputs"]):
        for x in lst:
            if x >= n:
                outs_of[x - n].add(k)
        if len(lst) == 1 and lst[0] >= n and lst[0] - n not in store_of:
            store_of[lst[0] - n] = k
    need = frozenset(g for g in range(G) if outs_of[g])
    start = (frozenset(), frozenset(), frozenset())       # live temps, done contributions, stored gates
    dist = {start: 0}
    prev = {}
    pq = [(0, 0, start)]
    tie = 0
    while pq:
        d, _, st = heapq.heappop(pq)
        if d != dist.get(st):
            continue
        live, done, stored = st
        avail = live | stored
        if not live and done == need:
            acts = []
            while st != start:
                st, a = prev[st]
                acts.append(a)
            return d, acts[::-1]
        moves = []
        for g in range(G):
            ok = all(x in avail for x in deps[g])
            if g in live:
                if ok:
                    moves.append(((live - {g}, done, stored), 0, ("E", g)))
                if g in need and g not in done:
                    moves.append(((live, done | {g}, stored), 0, ("O", g)))
            elif g in stored:
                if g not in done:                          # XOR the stored gate into its other outputs
                    moves.append(((live, done | {g}, stored), 0, ("O", g)))
            elif ok:
                if len(live) < budget:
                    moves.append(((live | {g}, done, stored), 1, ("C", g)))
                if g in store_of and g not in done:        # output k is exactly g: compute it into that wire
                    k = store_of[g]
                    fin = done | {g} if not (outs_of[g] - {k}) else done
                    moves.append(((live, fin, stored | {g}), 1, ("S", g)))
                if g in need and g not in done and not users[g]:
                    moves.append(((live, done | {g}, stored), len(outs_of[g]), ("D", g)))
        for nst, w, a in moves:
            nd = d + w
            if nd < dist.get(nst, 10 ** 9):
                dist[nst] = nd
                prev[nst] = (st, a)
                tie += 1
                heapq.heappush(pq, (nd, tie, nst))
    return None


def schedule_acc(prog, n, budget, cost_cap=40):
    """outputs start at 0 and serve as storage: a gate that is a term of output k may be computed into k while k is
    still zero ("S"), or copied there by CNOT ("O"), and is readable from k until another term is XORed into k.
    Actions: ("C", g) temp, ("E", g) erase temp, ("S", g, k), ("O", g, k), ("D", g, k) CCX into k. Returns
    (cost, actions) or None. The exact uncompute is the kit's mirror of the emission (see emit_acc_uncompute)."""
    G = len(prog["gates"])
    deps = _deps(prog, n)
    nout = len(prog["outputs"])
    terms = [frozenset(x - n for x in lst if x >= n) for lst in prog["outputs"]]
    need = frozenset((g, k) for k in range(nout) for g in terms[k])
    start = (frozenset(), tuple([-1] * nout), frozenset())

    def h(st):                                     # admissible: every pending gate not available costs >= 1
        live_, ost_, done_ = st
        av = live_ | {x for x in ost_ if x >= 0}
        return len({g for (g, k) in need - done_} - av)

    dist = {start: 0}
    prev = {}
    pq = [(h(start), 0, start)]
    tie = 0
    while pq:
        f, _, st = heapq.heappop(pq)
        d = dist.get(st)
        if d is None or f != d + h(st) or d > cost_cap:
            continue
        live, ost, done = st
        if not live and done == need:
            acts = []
            while st != start:
                st, a = prev[st]
                acts.append(a)
            return d, acts[::-1]
        held = {g for g in ost if g >= 0}
        avail = live | held
        moves = []
        for g in range(G):
            ok = all(x in avail for x in deps[g])
            if g in live and ok:
                moves.append(((live - {g}, ost, done), 0, ("E", g)))
            if g in avail:
                for k in range(nout):
                    if g in terms[k] and (g, k) not in done:
                        o2 = list(ost)
                        o2[k] = g if ost[k] == -1 else -2
                        moves.append(((live, tuple(o2), done | {(g, k)}), 0, ("O", g, k)))
            elif ok:
                if len(live) < budget:
                    moves.append(((live | {g}, ost, done), 1, ("C", g)))
                for k in range(nout):
                    if g in terms[k] and (g, k) not in done:
                        o2 = list(ost)
                        if ost[k] == -1:
                            o2[k] = g
                            moves.append(((live, tuple(o2), done | {(g, k)}), 1, ("S", g, k)))
                        if ost[k] >= 0 and ost[k] in deps[g] and ost[k] not in live:
                            continue                       # its factor is read from wire k: no CCX into k
                        o3 = list(ost)
                        o3[k] = g if ost[k] == -1 else -2
                        moves.append(((live, tuple(o3), done | {(g, k)}), 1, ("D", g, k)))
        for nst, w, a in moves:
            nd = d + w
            if nd < dist.get(nst, 10 ** 9) and nd <= cost_cap:
                dist[nst] = nd
                prev[nst] = (st, a)
                tie += 1
                heapq.heappush(pq, (nd + h(nst), tie, nst))
    return None


def emit_acc(c, prog, ins, outs, budget, sched=None):
    """emit with schedule_acc (outputs must be zero here)."""
    n = len(ins)
    if sched is None:
        sched = schedule_acc(prog, n, budget)
    assert sched is not None, "no schedule within %d temporaries" % budget
    cost, acts = sched
    locs = {}                                       # gate -> wires holding exactly it (temps first)
    held_by = {}                                    # output index -> gate it holds exactly (while not mixed)
    temp_of = {}

    def w(x):
        if x < n:
            return ins[x]
        g_ = x - n
        return temp_of[g_] if g_ in temp_of else next(iter(locs[g_]))

    def factors(g):
        L, R = prog["gates"][g]["left"], prog["gates"][g]["right"]
        cl = next(x for x in L if x not in R)
        cr = next(x for x in R if x not in L)
        return L, R, cl, cr

    def form(lst, car):
        for x in lst:
            if x != car:
                c.cx(w(x), w(car))

    def touch(k, g_new):                           # output k receives a term: it holds g_new only if it was zero
        old = held_by.pop(k, None)
        if old is not None:
            locs[old].discard(outs[k])
            if not locs[old]:
                del locs[old]
        if g_new is not None:
            held_by[k] = g_new
            locs.setdefault(g_new, set()).add(outs[k])

    zero = set(range(len(outs)))
    for a in acts:
        g = a[1]
        L, R, cl, cr = factors(g)
        if a[0] == "O":
            k = a[2]
            c.cx(w(n + g), outs[k])
            touch(k, g if k in zero else None)
            zero.discard(k)
            continue
        form(L, cl)
        form(R, cr)
        if a[0] == "C":
            t = c.alloc(1)[0]
            c.and_compute(w(cl), w(cr), t)
            temp_of[g] = t
            locs.setdefault(g, set()).add(t)
        elif a[0] == "E":
            t = temp_of.pop(g)
            c.and_erase(w(cl), w(cr), t)
            locs[g].discard(t)
            if not locs[g]:
                del locs[g]
        elif a[0] == "S":
            k = a[2]
            c.and_compute(w(cl), w(cr), outs[k])
            touch(k, g)
            zero.discard(k)
        else:                                       # "D"
            k = a[2]
            c.ccx(w(cl), w(cr), outs[k])
            touch(k, g if k in zero else None)
            zero.discard(k)
        form(R, cr)
        form(L, cl)
    for k, lst in enumerate(prog["outputs"]):       # input and constant parts
        for x in lst:
            if x == -1:
                c.x(outs[k])
            elif x < n:
                c.cx(ins[x], outs[k])
    assert not temp_of, "temporaries left"
    return cost


def emit_acc_uncompute(c, prog, ins, outs, budget, sched=None):
    """exact inverse of emit_acc (outputs hold the program's values): the kit's mirror of a scratch emission."""
    save = c.ops
    c.ops = []
    k = emit_acc(c, prog, ins, outs, budget, sched)
    fwd = c.ops
    c.ops = save
    c.ops.extend(type(c).mirror(fwd))
    return sum(1 for o in fwd if o[0] in ("ANDE", "CCX"))


def emit(c, prog, ins, outs, budget, sched=None):
    n = len(ins)
    if sched is None:
        sched = schedule(prog, n, budget)
    assert sched is not None, "no schedule within %d temporaries" % budget
    cost, acts = sched
    wire = {}

    def w(x):
        return ins[x] if x < n else wire[x - n]

    def factors(g):
        L, R = prog["gates"][g]["left"], prog["gates"][g]["right"]
        cl = next(x for x in L if x not in R)
        cr = next(x for x in R if x not in L)
        return L, R, cl, cr

    def form(lst, car):
        for x in lst:
            if x != car:
                c.cx(w(x), w(car))

    stored = set()
    for a, g in acts:
        L, R, cl, cr = factors(g)
        if a in ("C", "E", "D", "S"):
            form(L, cl)
            form(R, cr)
            if a == "C":
                t = c.alloc(1)[0]
                c.and_compute(w(cl), w(cr), t)
                wire[g] = t
            elif a == "S":                          # the output that IS this gate (zero now) holds it
                k = next(k for k, lst in enumerate(prog["outputs"]) if lst == [n + g])
                c.and_compute(w(cl), w(cr), outs[k])
                wire[g] = outs[k]
                stored.add(g)
            elif a == "E":
                c.and_erase(w(cl), w(cr), wire[g])
                del wire[g]
            else:
                for k, lst in enumerate(prog["outputs"]):
                    if n + g in lst:
                        c.ccx(w(cl), w(cr), outs[k])
            form(R, cr)
            form(L, cl)
        else:                                       # "O": XOR the live gate into its outputs
            for k, lst in enumerate(prog["outputs"]):
                if n + g in lst and outs[k] != wire[g]:     # a stored gate is already in its own output
                    c.cx(wire[g], outs[k])
    for k, lst in enumerate(prog["outputs"]):       # input and constant parts
        for x in lst:
            if x == -1:
                c.x(outs[k])
            elif x < n:
                c.cx(ins[x], outs[k])
    assert set(wire) == stored, "temporaries left: %s" % sorted(set(wire) - stored)
    return cost


