# SPDX-License-Identifier: Apache-2.0
"""Staged three/four-bit loaders. Full output masks, no rewrites of legal entries."""

from engines import (
    Emit,
    d,
    w,
    tensor,
    planes,
    each,
    dot,
    basehi,
    pack,
    codec,
    itertools,
)

DENSE = [[1, 2, 3, 7, 11], [4, 8, 12, 13, 14], [5, 6, 9, 10, 15]]
SPARSE = [[1, 2, 4, 3, 5, 7], [8, 6, 10, 12, 14, 15]]


def model(delta):
    X, fan, hi, lo = tensor(delta, 16)
    for k in (1, 2, 4, 8):
        for j in range(16):
            if k & j:
                X[:, j] ^= X[:, j ^ k]
    # The legal tail is an order ideal of the subset lattice, so high
    # coefficients with illegal monomial indices are entirely free.
    if len(delta) % 16:
        X[-1, len(delta) % 16 :] = 0
    low = w.anf([sum(((x >> j) & 1) << i for i, x in enumerate(lo)) for j in range(16)])
    low[0] = 0
    sparse = not X[:, [9, 11, 13]].any() and not any(low[j] for j in [9, 11, 13])
    return X, fan, hi, low, sparse


def packed_plan(X, fan, groups, seed):
    steps = []
    for i, coords in enumerate(groups):
        block = planes(
            X[:, coords], fan, seed + i, min((len(fan) + 3) // 2 + 2, 16), 2, 8
        )
        basis = [1 << j for j in coords]
        steps.append(
            [(s, dot(a, basis), dot(b, basis), x, y) for s, a, b, x, y in block]
        )
    return steps


def simple_plan(X, fan, coords):
    # #108 matching, allowing unpaired odd width and arbitrary low spill.
    g = [
        ([0] + [pack(X[:, j, i]) if j in coords else 0 for j in range(1, 16)], o)
        for i, o in enumerate(fan)
    ]
    return [(s, 1 << a, (1 << b) if b else 0, x, y) for x, y, a, b, s in w.pairs(g)]


def low_correction(low, plan):
    r = list(low)
    for s, a, b, x, y in plan:
        for i in each(a):
            for j in each(b):
                r[i | j] ^= s
    return r


def staged(delta, seed=112, stream=False, perm=0, groups=None, pre=None):
    """Use a separate reversible low basis at each stage. The high bank
    remains live between stages. Fold both affine spills into the writes."""
    X, fan, hi, lo, sparse = model(delta)
    H = len(X)
    if not groups:
        groups = SPARSE if sparse else DENSE
    if stream:
        groups = [sum(groups, [])]
        plans = [simple_plan(X, fan, groups[0])]
    else:
        plans = pre or packed_plan(X, fan, groups, seed)
        order = list(itertools.permutations(range(len(groups))))[perm]
        groups = [groups[i] for i in order]
        plans = [plans[i] for i in order]
    plan = sum(plans, [])
    low = low_correction(lo, plan)
    if any(v and j not in sum(groups, []) for j, v in enumerate(low)):
        raise ValueError("unsupported pure low spill")
    e = Emit()
    b = w.Window(e, H, seed)
    targets = [v for p in plan for v in p[3:]]
    cur = 0
    for i, (group, block) in enumerate(zip(groups, plans)):
        nl = w.by_degree(j for j in group if j.bit_count() > 1)
        if i:
            while len(e.free) < len(nl):
                b.evict(targets[cur : cur + 250])
        wires, stack = w.wires(e, nl)
        if not i:
            b.prime(min(H, len(b.live) + len(e.free)), targets)
        for j in group:
            e.lin(wires[j], low[j])
        for o, a, c, x, y in block:
            cur += 2
            u, v = b.demand([x, y], targets[cur : cur + 250])
            e.gate(u ^ dot(c, wires), v ^ dot(a, wires), o << 11, "writes")
            w.accumulate(hi, x & y, o)
        w.close(e, stack)
    b.finish(hi)
    return e, dict(
        engine="stream108"
        if stream
        else ("two_block66" if sparse else "three_block555"),
        H=H,
        rank=len(fan),
        omitted_9_11_13=sparse,
        seed=seed,
        groups=groups,
        blocks=list(map(len, plans)),
        refills=b.misses,
        components=e.stats,
        mode="strict_xor",
    )


def candidates47(delta, limit=9999, trials=3):
    X, fan, hi, lo, sparse = model(delta)
    H = len(X)
    m = len(fan)
    groups = SPARSE if sparse else DENSE
    # Static lower bounds apply to these particular plans. A high function
    # from any write is in the span of the address and all cache births.
    bank_rank = (
        len(
            d._span(
                list(basehi(H, 4).values()) + [pack(col) for col in X.reshape(H, -1).T]
            )
        )
        - 8
    )
    costs = {}
    winner = None
    for stream in (False, True):
        name = "stream108" if stream else "staged100"
        nl = sum(j.bit_count() > 1 for j in sum(groups, []))
        floor = bank_rank + nl
        if stream:
            floor += len(simple_plan(X, fan, sum(groups, [])))
        else:
            for g in groups:
                cells = len(g) * m
                top = min(
                    (m + 3) // 2 + 2,
                    16,
                    len(d._gf2_nullspace(X[1:, g].reshape(H - 1, -1))),
                )
                floor += (cells - top + 1) // 2
        costs[name] = dict(bound=floor, seeds=[])
        if floor >= limit:
            continue
        for t in range(trials):
            sd = 112 + 173 * t
            try:
                e, meta = staged(delta, sd, stream, t % (2 if sparse else 6))
                w.prove(e.ops, delta)
                cost = sum(e.stats.values())
                costs[name]["seeds"].append(cost)
                if cost < limit:
                    limit = cost
                    winner = (codec.encode_kmb(e.ops), meta)
                if limit <= floor:
                    break
            except (ArithmeticError, AssertionError, ValueError, StopIteration) as err:
                costs[name]["seeds"].append(repr(err))
    # Dense rank 16 has enough null rows in two wider blocks for useful
    # compression. Both flags are closed under products with their linear inputs.
    if m == 16 and not sparse:
        wide = [list(range(1, 8)), list(range(8, 16))]
        costs["wide78"] = []
        for t in range(min(trials, 2)):
            try:
                e, meta = staged(delta, 112 + t * 173, False, t, groups=wide)
                w.prove(e.ops, delta)
                cost = sum(e.stats.values())
                costs["wide78"].append(cost)
                if cost < limit:
                    limit = cost
                    winner = (
                        codec.encode_kmb(e.ops),
                        meta | dict(engine="two_block78"),
                    )
            except (
                ArithmeticError,
                AssertionError,
                ValueError,
                StopIteration,
                OSError,
            ) as exc:
                costs["wide78"].append(repr(exc))
    return winner, costs


def sparse_fixture(delta):
    """Remove only the three named monomials from an exact #106 transition."""
    t = w.tensor(delta)
    for row in t:
        for j in (9, 11, 13):
            row[j] = 0
    result = w.decode(t, (len(delta) + 15) // 16)[: len(delta)]
    assert model(result)[4]
    return result
