# SPDX-License-Identifier: Apache-2.0
"""Staged degree-three eviction. Paired treatments share physical low flags,
high prime seed, output plan, and every transition of the released window."""

from trials import *
from exact import Emit, ONE, mon
from audit import fixture
import follow112 as f
from native import broadcast
from window import Window, accumulate

FLAGS = [[1, 2, 4, 8, 3], [7, 9, 10, 11, 5], [6, 12, 13, 14, 15]]


def emit(x, y, groups, mode, seed=112, carriers=False):
    H = (len(y) + 15) // 16
    delta = x ^ y
    if carriers:
        assert (transform(x) >> 6).max() == 0 and (transform(y) >> 6).max() == 0
        delta = transform(delta)
    X, fan, hi, lo, sparse = f.model(delta)
    plans = f.packed_plan(X, fan, groups, seed)
    plan = sum(plans, [])
    low = f.low_correction(lo, plan)
    assert all(not l or j in sum(groups, []) for j, l in enumerate(low))
    e = Emit()
    cx = [("CX", 16 + 7 * j, 17 + 7 * j) for j in range(5)]
    if carriers:
        e.ops.extend(cx)
    b = Window(e, H, seed)
    anchors = (
        [
            (17 + 7 * j, 4 + i, 4 + m)
            for j, (i, m) in enumerate([(0, 1), (0, 2), (1, 2), (3, 4), (1, 5)])
        ]
        if carriers
        else []
    )
    for q, i, m in anchors:
        e.gate(1 << i, 1 << m, 1 << q, "sign_compute")
        b.live[q] = b.live[i] & b.live[m]
        b.record(q, b.live[q])
        b.fixed += 1
    b.refresh()
    base = b.live.copy()
    targets = [v for p in plan for v in p[3:]]
    cur = 0
    hist = []
    wires = {0: ONE, 1: 1, 2: 2, 4: 4, 8: 8}

    def add(j):
        if not e.free:
            b.evict(targets[cur : cur + 250])
        if j == 7 and mode != "regular":
            i, t = 3, 4
        else:
            i, t = next(
                (m, j ^ m)
                for m in wires
                if m and m != j and m & j == m and j ^ m in wires
            )
        q = e.scratch(wires[i], wires[t], "low")
        wires[j] = 1 << q
        return j, q, wires[i], wires[t]

    def undo(v):
        j, q, u, w = v
        e.undo(q, u, w)
        del wires[j]

    parent = None
    for i, (group, block) in enumerate(zip(groups, plans)):
        stack = []
        for j in group:
            if j in wires:
                continue
            node = add(j)
            stack.append(node)
            if mode != "regular" and j == 3:
                parent = stack.pop()
            if mode in ("cczif", "redo") and j == 7:
                undo(parent)
        if i == 0:
            b.prime(min(H, len(b.live) + len(e.free)), targets)
        for j in group:
            e.lin(wires[j], low[j])
        before = b.misses
        for s, a, c, h, t in block:
            cur += 2
            u, v = b.demand([h, t], targets[cur : cur + 250])
            e.gate(u ^ dot(c, wires), v ^ dot(a, wires), s << 11, "writes")
            accumulate(hi, h & t, s)
        hist.append([len(b.live), b.misses - before])
        for node in reversed(stack):
            j, q, u, w = node
            if mode == "cczif" and j == 7:
                e.measure(q, [(0, 1, 2)])
                del wires[j]
            elif mode == "redo" and j == 7:
                fresh = add(3)
                undo((7, q, wires[3], 4))
                undo(fresh)
            else:
                undo(node)
        if i == 1 and mode == "held":
            undo(parent)
    assert len(wires) == 5
    for v in hi:
        if b.pure.reduce(v)[0]:
            if not e.free:
                b.evict([])
            b.create(b.seek(goal=v), "pure")
    adds = {}
    for i, v in enumerate(hi):
        for t in each(b.pure.solve(v)):
            adds[t] = adds.get(t, 0) ^ (1 << i)
    sched = d.combo_hmr_schedule(base, b.live, H)
    assert sched is not None
    for op in sched:
        if op[0] == "C":
            e.ops.append(("CX", *op[1:]))
        else:
            e.measure(op[1], [tuple(q for q in t if q != 128) for t in op[2]])
    for t in sorted(adds, reverse=True):
        pos, q = b.birth[t]
        e.ops[pos:pos] = broadcast(1 << q, adds[t])
    for q, i, m in reversed(anchors):
        e.gate(1 << i, 1 << m, 1 << q, "sign_restore")
    if carriers:
        e.ops.extend(cx)
    assert len(e.free) == 82
    proof(e.ops, 128, x, y, not carriers)
    proof(e.ops, 128, y, x, not carriers)
    return e.ops, dict(
        mode=mode,
        groups=groups,
        seed=seed,
        blocks=list(map(len, plans)),
        rank=len(fan),
        carriers=len(anchors),
        stats=e.stats,
        live_and_refills=hist,
    )


def run(a, r, k, mode, groups=FLAGS, carriers=False, seed=112, name=None):
    x, y, z = case(a, r, k)
    ops, m = emit(x, y, groups, mode, seed, carriers)
    m["fixture"] = z
    name = name or f"{mode}{a}"
    print(name, m["stats"], m["live_and_refills"], peak(), flush=True)
    if carriers:
        from benchmark import actual

        folder = ROOT / name
        folder.mkdir(exist_ok=True)
        p = folder / "angle_k_0.kmb"
        p.write_bytes(encode(ops, 11))
        actual(p, x, y)
    return fixture(name, x, y, ops, m, strict=not carriers)


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        if arg == "evict":
            for a in [1473, 1501, 1588]:
                for mode in ("cczif", "redo", "held"):
                    run(a, 30, 1, mode)
        if arg == "followers":
            for a in (1501, 1588):
                for r in (16, 20):
                    for b in (True, False):
                        name = f"stage{a}_{r}_{int(b)}"
                        if (ROOT / name / "audit.json").exists():
                            continue
                        groups = (
                            f.SPARSE
                            if r == 16 and a == 1501
                            else [list(range(1, 8)), list(range(8, 16))]
                            if r == 16
                            else f.DENSE
                        )
                        run(
                            a,
                            r,
                            14 if a == 1501 else 1,
                            "regular",
                            groups,
                            b,
                            name=name,
                        )
