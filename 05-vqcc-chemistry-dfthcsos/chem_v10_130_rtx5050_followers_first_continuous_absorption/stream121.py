# SPDX-License-Identifier: Apache-2.0
# Adapted from Apache-2.0 #112 engines.leader for native ns=10,
# returned sign ancillas, configurable early writes and global paired plans.
from base import *
from engines import *
import engines

LEGACY = False


class Emit(engines.Emit):
    def measure(self, q, terms):
        if q != 10:
            return super().measure(q, terms)
        self.free.add(q)
        self.ops.append(("HMR", q, self.nb))
        for t in terms:
            assert q not in t
            self.ops.append((("NEG", "Z", "CZ", "CCZ")[len(t)], *t, self.nb))
        self.nb += 1


def leader(
    delta,
    seed=112,
    trace=False,
    speed=1,
    carriers=None,
    nseeds=3,
    terminal=False,
    borrow=0,
    override=None,
    cap=17,
    locksize=11,
):
    start = time.monotonic()
    X, fan, high, low = tensor(delta, 8)
    H = len(X)
    from fold112 import folded

    original_rank = len(fan)
    extra = []
    if original_rank < 30:
        X, fan, extra = folded(delta)
    sd, plan, groups = (
        choose_groups(X, fan, seed, nseeds)
        if override is None
        else override(X, fan, seed)
    )
    groups[-1].extend(extra)
    e = Emit()
    base = basehi(H, 3)
    small = len(delta) <= 1024
    if small:
        del base[10]
        e.free.add(10)  # virtual scratch above address, remapped at export
    if borrow:
        assert not carriers and not small and not (delta >> 6).any()
    if carriers:
        base.update(carriers)
    T = None
    if terminal:
        from fold112 import extend38

        groups, T = extend38(delta, base, groups)
    live = base.copy()
    rng = np.random.default_rng(seed)
    birth = []
    pure = Lin()
    stack = []
    protected = list(base.values())
    anchors = []

    def record(t):
        if pure.add(live[t], 1 << len(birth)):
            birth.append((len(e.ops), t))

    for t in live:
        record(t)
    slots = []
    ll = Lin((x, 1 << j) for j, x in enumerate([85, 102, 120]))

    def addlow(n):
        while len(stack) < n:
            a, b, z = plan[len(stack)]
            a, b = dot(a, [1, 2, 4] + slots), dot(b, [1, 2, 4] + slots)
            if len(stack) < borrow:
                t = 17 + 7 * len(stack)
                e.gate(a, b, 1 << t, "low_borrow")
            else:
                t = e.scratch(a, b, "low")
            stack.append((t, a, b))
            slots.append(1 << t)
            assert ll.add(z, 1 << t)

    steps = 0
    twos = 0

    def new(goals, budget, anchor=False):
        nonlocal steps, twos
        steps += 1
        if steps > 260:
            raise ValueError("steer budget")
        p = d._steer_cut_call(H, live, goals, rng, budget, 1) if budget else None
        if p is None:
            p = d._coset_2and_call(H, live, goals[:1], rng, max_tries=64)
            if p is None:
                raise ValueError("coset")
            twos += 1
        t = e.alloc()
        record_product(e, live, p, t, "high")
        record(t)

    def release(keep):
        phi = d._choose_release_phi(list(live.values()), keep, protected, H)
        hit = [t for t, x in live.items() if (x & phi).bit_count() % 2]
        t = hit[0]
        assert t >= 46 or (small and t == 10)
        for i in hit[1:]:
            live[i] ^= live[t]
            e.ops.append(("CX", t, i))
        ev = d._measure_single_quad(live, t, H)
        assert ev
        e.measure(t, [tuple(q for q in z if q != 128) for z in ev[2]])

    def writes(pending):
        B = d._lookup(live)
        left = []
        for o, a, b, x, y in pending:
            u = d._solve(B, x)
            v = d._solve(B, y)
            if u is None or v is None:
                left.append((o, a, b, x, y))
                continue
            e.gate(u ^ ll.solve(b), v ^ ll.solve(a), o << 11, "writes")
            w.accumulate(high, x & y, o)
            w.accumulate(low, (a & b) << 1, o)
        return left

    def directions(g):
        return [z for r in g for z in r[3:]]

    def need(targets):
        S = d._span(live.values())
        return [v for v in targets if d._add(S, v) is None]

    def budget(k):
        gap = H + 2 - 2 * len(live) - k
        if speed >= 5 and gap <= cap:
            return min(1 << 21, max(512, int(speed * (2 ** (gap + 1)))))
        return 0 if gap > cap else min(1 << 18, max(128, int(speed * (2 ** (gap + 1)))))

    def say(*args):
        if trace:
            print(round(time.monotonic() - start, 3), steps, twos, *args, flush=True)

    say("cover", sd, list(map(len, groups)))
    addlow(2)
    allpairs = sum(groups, [])
    initial_quads = 19 if small else (23 if T is not None else (21 if H <= 160 else 27))
    nanchor = 3 if small else 5 if H <= 160 else 8 if H <= 190 else 10
    if LEGACY:
        nanchor = 9
    lock = allpairs[: min(locksize, len(groups[0]))]
    # Commit to a prefix. As its missing dimension shrinks, include only as
    # many additional goals as needed for a reliable one-product cut.
    while e.free:
        dim = len(live)
        goals = need(directions(allpairs) + ([] if T is not None else high))
        if not goals:
            break
        prefix = need(directions(lock))
        if dim < len(base) + initial_quads:
            if T is None:
                u, v = list(itertools.combinations(range(3, 10 if small else 11), 2))[
                    dim - len(base)
                ]
                z = live[u] & live[v]
                pair = (1 << u, 1 << v, z)
            else:
                S = d._span(live.values())
                for _ in range(4096):
                    u, v = [int(rng.integers(1, 256)) << 3 for _ in range(2)]
                    z = dot(u, live) & dot(v, live)
                    if ((z & T).bit_count() & 1) == z >> (H - 1) and d._solve(
                        S, z
                    ) is None:
                        break
                else:
                    raise ValueError("terminal anchors")
                pair = (u, v, z)
            t = e.alloc()
            record_product(e, live, pair, t, "high")
            record(t)
            anchors.append(z)
            steps += 1
            if len(anchors) == initial_quads:
                tail = protected + directions(
                    allpairs[
                        max(16, len(groups[0]))
                        if LEGACY
                        else max(
                            16, len(allpairs) - (H - len(base)) // 2 + 6, len(groups[0])
                        ) :
                    ]
                )
                keep = d._intersect_spans(anchors, tail, H)
                anchors = (
                    (keep + anchors)[:nanchor]
                    if len(keep) >= nanchor
                    else [v for v, _ in d._span(keep + anchors).values()][:nanchor]
                )
        else:
            threshold = (
                min(cap, 14) if dim >= (75 if LEGACY else max(40, H // 2 - 24)) else 5
            )
            if speed >= 5 and dim >= 79 and cap >= 17:
                threshold = 17
            count = min(len(goals), max(1, len(prefix), H + 2 - 2 * dim - threshold))
            p = d._steer_cut_call(
                H, live, goals[:count], rng, 524288 if threshold > 14 else 65536, 1
            )
            if p is None:
                p = d._steer_cut_call(H, live, goals, rng, 8192, 1)
            if p is None:
                raise ValueError(
                    ("prefix", dim, len(goals), count, len(d._span(live.values())))
                )
            t = e.alloc()
            record_product(e, live, p, t, "high")
            record(t)
            steps += 1
    say("prefix", len(need(directions(lock))))
    for idx, group in enumerate(groups):
        remaining = sum(groups[idx + 1 :], [])

        def keep_for(g):
            return d._intersect_spans(list(live.values()), protected + directions(g), H)

        if idx:
            if not e.free:
                release(anchors + keep_for(group + remaining))
            addlow(idx + 2)
        todo = writes(group)
        while todo:
            keep = keep_for(todo + remaining)
            dead = len(live) - len(d._span(keep + anchors))
            # Retain exact partial combinations in the pending batch even when
            # no global dead wire exists. Avoid throwing away a half-built goal.
            quota = (
                max(dead, 2)
                if idx or dead >= 2
                else min(18, len(need(directions(todo))))
            )
            commit = []
            S = d._span(live.values())
            for p in todo:
                U = S.copy()
                for z in p[3:]:
                    d._add(U, z)
                if len(U) - len(live) <= quota:
                    commit.append(p)
                    S = U
            if not commit:
                commit = [todo[0]]
            say("batch", len(todo), dead, len(commit), len(need(directions(commit))))
            issued = commit.copy()
            while commit:
                pending = need(directions(commit))
                if not pending:
                    break
                keep = keep_for(todo + remaining)
                available = len(live) - len(d._span(keep + anchors))
                candidate = None
                # Steer *before* selecting the retiring wire. Protect both
                # controls and the affine residue of the selected product.
                if available >= 4 and not e.free and len(pending) <= 8:
                    cost = budget(len(pending))
                    if cost:
                        p = d._steer_cut_call(H, live, pending, rng, cost * 2, 1)
                        if p:
                            S = d._span(live.values())
                            for i, x in enumerate(pending):
                                d._add(S, x, 1 << i)
                            residue = p[2] ^ dot(d._solve(S, p[2]), pending)
                            u, v = dot(p[0], live), dot(p[1], live)
                            release(keep + anchors + [residue, u, v])
                            B = d._lookup(live)
                            candidate = (d._solve(B, u), d._solve(B, v), p[2])
                if candidate:
                    t = e.alloc()
                    record_product(e, live, candidate, t, "high")
                    record(t)
                    steps += 1
                else:
                    if not e.free:
                        release(keep_for(commit) + anchors + keep)
                    targets = need(directions(commit))
                    new(targets, budget(len(targets)))
                commit = writes(commit)
            # Emission may precede the end of the cut. Only issued writes retire.
            todo = [p for p in todo if p not in issued]
            todo = writes(todo)
        say("group", idx)
    assert e.stats["writes"] <= len(allpairs)
    for i, x in enumerate(low):
        e.lin(ll.solve((x ^ (255 if x & 1 else 0)) >> 1), 1 << i)
    for t, a, b in reversed(stack):
        if t < 46 and t != 10:
            e.gate(a, b, 1 << t, "return_borrow")
        else:
            e.undo(t, a, b)
    if T is not None:
        assert all((x & T).bit_count() % 2 == x >> (H - 1) for x in high)
    while any(pure.reduce(x)[0] for x in high):
        if not e.free:
            release(anchors)
        missing = [x for x in high if pure.reduce(x)[0]]
        new(missing, budget(len(missing)))
    for i in range(20):
        end = d.combo_hmr_schedule(base, live, H)
        if end is not None:
            break
        if not e.free:
            release(anchors)
        known = protected[1:] + anchors
        B = d._lookup(live)
        assert all(d._solve(B, x) is not None for x in known)
        for _ in range(512):
            u, v = [dot(int(rng.integers(1, 1 << len(known))), known) for j in range(2)]
            z = u & v
            if d._solve(B, z) is None:
                break
        else:
            raise ValueError("terminal bridge")
        t = e.alloc()
        record_product(e, live, (d._solve(B, u), d._solve(B, v), z), t, "terminal")
        anchors.append(z)
    if end is None:
        raise ValueError("no terminal")
    for ev in end:
        if ev[0] == "C":
            e.ops.append(("CX", *ev[1:]))
        else:
            e.measure(ev[1], [tuple(q for q in z if q != 128) for z in ev[2]])
    adds = {}
    for i, x in enumerate(high):
        for j in each(pure.solve(x)):
            adds[j] = adds.get(j, 0) ^ (1 << i)
    for j in sorted(adds, reverse=True):
        i, q = birth[j]
        e.ops[i:i] = broadcast(1 << q, adds[j])
    assert len(e.free) == 82 + small
    say("done", e.stats)
    return e, dict(
        seed=seed,
        plane_seed=sd,
        mode="borrow" if borrow else "strict_xor" if not carriers else "carrier",
        H=H,
        rank=original_rank,
        folded_rank=len(fan),
        folded_writes=len(extra),
        groups=list(map(len, groups)),
        two_ands=twos,
        tail_functional=T,
        terminal_repair=e.stats.get("terminal", 0),
    )

