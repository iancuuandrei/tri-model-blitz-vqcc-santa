# SPDX-License-Identifier: Apache-2.0
"""112: paired planes, low subspace scheduling and exact high-cache transitions."""

from guard import ROOT, peak as peak, peak_commit as peak_commit
import sys, time, ctypes as C, random, itertools

D103 = ROOT.parent / "chem_v9_103_dynamic38_compiler"
D108 = ROOT.parent / "chem_v9_108_sub185_nonlinear_compiler"
D106 = ROOT.parent / "chem_v9_106_gpu_v9_locking_strike"
sys.path[:0] = [str(D103), str(D108)]
import numpy as np
import compile_table as d
import kmb_codec as codec  # noqa: F401 - common codec re-export
import window as w
from native import Emit, each, pack, dot, Lin, broadcast

lib = C.CDLL(str(ROOT / "planes112.dll"))
lib.plane84.argtypes = [C.c_int] * 7 + [C.c_void_p] * 3
lib.plane84.restype = C.c_int


def matrix(t, L):
    return np.array([[(v >> i) & 1 for v in t] for i in range(L)], "u1")


def planes(X, fan, seed, goal, tries=2, width=6):
    """Generalize follow100's solve84 to either bank count and an arbitrary low basis."""
    H, L, m = X.shape
    M = X[1:].reshape(H - 1, L * m)
    phi = d._gf2_nullspace(M)
    p = np.ascontiguousarray(
        phi[:63].reshape(-1, L, m).astype("u4")
        @ (np.uint32(1) << np.arange(m, dtype="u4")),
        dtype="u4",
    )
    buf = np.zeros((256, 3), "u4")
    log = np.zeros(64, "i4")
    for dt in (
        range(min(goal, len(p)), 0, -1)
        if L != 7 or m >= 30 or (m <= 20 and H <= 100)
        else ()
    ):
        if (L * m - dt) % 2:
            continue
        if dt < max(1, (m - 5) // 2):
            # Thin orthogonal complement. Sample admissible planes directly
            # instead of materializing a dense kernel for every pair.
            rng = random.Random(seed)
            selectors = p[:dt].tolist()
            col = [[dot(a, r) for r in selectors] for a in range(1 << L)]
            V = {}
            raw = []

            def product(x, s):
                return sum(s << (m * j) for j in each(x))

            for _ in range(5000):
                a, b = rng.sample(range(1, 1 << L), 2)
                B = d._span(col[a] + col[b])
                s = rng.getrandbits(m)
                for j, row in sorted(B.items()):
                    if (s & row[0]).bit_count() % 2:
                        s ^= 1 << j
                T = V.copy()
                if (
                    d._add(T, product(a, s)) is not None
                    or d._add(T, product(b, s)) is not None
                ):
                    continue
                V = T
                raw.append((s, a, b))
                if len(V) == L * m - dt:
                    break
            if len(V) != L * m - dt:
                continue
            n = len(raw)
            buf[:n] = raw
        else:
            n = lib.plane84(
                m,
                L,
                len(p),
                dt,
                width,
                seed + 100 * dt,
                tries,
                p.ctypes.data,
                buf.ctypes.data,
                log.ctypes.data,
            )
        if n > 0:
            s, a, b = buf[:n].T
            cols = matrix(np.repeat(s.astype(int), 2), m)
            coords = matrix(np.column_stack((a, b)).ravel().astype(int), L)
            B = (coords[:, None, :] * cols[None, :, :]).reshape(L * m, -1)
            G = d._gf2_solve_mat(B, M.T)
            assert G is not None and np.array_equal(B @ G & 1, M.T)
            return [
                (dot(s, fan), a, b, pack(G[2 * i]) << 1, pack(G[2 * i + 1]) << 1)
                for i, (s, a, b) in enumerate(buf[:n].tolist())
            ]
    # Dense, exact even-dimensional cover or a single unpaired column.
    g = [([0] + [pack(X[:, j, i]) for j in range(L)], o) for i, o in enumerate(fan)]
    return [
        (o, 1 << (a - 1), 1 << (b - 1) if b else 0, x, y)
        for x, y, a, b, o in w.pairs(g)
    ]


def tensor(delta, M):
    """Project onto a legal mixed basis before extending the short last bank."""
    A = len(delta)
    H = (A + M - 1) // M
    bits = np.unpackbits(delta[..., None], axis=-1, bitorder="little")[
        :, :, :7
    ].reshape(A, 35)
    mixed = bits ^ bits[np.arange(A) % M] ^ bits[(np.arange(A) // M) * M] ^ bits[0]
    idx, fan = d._gf2_col_basis(mixed)
    X = np.zeros((H * M, len(fan)), "u1")
    X[:A] = mixed[:, idx]
    assert np.array_equal(X[:A] @ matrix(fan, 35).T & 1, mixed)
    return (
        X.reshape(H, M, -1),
        fan,
        [pack(col) for col in bits[::M].T],
        [pack(col) for col in bits[:M].T],
    )


def make_low():
    lin = [0x55, 0x66, 0x78]

    states = {}

    def explore(vals, plan):
        sub = Lin((x, 1 << i) for i, x in enumerate(vals))
        key = frozenset(dot(i, vals) for i in range(1 << len(vals)))
        if key in states:
            return
        states[key] = plan
        if len(vals) == 5:
            return
        for i in range(1, 8):
            for j in range(1, i):
                z = dot(i, lin) & dot(j, lin)
                if sub.reduce(z)[0]:
                    explore(vals + [z], plan + [(i, j, z)])
            if len(vals) == 4:
                for j in range(8, 16):
                    z = dot(i, lin) & dot(j, vals)
                    if sub.reduce(z)[0]:
                        explore(vals + [z], plan + [(i, j, z)])

    explore(lin, [])
    for key, plan in states.items():
        if len(plan) != 2:
            continue
        vals = lin + [z for i, j, z in plan]
        sub = Lin((v, 1 << i) for i, v in enumerate(vals))
        for i, j, z in [
            (1, 2, 68),
            (1, 4, 80),
            (2, 4, 96),
            (sub.solve(68) if not sub.reduce(68)[0] else 0, 4, 64),
        ]:
            if z == 64:
                i = sub.solve(68)
            if sub.add(z, 1 << len(vals)):
                vals.append(z)
                plan = plan + [(i, j, z)]
        assert len(plan) == 4
        yield key, plan


LOW = list(make_low())


def choose_groups(X, fan, seed, nseeds=3):
    """Choose a low flag and seed with many early writes and low remaining rank."""
    m = len(fan)
    best = None
    for sd in range(seed, seed + nseeds):
        pairs = planes(X[:, 1:], fan, sd, 16 if m >= 30 else 15, 1, 5)
        for key, plan in LOW:
            a = []
            b = []
            c = []
            t = key | {x ^ plan[2][2] for x in key}
            for p in pairs:
                (
                    a
                    if p[1] in key and p[2] in key
                    else b
                    if p[1] in t and p[2] in t
                    else c
                ).append(p)
            score = (len(pairs), -min(len(a), 16), -len(a) - len(b))
            if best is None or score < best[0]:
                best = score, sd, plan, [a, b, c]
    return best[1:]


def basehi(H, low):
    return {128: (1 << H) - 1, **{low + i: w.mon(1 << i, H) for i in range(11 - low)}}


def record_product(e, live, p, t, kind):
    if len(p) == 5:
        e.gate(p[0], p[1], 1 << t, kind)
        e.gate(p[2], p[3], 1 << t, kind)
        live[t] = p[4]
    else:
        e.gate(p[0], p[1], 1 << t, kind)
        live[t] = p[2]


def leader(
    delta, seed=112, trace=False, speed=1, carriers=None, nseeds=3, terminal=False
):
    start = time.monotonic()
    X, fan, high, low = tensor(delta, 8)
    H = len(X)
    from fold112 import folded

    original_rank = len(fan)
    extra = []
    if original_rank < 30:
        X, fan, extra = folded(delta)
    sd, plan, groups = choose_groups(X, fan, seed, nseeds)
    groups[-1].extend(extra)
    e = Emit()
    base = basehi(H, 3)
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
        assert t >= 46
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
        if speed >= 5 and gap <= 18:
            return min(1 << 21, max(512, int(speed * (2 ** (gap + 1)))))
        return 0 if gap > 18 else min(1 << 18, max(128, int(speed * (2 ** (gap + 1)))))

    def say(*args):
        if trace:
            print(round(time.monotonic() - start, 3), steps, twos, *args, flush=True)

    say("cover", sd, list(map(len, groups)))
    addlow(2)
    allpairs = sum(groups, [])
    initial_quads = 26 if T is not None else 27
    lock = allpairs[: min(11, len(groups[0]))]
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
                u, v = list(itertools.combinations(range(3, 11), 2))[dim - len(base)]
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
                tail = protected + directions(allpairs[max(16, len(groups[0])) :])
                keep = d._intersect_spans(anchors, tail, H)
                anchors = (
                    (keep + anchors)[:9]
                    if len(keep) >= 9
                    else [v for v, _ in d._span(keep + anchors).values()][:9]
                )
        else:
            threshold = 14 if dim >= 75 else 5
            if speed >= 5 and dim >= 79:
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
    assert e.stats["writes"] == len(allpairs)
    for i, x in enumerate(low):
        e.lin(ll.solve((x ^ (255 if x & 1 else 0)) >> 1), 1 << i)
    w.close(e, stack)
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
    assert len(e.free) == 82
    say("done", e.stats)
    return e, dict(
        seed=seed,
        plane_seed=sd,
        mode="strict_xor" if not carriers else "carrier",
        H=H,
        rank=original_rank,
        folded_rank=len(fan),
        folded_writes=len(extra),
        groups=list(map(len, groups)),
        two_ands=twos,
        tail_functional=T,
        terminal_repair=e.stats.get("terminal", 0),
    )
