# SPDX-License-Identifier: Apache-2.0
"""Shared product quotient over arbitrary groups, followed by projected low eliminations."""

from exact import *
import math


def cover(X, seed):
    H, L, m = X.shape
    M = X.reshape(H, L * m)
    phi = d._gf2_nullspace(M)
    count = len(phi)
    Q = packed(phi.reshape(-1, L, m))
    outs = [np.zeros(256, np.uint32) for i in range(3)]
    n = C.c_int()
    raw = []

    def ptr32(x):
        return x.ctypes.data_as(C.POINTER(C.c_uint32))

    if count and m >= 3 and m <= 12 and 0 < count <= 128:
        top = min(count, L + (m - 5) // 2 + 2)
        for t in range(top - ((m * L - top) & 1), max(0, L - 5), -2):
            if d._lib.solve_pairs_l15_group(
                L,
                m,
                count,
                t,
                7,
                ptr32(Q),
                seed + t,
                1,
                *[ptr32(x) for x in outs],
                C.byref(n),
            ):
                raw = [tuple(int(z[i]) for z in outs) for i in range(n.value)]
                break
    if not raw:
        for i in range(m):
            for j in range(0, L - 1, 2):
                raw.append((1 << i, 1 << j, 2 << j))
            if L & 1:
                raw.append((1 << i, 1 << (L - 1), 0))
    B = np.array(
        [
            np.outer(binary(v, L), binary(s, m)).ravel()
            for s, a, b in raw
            for v in (a, b)
        ],
        "u1",
    )
    G = d._gf2_solve_mat(B.T, M.T)
    assert G is not None and np.array_equal(B.T @ G & 1, M.T)
    return [
        (s, a, b, pack(G[2 * i]), pack(G[2 * i + 1])) for i, (s, a, b) in enumerate(raw)
    ]


def quotient(vs, T, bits):
    n = len(vs)
    r = len(T)
    source = b"".join(z.to_bytes(8 * ((bits + 63) // 64), "little") for z in vs + T)
    out = np.zeros((r, (n + r + 63) // 64), dtype="u8")
    rank = lib.quotient(bits, n, r, source, ptr(out))
    return rank, [int.from_bytes(x.tobytes(), "little") for x in out]


def grouped(X, fan, widths, seed, gl=True):
    H, L, r = X.shape
    rng = random.Random(seed)
    X = X.copy()
    fan = list(fan)
    if gl:
        for _ in range(9 * r):
            i, j = rng.sample(range(r), 2)
            X[:, :, i] ^= X[:, :, j]
            fan[j] ^= fan[i]
    assert sum(widths) == r
    start = 0
    plans = []
    kills = []
    for w in widths:
        block = X[:, :, start : start + w].copy()
        left = list(range(L))
        while len(plans) >= H - 1 and len(left) >= 5:
            # Exact minimum column rank in the quotient by every earlier write,
            # allowing arbitrary linear low coordinates before the plane solve.
            options = []
            for choice in range(12):
                mask = rng.randrange(1, 1 << len(left))
                ids = [left[j] for j in each(mask)]
                mix = dot(mask, [1 << j for j in left])
                vs = [
                    (h if (a & mix).bit_count() % 2 else 0)
                    ^ (t if (b & mix).bit_count() % 2 else 0)
                    for s, a, b, h, t in plans
                ]
                T = [pack(x) for x in np.bitwise_xor.reduce(block[:, ids], axis=1).T]
                rank, W = quotient(vs, T, H)
                options.append((rank, ids, W))
                if not rank:
                    break
            rank, ids, W = min(options)
            if rank:
                break
            for i, z in enumerate(W):
                assert z >> len(plans) == 1 << i
                for j in each(z & ((1 << len(plans)) - 1)):
                    s, a, b, h, t = plans[j]
                    plans[j] = (s ^ fan[start + i], a, b, h, t)
                    for v, m in [(h, a), (t, b)]:
                        for axis in each(m):
                            block[:, axis, i] ^= np.fromiter(
                                ((v >> q) & 1 for q in range(H)), dtype="u1"
                            )
            assert not np.bitwise_xor.reduce(block[:, ids], axis=1).any()
            # Maintain the low-coordinate basis by storing an explicit lift.
            kills.append([start, ids])
            left.remove(ids[0])
            break
        basis = [
            (1 << j) ^ ((1 << ids[0]) if len(left) < L and j in ids else 0)
            for j in left
        ]
        sub = cover(block[:, left], seed + start)
        for s, a, b, h, t in sub:
            plans.append((dot(s, fan[start:]), dot(a, basis), dot(b, basis), h, t))
        start += w
    return plans, kills


def ordinary(x, y, widths, seed, gl=True):
    import trials

    X, fan, hi, lo = trials.E.tensor(x ^ y, 16)
    H = len(X)
    ns = (len(x) - 1).bit_length()
    pairs, kills = grouped(X[:, 1:], fan, widths, seed, gl)
    e = Emit()
    if ns == 10:
        e.free.add(10)
    high = {128: (1 << H) - 1, **{4 + i: mon(1 << i, H) for i in range(ns - 4)}}
    low = {128: 65535, **{i: mon(1 << i) for i in range(4)}}
    stack = []
    for j, spec in enumerate([low, high]):
        M = 16 if not j else H
        B = Lin((v, 1 << i) for i, v in spec.items())
        for i in range(1, M):
            if i.bit_count() < 2:
                continue
            u, v = B.solve(mon(i & -i, M)), B.solve(mon(i ^ (i & -i), M))
            q = e.scratch(u, v, "high" if j else "low")
            spec[q] = mon(i, M)
            stack.append((q, u, v))
            assert B.add(mon(i, M), 1 << q)
    A = Lin((v, 1 << i) for i, v in low.items())
    B = Lin((v, 1 << i) for i, v in high.items())
    for s, a, b, h, t in pairs:
        e.gate(
            B.solve(h) ^ A.solve(b << 1),
            B.solve(t) ^ A.solve(a << 1),
            s << 11,
            "writes",
        )
        for j in each(s):
            hi[j] ^= h & t
            lo[j] ^= (a & b) << 1
    for j, (u, v) in enumerate(zip(hi, lo)):
        e.lin(B.solve(u) ^ A.solve(v ^ (65535 if v & 1 else 0)), 1 << j)
    for q, u, v in reversed(stack):
        e.undo(q, u, v)
    assert ns == 11
    return e, dict(widths=widths, seed=seed, gl=gl, kills=kills, stats=e.stats)


if __name__ == "__main__":
    from trials import E, proof

    for k in range(15):
        x, y = ends(1219, k)
        r = len(E.tensor(x ^ y, 16)[1])
        if r > 24:
            continue
        best = 1e9
        for i, widths in enumerate(
            [[6, 6, 6, r - 18], [7, 7, r - 14], [6, 7, r - 13], [7, 6, 6, r - 19]]
        ):
            e, m = ordinary(x, y, widths, 121 + 17 * k + i)
            proof(e.ops, 128, x, y, True)
            cost = sum(e.stats.values())
            print(k, cost, m, peak(), flush=True)
            if cost < best:
                best = cost
                path = ROOT / f"pool/grouped{k}.kmb"
                path.write_bytes(kc.encode_kmb(e.ops))
                save(path.with_suffix(".json"), m)
