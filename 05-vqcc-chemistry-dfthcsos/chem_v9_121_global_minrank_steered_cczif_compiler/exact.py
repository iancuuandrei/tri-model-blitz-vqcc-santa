# SPDX-License-Identifier: Apache-2.0
"""A two-stage MinRank search over physical polynomial flags for the 1473 followers."""

from base import *
from native import Emit, each, dot, Lin, pack, vectors, linear, ONE
import compile_table as d
import kmb_codec as kc
import ctypes as C, random, itertools

lib = C.CDLL(str(ROOT / "minrank.dll"))
I = C.c_int
P = C.c_void_p
lib.rankrows.argtypes = [I, I, I, P]
lib.cover.argtypes = [I, I, I, P, I, P, C.c_uint64, P]
lib.quotient.argtypes = [I, I, I, P, P]


def ptr(x):
    assert x.flags.c_contiguous
    return x.ctypes.data


def packed(x):
    return np.ascontiguousarray(
        x.astype("u4") @ (np.uint32(1) << np.arange(x.shape[-1], dtype="u4"))
    )


def binary(x, r):
    return ((np.asarray(x)[..., None] >> np.arange(r)) & 1).astype("u1")


def mon(i, H=16):
    return pack((np.arange(H) & i) == i)


def gates(m):
    # A list of products. Each form addresses low inputs and earlier products.
    a, b, c, e, t, u, v = [(m >> i) & 1 for i in range(7)]
    return [
        (2, 1 ^ 4 * a ^ 8 * b),
        (4, 1 ^ 2 * c ^ 8 * e),
        (4, 16 ^ 2 * t ^ 8 * u ^ 1 * v),
        (2, 4),
        (2, 8),
        (4, 8),
        (128, 8),
        (1024, 1),
    ]


def functions(m):
    B = [mon(1 << j) for j in range(4)]
    for a, b in gates(m):
        B.append(dot(a, B) & dot(b, B))
    return B


def blocks(delta, k):
    bits = np.unpackbits(delta[..., None], axis=-1, bitorder="little")[
        :, :, :7
    ].reshape(len(delta), 35)
    high = [pack(x) for x in bits[::16].T]
    X = bits[:1472].reshape(92, 16, 35).copy()
    X ^= X[:, :1].copy()
    L = X[0].copy()
    X ^= L
    idx, fan = d._gf2_col_basis(X.reshape(-1, 35))
    assert len(fan) == 16
    M = packed(X[:, :, idx])
    return high, L, M, fan


def plan(M):
    # P can feed all the pure low axes. Its physical products have no
    # restrictions beyond independent generation and compatibility of spill.
    rng = random.Random(310)
    order = list(range(128))
    rng.shuffle(order)
    for m in order:
        f = functions(m)
        ix = [0, 1, 2, 4, 5, 6, 3, 7, 8, 9, 10, 11]
        b = [f[i] for i in ix]

        B = Lin((v, 1 << i) for i, v in enumerate(b))
        if len(B) < 12:
            continue
        # The physical 12-space is exact. Build its left inverse by rows.
        A = binary(b, 16)
        sel, _ = d._gf2_col_basis(A)
        inv = d._gf2_solve_mat(A[:, sel].T, np.eye(12, dtype="u1"))
        X = np.bitwise_xor.reduce(
            inv.astype("u4")[None, :, :] * M[:, None, sel], axis=2
        )
        assert np.array_equal(
            np.bitwise_xor.reduce(A.astype("u4")[None, :, :] * X[:, :, None], axis=1), M
        )
        for g in range(8):
            # Add x3 to arbitrary linear axes of the front block.
            Q = X[:, 6:].copy()
            for i in each(g):
                Q[:, 0] ^= X[:, i]
            if lib.rankrows(92, 6, 16, ptr(Q)) > 90:
                continue
            for _ in range(500):
                shift = [rng.randrange(64) for _ in range(2)]
                Y = X[:, :6].copy()
                for j, w in enumerate(shift):
                    for i in each(w):
                        Y[:, j + 1] ^= Q[:, i]
                if lib.rankrows(92, 6, 16, ptr(Y)) > 90:
                    continue
                pb = [1 << i for i in ix[:6]]
                for i in each(g):
                    pb[i] ^= 8

                # If a changed linear axis has x3, apply the shear in the new basis.
                qb = [
                    (1 << i)
                    ^ dot(sum(2 << j for j, w in enumerate(shift) if w >> a & 1), pb)
                    for a, i in enumerate(ix[6:])
                ]
                val = np.zeros_like(M)
                for arr, bs in [(Y, pb), (Q, qb)]:
                    for i, bi in enumerate(bs):
                        val ^= arr[:, i, None] * binary(dot(bi, f), 16)
                assert np.array_equal(val, M), (val[1], M[1], g, shift)
                yield m, g, shift, Y, Q, pb, qb


def extraction(X, basis, seed, space, flags):
    H, L = X.shape
    r = 16
    rows = binary(X, r).reshape(H, L * r)
    ns = d._gf2_nullspace(rows)
    assert len(ns) >= 6
    ph = packed(ns[:6].reshape(6, L, r))
    rng = random.Random(seed)
    choices = []
    for w, limit in flags:
        opts = [
            (a, b, limit)
            for a in range(1, 1 << w)
            for b in range(a + 1, 1 << w)
            if (a ^ b) > b and not space.reduce(dot(a, basis) & dot(b, basis))[0]
        ]
        rng.shuffle(opts)
        choices.extend(opts)
    a = np.array(choices, dtype="u4")
    res = np.zeros((45, 3), "u4")
    n = lib.cover(r, L, 6, ptr(ph), len(a), ptr(a), seed, ptr(res))
    if not n:
        return None
    B = (
        binary(res[:, 1:], L)[:, :, :, None] * binary(res[:, 0], r)[:, None, None, :]
    ).reshape(90, -1)
    G = d._gf2_solve_mat(B.T, rows.T)
    assert G is not None and np.array_equal(B.T @ G & 1, rows.T)
    return [
        (s, u, v, pack(G[2 * i]), pack(G[2 * i + 1]))
        for i, (s, u, v) in enumerate(res.tolist())
    ]


def transform(w):
    z = w.copy()
    z ^= (w & 32) << 1
    return z


def terminal(base, delta, pairs):
    T = d.solve_terminal_hyperplane(vectors(delta), list(base.values()), pairs, 92, 4)
    assert T
    return T


def create_high(e, base, T, seed):
    live = base.copy()
    rng = random.Random(seed)
    sub = d._span(live.values())
    for _ in range(92 - len(base)):
        for _ in range(2000):
            a, b = [
                sum(1 << q for q in live if q != 128 and rng.randrange(2))
                for j in range(2)
            ]
            z = dot(a, live) & dot(b, live)
            if (z & T).bit_count() % 2 == z >> 92 and d._add(sub, z) is None:
                q = e.scratch(a, b, "high")
                live[q] = z
                break
        else:
            raise ValueError("high basis")
    return live


def retire(e, base, live, targets):
    mask = (1 << 92) - 1
    phi = d._choose_release_phi(
        [x & mask for x in live.values()],
        targets,
        [x & mask for x in base.values()],
        92,
    )
    hit = [w for w, v in live.items() if (v & phi).bit_count() % 2]
    q = hit[0]
    assert q >= 46
    for w in hit[1:]:
        live[w] ^= live[q]
        e.ops.append(("CX", q, w))
    ev = d._measure_single_quad(live, q, 93)
    assert ev
    e.measure(q, [tuple(x for x in t if x != 128) for t in ev[2]])


def finish(e, base, live):
    ev = d.combo_hmr_schedule(base, live, 93)
    assert ev is not None
    for t in ev:
        if t[0] == "C":
            e.ops.append(("CX", *t[1:]))
        else:
            e.measure(t[1], [tuple(x for x in p if x != 128) for p in t[2]])


def solve(k):
    p, n = ends(1473, k)
    x = transform(p)
    y = transform(n)
    delta = x ^ y
    base = {
        128: (1 << 93) - 1,
        **{4 + i: mon(1 << i, 93) for i in range(7)},
        **{17 + 7 * i: pack(x[::16, i] >> 6) for i in range(5)},
    }
    assert not (delta >> 6).any() and len(d._span(base.values())) == 13
    high, L, M, fan = blocks(delta, k)
    for m, g, shift, Y, Q, pb, qb in plan(M):
        f = functions(m)
        sp = Lin((v, 1 << i) for i, v in enumerate(f))
        pairs = []
        sizes = []
        for j, (A, b) in enumerate(((Y, pb), (Q, qb))):
            R = extraction(
                A,
                [dot(q, f) for q in b],
                121 + k + j,
                sp,
                [(4, 10), (5, 23), (6, 45)] if j else [(6, 45)],
            )
            if R is None:
                break
            sizes.append(len(R))
            pairs.extend(
                (dot(s, fan), dot(u, b), dot(v, b), h, t) for s, u, v, h, t in R
            )
        if len(pairs) != 90:
            continue
        chk = np.zeros((92, 16, 35), "u1")
        for s, a, b, h, t in pairs:
            for j in each(s):
                chk[:, :, j] ^= np.array([(h >> i) & 1 for i in range(92)], dtype="u1")[
                    :, None
                ] * binary(dot(a, f), 16) ^ np.array(
                    [(t >> i) & 1 for i in range(92)], dtype="u1"
                )[:, None] * binary(dot(b, f), 16)
        assert np.array_equal(chk, (binary(M, 16) @ binary(fan, 35)) & 1), (m, g, shift)
        T = terminal(base, delta, pairs)
        e = Emit()
        cx = [("CX", 16 + 7 * j, 17 + 7 * j) for j in range(5)]
        e.ops.extend(cx)
        live = create_high(e, base, T, k + 310)
        low = [pack(z) for z in L.T]
        for s, a, b, h, t in pairs:
            for j in each(s):
                low[j] ^= dot(a, f) & dot(b, f)
                high[j] ^= (h | (((h & T).bit_count() % 2) << 92)) & (
                    t | (((t & T).bit_count() % 2) << 92)
                )
        sol = Lin((v, 1 << q) for q, v in live.items())
        for i, t in enumerate(high):
            e.lin(sol.solve(t), 1 << i)
        fanlo = [sp.solve(x) for x in low]
        wires = [1, 2, 4, 8] + [0] * 8

        def apply(i):
            e.lin(wires[i], sum(1 << j for j, x in enumerate(fanlo) if x >> i & 1))

        for i in range(4):
            apply(i)
        for start, stop, todo in [(4, 7, pairs[:45]), (7, 12, pairs[45:])]:
            stack = []
            for i in range(start, stop):
                if not e.free:
                    retire(e, base, live, [z for p in todo for z in p[3:]])
                a, b = gates(m)[i - 4]
                u, v = dot(a, wires), dot(b, wires)
                q = e.scratch(u, v, "low")
                stack.append((q, u, v))
                wires[i] = 1 << q
                apply(i)
                lookup = Lin((v & ((1 << 92) - 1), 1 << q) for q, v in live.items())
                later = []
                for s, a, b, h, t in todo:
                    if (a | b) >> (i + 1):
                        later.append((s, a, b, h, t))
                        continue
                    e.gate(
                        lookup.solve(h) ^ dot(b, wires),
                        lookup.solve(t) ^ dot(a, wires),
                        s << 11,
                        "writes",
                    )
                todo = later
            assert not todo
            for q, u, v in reversed(stack):
                e.undo(q, u, v)
        finish(e, base, live)
        e.ops.extend(cx)
        raw = kc.encode_kmb(e.ops)
        for src, dst in [(p, n), (n, p)]:
            kc.simulate_symbolic(e.ops, 128, e.nb, 1473, 11, 7, 5, src, dst)
        return raw, dict(
            method="global polynomial flags",
            m=m,
            g=g,
            shift=shift,
            T=T,
            stats=e.stats,
            blocks=sizes,
        )
    raise RuntimeError("no cover")


if __name__ == "__main__":
    for k in [10, 12, 14]:
        raw, z = solve(k)
        print(k, z, peak())
        path = ROOT / f"flag{k}.kmb"
        path.write_bytes(raw)
        save(path.with_suffix(".json"), z)
