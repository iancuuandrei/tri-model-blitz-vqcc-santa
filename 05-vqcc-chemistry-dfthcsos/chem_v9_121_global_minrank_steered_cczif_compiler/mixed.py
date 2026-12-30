# SPDX-License-Identifier: Apache-2.0
"""All-wire steered cache, joint product reuse, arbitrary output relations.
No assumption that a changed cache acts by a permutation of addresses."""

from grouped import *
from trials import E, stream, proof, case
from audit import fixture

lib.minrank.argtypes = [I] * 5 + [P] * 7


def mat(v, H):
    return np.array([[(z >> j) & 1 for z in v] for j in range(H)], "u1")


def replay(a, r, k, seed, points, widths, helpers, pure=0, gl=True, identity=False):
    borrow5 = a == 1216
    if borrow5:
        x, y = ends(1219, 0)
        x = x[:a] & 63
        y = y[:a] & 63
        src = dict(source="1219 reference crop to 1216, sign-projected", chemical=False)
    else:
        x, y, src = case(a, r, k)
    X, fan, hi, lo = E.tensor(x ^ y, 16)
    H = len(X)
    assert len(fan) == r and H <= 79
    ns = (a - 1).bit_length()
    e = stream.Emit()
    carrier = [17 + 7 * j for j in range(5)] if borrow5 else []
    bracket = [("CX", q - 1, q) for q in carrier]
    e.ops.extend(bracket)
    if ns == 10:
        e.free.add(10)
    low = {128: 65535, **{j: mon(1 << j) for j in range(4)}}
    layers = []
    L = Lin((v, 1 << q) for q, v in low.items())
    for j in range(1, 16):
        if j.bit_count() < 2:
            continue
        u = L.solve(mon(j & -j))
        v = L.solve(mon(j ^ (j & -j)))
        if len(layers) < len(carrier):
            t = carrier[len(layers)]
            e.gate(u, v, 1 << t, "sign_low")
        else:
            t = e.scratch(u, v, "low")
        L.add(mon(j), 1 << t)
        layers.append((t, u, v))
    live = [
        {128: (1 << H) - 1, **{i: mon(1 << (i - 4), H) for i in range(4, ns)}}
        for _ in range(1 + len(points))
    ]
    lookup = [Lin((v, 1 << q) for q, v in m.items()) for m in live]
    rng = random.Random(seed)
    shifts = []
    for j in range(H - len(live[0])):
        for attempt in range(5000):
            # Both controls may read every older mixed product and any address
            # wire. Insist on full simultaneous rank on each exceptional slice.
            u, v = [
                sum(1 << q for q in live[0] if q != 128 and rng.randrange(2))
                for _ in range(2)
            ]
            c, b = (
                (0, 0)
                if j < pure or identity
                else (rng.getrandbits(len(points)), rng.getrandbits(len(points)))
            )
            if not (c | b) and j >= pure and not identity:
                continue
            z = []
            for i, mp in enumerate(live):
                val = (dot(u, mp) ^ (mp[128] if i and c >> (i - 1) & 1 else 0)) & (
                    dot(v, mp) ^ (mp[128] if i and b >> (i - 1) & 1 else 0)
                )
                if not lookup[i].reduce(val)[0]:
                    break
                z.append(val)
            if len(z) == len(live):
                break
        else:
            raise ValueError("simultaneous decoder rank")
        U = u ^ L.solve(sum(1 << points[i] for i in each(c)))
        V = v ^ L.solve(sum(1 << points[i] for i in each(b)))
        q = e.scratch(U, V, "mixed" if c | b else "pure")
        shifts.append([u, v, c, b])
        layers.append((q, U, V))
        for i, val in enumerate(z):
            live[i][q] = val
            assert lookup[i].add(val, 1 << q)
    masks = [j for j in range(1, 16) if j not in points]
    raw, kills = grouped(X[:, masks], fan, widths, seed, gl)
    pairs = []
    for s, f, g, h, t in raw:
        f = sum(1 << masks[j] for j in each(f))
        g = sum(1 << masks[j] for j in each(g))
        u = lookup[0].solve(h)
        v = lookup[0].solve(t)
        pairs.append([s, u, v, L.solve(g), L.solve(f)])
        for i in each(s):
            hi[i] ^= h & t
            lo[i] ^= f & g
    # Affine spills are propagated through the actual steered decoder
    # so non-multiplicative changes of high basis are handled exactly.
    base = [lookup[0].solve(h) for h in hi]
    for j, v in enumerate(base):
        w = lo[j] ^ (65535 if lo[j] & 1 else 0)
        for p in points:
            w &= ~(1 << p)
        e.lin(v ^ L.solve(w), 1 << j)
    bits = np.unpackbits((x ^ y)[..., None], axis=-1, bitorder="little")[
        :, :, :7
    ].reshape(a, 35)
    tail = []
    evidence = []
    n = len(pairs)
    fans = np.array([p[0] for p in pairs], "u8")
    for i, (p, num) in enumerate(zip(points, helpers), 1):
        mp = live[i]
        jlen = len(bits[p::16])
        fg = mat([dot(o, mp) for t in pairs for o in t[1:3]], jlen)
        residual = (
            bits[p::16]
            ^ mat([dot(q, mp) for q in base], jlen)
            ^ ((fg[:, ::2] & fg[:, 1::2]) @ binary(fans.astype("i8"), 35) & 1)
        )
        target = np.ascontiguousarray(
            residual.astype("u8") @ (np.uint64(1) << np.arange(35, dtype="u8"))
        )
        # Restrict to the active fanout quotient, including any pure-high
        # directions introduced by the non-permutation decoder.
        U = Lin()
        directions = []
        for t in list(fans) + list(target):
            if U.add(int(t)):
                directions.append(int(t))
        pivot, _ = d._gf2_col_basis(binary(directions, 35))

        def coords(z):
            return sum(((int(z) >> j) & 1) << i for i, j in enumerate(pivot))

        compressed = np.array([coords(t) for t in fans], dtype="u8")
        rhs = np.array([coords(t) for t in target], dtype="u8")
        size = len(pivot)
        best = None
        for trial in range(5):
            labels = np.array([j % (num + 1) for j in range(jlen)], "u4")
            rng.shuffle(labels)
            choices = [1 << j for j in range(size)]
            if trial:
                rng.shuffle(choices)
            if trial >= 2:
                choices = [rng.randrange(1, 1 << size) for _ in range(size)] + choices
            choices = np.array(
                choices + [rng.randrange(1, 1 << size) for _ in range(48)], "u8"
            )
            ans = np.zeros((num + 1, n * 2), "u1")
            acc = np.zeros(size, "u8")
            got = lib.minrank(
                jlen,
                size,
                n,
                num + 1,
                len(choices),
                *[ptr(v) for v in [labels, compressed, fg, rhs, choices, ans, acc]],
            )
            ans = ans.reshape(num + 1, n, 2)[:, :, ::-1].reshape(num + 1, 2 * n).copy()
            select = ans[labels]
            diff = ((fg ^ select)[:, ::2] & (fg ^ select)[:, 1::2]) ^ (
                fg[:, ::2] & fg[:, 1::2]
            )
            R = residual ^ ((diff @ binary(fans.astype("i8"), 35)) & 1)
            classes = R[[np.flatnonzero(labels == z)[0] for z in range(num + 1)]]
            R = R ^ classes[labels]
            assert not (
                (R[:, pivot] @ binary(acc[:got].astype("i8"), size).T) & 1
            ).any()
            idx, out = d._gf2_col_basis(R)
            if best is None or len(idx) < best[0]:
                best = len(idx), idx, out, R, classes, ans, labels, got
            if not len(idx):
                break
        residual_rank, idx, out, R, classes, ans, labels, got = best
        pt = L.solve(1 << p)
        controls = [pt]
        for j in range(1, num + 1):
            q = lookup[i].solve(pack(labels == j))
            v = e.scratch(q, pt, "helper")
            layers.append((v, q, pt))
            controls.append(1 << v)
            controls[0] ^= 1 << v
        for row, ctrl, add in zip(ans, controls, classes):
            e.lin(ctrl, pack(add))
            for j in np.flatnonzero(row):
                pairs[j // 2][3 + j % 2] ^= ctrl
        for j, s in zip(idx, out):
            tail.append((lookup[i].solve(pack(R[:, j])), pt, s))
        evidence.append(
            dict(
                point=p,
                classes=num + 1,
                projections=got,
                rank=residual_rank,
                dimension=size,
                labels=labels.tolist(),
                reads=int(ans.sum()),
            )
        )
    for s, u, v, z, w in pairs:
        e.gate(u ^ z, v ^ w, s << 11, "writes")
    for u, v, s in tail:
        e.gate(u, v, s << 11, "tail")
    for q, u, v in reversed(layers):
        if q in carrier:
            e.gate(u, v, 1 << q, "sign_restore")
        else:
            e.undo(q, u, v)
    if borrow5:
        e.ops.extend(bracket)
        x = x ^ ((x & 32) << 1)
        y = y ^ ((y & 32) << 1)
    ops = e.ops
    if ns == 10:

        def move(q):
            return 127 if q == 10 else q if q < 10 else q - 1

        ops = [
            (op[0], *(move(v) for v in op[1:]))
            if op[0] in ("CX", "CCX", "X")
            else (op[0], *(move(v) for v in op[1:-1]), op[-1])
            for op in ops
        ]
    proof(ops, 128, x, y, not borrow5)
    m = dict(
        fixture=src,
        config=[a, r, k, seed, points, widths, helpers, pure, gl, identity],
        stats=e.stats,
        shifted_both=sum(bool(c and b) for u, v, c, b in shifts),
        shifts=shifts,
        points=evidence,
        kills=kills,
        peak=peak(),
    )
    return x, y, ops, m


def job(name, *cfg):
    x, y, ops, m = replay(*cfg)
    print(
        name,
        m["stats"],
        m["shifted_both"],
        [(e["projections"], e["rank"]) for e in m["points"]],
        peak(),
        flush=True,
    )
    f = ROOT / "pool" / f"{name}.kmb"
    f.write_bytes(kc.encode_kmb(ops, ns=(len(x) - 1).bit_length()))
    save(f.with_suffix(".json"), m)


if __name__ == "__main__":
    job("steer1219", 1219, 30, 0, 121, [6, 7, 15], [8, 8, 7, 7], [1, 1, 0])
    for a in [1016, 1021]:
        for r, width in [(30, [6] * 5), (24, [6] * 4), (20, [7, 7, 6]), (16, [8, 8])]:
            job(f"steer{a}_{r}", a, r, 1, 121, [6, 7, 15], width, [5, 5, 5])
