# SPDX-License-Identifier: Apache-2.0
"""Legal permutations, commuting Givens order, and root sign gauge for FeMoCo."""

from exact16 import *
import random
from dfthcsos.scoreinfra import dfthc_math as dm


def topo(q, e, free, seed=122, same_lane=False):
    # Nearest previous use on each vertex suffices by transitivity.
    last = {}
    arcs = set()
    for j, edge in enumerate(e):
        for v in edge:
            if v in last:
                arcs.add((last[v], j))
            last[v] = j
    adj = [[] for _ in range(75)]
    for i, j in arcs:
        adj[i].append((i, j))
        adj[j].append((i, j))
    # Cost of each possible XOR includes omitted mask weights, one-bit
    # differences. Cache all 2,775 pairs.
    z = np.column_stack([q, np.zeros(len(q), "u1")])
    y = z.copy()
    for b in (1, 2, 4, 8):
        ix = np.arange(len(y))
        j = ix[ix & b != 0]
        y[j] ^= y[j ^ b]
    anf = np.vstack([y[j::16] for j in (9, 11, 13)])

    def table(v):
        return [int.from_bytes(np.ascontiguousarray(col), "little") for col in v.T]

    a = table(anf)
    x = table(z)
    cost = [
        [8 * (u ^ v).bit_count() + (s ^ t).bit_count() for v, t in zip(a, x)]
        for u, s in zip(a, x)
    ]
    pos = list(range(75))
    order = pos.copy()

    def value(j):
        return cost[order[j]][order[j - 5] if j >= 5 else 75]

    old = score = best = sum(map(value, pos))
    win = order.copy()
    rng = random.Random(seed)
    accepted = legal = 0
    for it in range(35000):
        i, j = rng.sample(free, 2)
        if same_lane and i % 5 != j % 5:
            continue
        u, v = order[i], order[j]
        pos[u], pos[v] = j, i
        if all(pos[l] < pos[r] for l, r in adj[u] + adj[v]):
            legal += 1
            near = {t for t in (i, j, i + 5, j + 5) if t < 75}
            before = sum(map(value, near))
            order[i], order[j] = v, u
            change = sum(map(value, near)) - before
            if change <= 0 or rng.random() < np.exp(
                -change / max(1.0, 520 * (1 - (it % 7000) / 7000))
            ):
                score += change
                accepted += 1
                if score < best:
                    best = score
                    win = order.copy()
                continue
            order[i], order[j] = u, v
        pos[u], pos[v] = i, j
    assert all(win.index(l) < win.index(r) for l, r in arcs)
    return np.array(win), dict(
        before=old,
        after=best,
        attempts=35000,
        legal=legal,
        accepted=accepted,
        precedence_arcs=len(arcs),
    )


def save_variant(n, name, ix, edges, flips, extra):
    with np.load(FILES[n]) as z:
        arr = dict(z)
    q = arr["angle_words"]
    e = arr["tree_edges"]
    w = arr["W"]
    r, b, c = w.shape
    assert np.array_equal(np.sort(ix[:76]), np.arange(76)) and np.array_equal(
        np.sort(ix), np.arange(len(q))
    )
    assert np.array_equal(np.sort(edges), np.arange(75)) and edges[0] == 0
    rr = (ix[76:] - 76).reshape(r, b)
    rho = rr[:, 0] // b
    assert np.all(rr // b == rho[:, None]) and sorted(rho) == list(range(r))
    y = q[ix][:, edges].copy()
    y[:, 0] ^= flips.astype("u1") << 6
    f = e[edges]
    u0 = dm.reconstruct_u_vectors(q / 64, e)[ix]
    u = dm.reconstruct_u_vectors(y / 64, f)
    err = float(np.max(abs(u - u0 * (1 - 2 * flips.astype(int))[:, None])))
    assert err < 1e-13
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    arr.update(
        angle_words=y,
        tree_edges=f,
        U=u[76:].reshape(r, b, 76),
        W=w.reshape(-1, c)[rr],
        H2_I=arr["H2_I"][rho],
    )
    p = family(name)
    np.savez(p / "submission.npz", **arr)
    np.save(p / "tree_edges.npy", f)
    x = analyze(y)
    dump(p / "metrics.json", x)
    rec = dict(
        source=n,
        source_sha256=sha(FILES[n]),
        npz_sha256=sha(p / "submission.npz"),
        row_new_to_old=ix,
        edge_new_to_old=edges,
        group_new_to_old=rho,
        root_flip_rows=np.flatnonzero(flips),
        max_vector_error=err,
        **extra,
    )
    dump(p / "plan.json", rec)
    print(
        name,
        err,
        x["M16"]["ranks"],
        x["M8"]["ranks"],
        x["anf_total"],
        x["L12"],
        peak(),
        flush=True,
    )


def affine(q, b):
    # Preserve all group boundaries and tail, use only free address CX gates.
    i = np.arange(len(q))
    best = None
    for m in range(1, 1024):
        order = i ^ ((np.bitwise_count((i >> 1) & m) & 1).astype(int))
        if order.max() >= len(q) or not np.array_equal(
            np.maximum(-1, (i - 76) // b), np.maximum(-1, (order - 76) // b)
        ):
            continue
        y = q[order]
        a = analyze(y)
        score = (a["M16"]["total"], -len(a["L12"]), a["anf_total"])
        if best is None or score < best[0]:
            best = score, m, order
    return best


def create(n):
    z = np.load(FILES[n])
    q = z["angle_words"]
    e = z["tree_edges"]
    r, b, c = z["W"].shape
    if n == "champ" or n in ("F03", "F07"):
        val, mask, ix = affine(q, b)
        # Freeze the trained follower endpoints. Optimize a short prefix and
        # put the result through the same circuit tests as the full table.
        perm, info = topo(
            q[ix],
            e,
            list(range(1, 15 if n == "champ" else 5)),
            same_lane=(n == "champ"),
        )
        if n == "champ":
            save_variant(
                n,
                n + "_keep",
                ix,
                np.arange(75),
                np.zeros(len(q), bool),
                dict(affine_mask=mask),
            )
            save_variant(
                n,
                n + "_prefix",
                ix,
                perm,
                (q[ix, 0] >> 6),
                dict(affine_mask=mask, topo=info),
            )
        else:
            save_variant(
                n,
                n + "_keep",
                ix,
                perm,
                q[ix, 0] >> 6,
                dict(affine_mask=mask, topo=info),
            )
    if n in ("F03", "F07", "margin", "b24", "champ"):
        # Optimize all edges, then enforce a pure-high parity in the selected order.
        canonical = q.copy()
        canonical[:, 0] &= 63
        perm, info = topo(canonical, e, list(range(1, 75)))
        y = canonical[:, perm]
        if n == "margin":
            result = lookup16(y, 14)
        else:
            result = None
        if not result:
            result = search(y, r, b, 14, 8, 8192)
        if result:
            col, match, hint = result
            ix = partition(y, b, hint["m"], col, match)
        else:
            hint = {"fallback": "gray-only"}
            idx = np.random.default_rng(122).permutation(r)
            match = [(j, 0, 0, 0) for j in [-1, *idx]]
            ix = partition(y, b, 16, np.zeros(len(y), "u1"), match)
        stages = dict(
            topology_only=analyze(canonical[:, perm]),
            row_only=analyze(q[ix]),
            gauge_only=analyze(canonical),
            row_topo=analyze(q[ix][:, perm]),
        )
        root = q[ix, 0] >> 6
        start = np.arange(0, len(q), 16)
        flips = (np.add.reduceat(root, start) * 2 > np.diff(np.r_[start, len(q)]))[
            np.arange(len(q)) // 16
        ]
        if n == "champ":
            flips = root
        stages["zero_root"] = analyze(y[ix])
        save_variant(
            n,
            n + "_cluster",
            ix,
            perm,
            flips,
            dict(topo=info, parity=hint, ablations=stages),
        )


if __name__ == "__main__":
    for n in sys.argv[1:]:
        create(n)
