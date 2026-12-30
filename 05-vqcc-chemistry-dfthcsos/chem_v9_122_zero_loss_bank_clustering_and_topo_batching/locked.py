# SPDX-License-Identifier: Apache-2.0
"""Preserve B14 check values while exploring alternative last-ten-angle assignments."""

from polish import *


def solve(n):
    src = family("margin_polishmulti" + str(n))
    with np.load(src / "submission.npz") as z:
        data = dict(z)
    p = json.loads((family("margin_multi" + str(n)) / "plan.json").read_text())
    checks = np.array(p["checks"], int)
    table = (
        np.bitwise_count(
            (np.arange(64)[:, None] << (6 * np.arange(5)))[:, :, None] & checks
        )
        & 1
    ).astype(int) @ (1 << np.arange(n))
    q = data["angle_words"].copy()
    old = q.copy()
    e = data["tree_edges"]
    w, o, s, beta = v.native_inputs(data)
    with np.load("h1_screen.npz") as raw:
        h = raw["h"]
        nel = int(raw["electrons"])
    X = dm.reconstruct_x(data["U"], w)
    X = np.tril(X) + np.tril(X, -1).swapaxes(-2, -1)
    target = dm.build_h1_prime(h, s, beta, nel, o, X)
    val, basis = np.linalg.eigh(target)

    def state():
        U = dm.reconstruct_u_vectors(q[:76] / 64, e)
        U /= np.linalg.norm(U, axis=1, keepdims=True)
        a, b = linear_sum_assignment(-np.abs(U @ basis))
        lam = val[b]
        return U, lam, (U.T * lam) @ U - target

    trace = []
    steps = np.r_[np.arange(-6, 0), np.arange(1, 7)]
    cols = np.repeat(np.arange(10), len(steps))
    l, r = np.triu_indices(len(cols), 1)
    ok = cols[l] < cols[r]
    l = l[ok]
    r = r[ok]
    U, lam, D = state()
    best = (np.linalg.norm(D), q.copy())
    for sweep in range(32):
        temp = q[:76].copy()
        temp[:, 65:] = 0
        prefix = dm.reconstruct_u_vectors(temp / 64, e)
        for row in np.argsort(-abs(lam)):
            x = U[row]
            eig = lam[row]
            val0 = q[row, 65:].astype(int)
            f = (val0[cols] ^ (val0[cols] + np.tile(steps, 10))) & 63
            synd = table[f, cols % 5]
            f ^= (f & 32) << 1
            pair = synd[l] ^ synd[r]
            # Lookup legal third changes for each two-angle syndrome.
            idxs = np.argsort(pair)
            keys = pair[idxs]
            a = np.searchsorted(keys, synd)
            b = np.searchsorted(keys, synd, "right")
            t = np.repeat(np.arange(len(cols)), b - a)
            ix = idxs[
                np.arange(len(t)) + np.repeat(a - np.cumsum(b - a) + (b - a), b - a)
            ]
            valid = cols[r[ix]] < cols[t]
            ix = ix[valid]
            t = t[valid]
            same = np.flatnonzero(pair == 0)
            changes = np.zeros((len(ix) + len(same), 10), int)
            seq = np.arange(len(changes))
            for indices in (np.r_[l[ix], l[same]], np.r_[r[ix], r[same]]):
                changes[seq, cols[indices]] = f[indices]
            changes[: len(t)][np.arange(len(t)), cols[t]] = f[t]
            if not len(changes):
                continue
            ang = (changes ^ val0) * (np.pi / 64)
            V = np.tile(prefix[row], (len(ang), 1))
            for j, (u, vv) in enumerate(e[65:]):
                V[:, vv] = V[:, u] * np.sin(ang[:, j])
                V[:, u] *= np.cos(ang[:, j])
            V /= np.linalg.norm(V, axis=1, keepdims=True)
            loss = 2 * eig * ((V @ D * V).sum(1) - x @ D @ x) + 2 * eig * eig * (
                1 - (V @ x) ** 2
            )
            j = int(np.argmin(loss))
            if loss[j] < -1e-14:
                D += eig * (np.outer(V[j], V[j]) - np.outer(x, x))
                q[row, 65:] ^= changes[j].astype("u1")
        U, lam, D = state()
        cand = float(np.linalg.norm(D))
        if cand < best[0]:
            best = cand, q.copy()
        if cand > 0.01992:
            data["angle_words"] = q
            q, _, _ = screen(data, 65, 12)
            U, lam, D = state()
            if np.linalg.norm(D) < best[0]:
                best = np.linalg.norm(D), q.copy()
        trace.append((cand, np.linalg.norm(D)))
        if best[0] < 0.01992:
            break
    end, q = best
    x = analyze(q)
    assert x["M16"]["ranks"][14] == 30 - n and x["M8"]["ranks"][14] == 30 - n
    name = "margin_locked" + str(n)
    folder = family(name)
    data["angle_words"] = q
    np.savez(folder / "submission.npz", **data)
    np.save(folder / "tree_edges.npy", e)
    dump(folder / "metrics.json", x)
    dump(
        folder / "plan.json",
        dict(
            source=src.name,
            source_sha256=sha(src / "submission.npz"),
            screen_trace=trace,
            screen_after=end,
            peak_rss=peak(),
            npz_sha256=sha(folder / "submission.npz"),
            changes=[[i, j, q[i, j]] for i, j in np.argwhere(old != q)],
        ),
    )
    print(name, trace, end, x["M16"]["total"], peak(), flush=True)


if __name__ == "__main__":
    for n in sys.argv[1:]:
        solve(int(n))
