# SPDX-License-Identifier: Apache-2.0
"""Screen one-word two-body corrections to H1 without touching the locked pair."""

from polish import *


def run():
    src = family("margin_pair20")
    with np.load(src / "submission.npz") as z:
        data = dict(z)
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
    u = dm.reconstruct_u_vectors(q / 64, e)
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    U = u[:76]
    weights = np.r_[np.zeros(76), (w * o[:, None, :]).sum(2).ravel()]

    def assess(H):
        val, basis = np.linalg.eigh(H)
        a, b = linear_sum_assignment(-np.abs(U @ basis))
        D = (U.T * val[b]) @ U - H
        g = D - (basis[:, b] * np.sum((U @ D) * U, axis=1)) @ basis[:, b].T
        return float(np.linalg.norm(D)), g

    best, grad = assess(target)
    rng = np.random.default_rng(122)
    trace = [best]
    for step in range(10):
        options = []
        for _ in range(3):
            n = 3000
            rows = rng.integers(76, len(q), n)
            col = rng.integers(0, 65, n)
            ang = q[rows, col]
            t = (ang + rng.choice([-1, 1], n)) & 127
            ok = (((ang ^ t) >> 6) ^ ((ang ^ t) >> 5)) & 1 == 0
            tab = q[rows].copy()
            tab[np.arange(n), col] = t
            V = dm.reconstruct_u_vectors(tab / 64, e)
            V /= np.linalg.norm(V, axis=1, keepdims=True)
            L = weights[rows]
            B = u[rows]
            penalty = np.linalg.norm(V - B, axis=1) * np.linalg.norm(
                w.reshape(-1, w.shape[-1])[rows - 76], axis=1
            )
            change = 2 * L * (
                (V @ grad * V).sum(1) - (B @ grad * B).sum(1)
            ) + 2 * L * L * (1 - (V * B).sum(1) ** 2)
            change[~ok | (penalty > 0.0008)] = np.inf
            for j in np.argpartition(change, 16)[:16]:
                if change[j] < 0:
                    options.append(
                        (
                            float(change[j]),
                            int(rows[j]),
                            int(col[j]),
                            int(t[j]),
                            V[j].copy(),
                        )
                    )
        win = None
        for _, i, j, t, new in options:
            H = target - weights[i] * (np.outer(new, new) - np.outer(u[i], u[i]))
            score, G = assess(H)
            if score < best:
                best = score
                win = (H, G, i, j, t, new)
        if not win:
            break
        target, grad, i, j, t, new = win
        q[i, j] = t
        u[i] = new
        trace.append(best)
        if best < 0.01995:
            break
    print("H1", trace, peak(), flush=True)
    folder = family("margin_rank20")
    data["angle_words"] = q
    data["U"] = u[76:].reshape(data["U"].shape)
    np.savez(folder / "submission.npz", **data)
    np.save(folder / "tree_edges.npy", e)
    x = analyze(q)
    assert x["M16"]["ranks"][14] == 20 and x["M8"]["ranks"][14] == 20
    dump(folder / "metrics.json", x)
    dump(
        folder / "plan.json",
        dict(
            source=src.name,
            source_sha256=sha(src / "submission.npz"),
            screen_trace=trace,
            screen_after=best,
            peak_rss=peak(),
            npz_sha256=sha(folder / "submission.npz"),
            changes=[[i, j, q[i, j]] for i, j in np.argwhere(old != q)],
        ),
    )


if __name__ == "__main__":
    run()
