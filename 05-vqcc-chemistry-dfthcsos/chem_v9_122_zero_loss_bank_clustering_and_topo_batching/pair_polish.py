# SPDX-License-Identifier: Apache-2.0
"""Two-coordinate one-body moves, keeping the final ten encoded angles fixed."""

from polish import *


def pair(n):
    src = family(n)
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
    val, basis = np.linalg.eigh(target)

    def state():
        U = dm.reconstruct_u_vectors(q[:76] / 64, e)
        U /= np.linalg.norm(U, axis=1, keepdims=True)
        a, b = linear_sum_assignment(-np.abs(U @ basis))
        lam = val[b]
        return U, lam, (U.T * lam) @ U - target

    trace = []
    steps = np.array([-2, -1, 1, 2])
    J = np.repeat(np.arange(65), len(steps))
    T = np.tile(steps, 65)
    a, b = np.triu_indices(len(J), 1)
    ok = J[a] != J[b]
    a = a[ok]
    b = b[ok]
    U, lam, D = state()
    best = (np.linalg.norm(D), q.copy())
    for sweep in range(6):
        for row in np.argsort(-abs(lam)):
            x = U[row]
            eig = lam[row]

            def energy(V):
                return 2 * eig * ((V @ D * V).sum(1) - x @ D @ x) + 2 * eig * eig * (
                    1 - (V @ x) ** 2
                )

            vec = q[row].copy()
            t = (vec[J] + T) & 127
            unsafe = (((t ^ vec[J]) >> 6) ^ ((t ^ vec[J]) >> 5)) & 1
            single = np.tile(vec, (len(J), 1))
            single[np.arange(len(J)), J] = t
            V = dm.reconstruct_u_vectors(single / 64, e)
            diff = V - x
            est = energy(V)
            est[unsafe > 0] = np.inf
            # Include pairs that individually increase the error. Exact
            # acceptance uses normalized vectors from both rotations.
            approx = est[a] + est[b] + (4 * eig * eig * (diff @ diff.T))[a, b]
            picks = np.argpartition(approx, 160)[:160]
            aa, bb = a[picks], b[picks]
            tab = single[aa].copy()
            tab[np.arange(len(aa)), J[bb]] = t[bb]
            block = np.vstack([single[unsafe == 0], tab])
            V = dm.reconstruct_u_vectors(block / 64, e)
            V /= np.linalg.norm(V, axis=1, keepdims=True)
            loss = energy(V)
            j = int(np.argmin(loss))
            if loss[j] < -1e-14:
                D += eig * (np.outer(V[j], V[j]) - np.outer(x, x))
                q[row] = block[j]
        U, lam, D = state()
        cand = float(np.linalg.norm(D))
        trace.append(cand)
        if cand < best[0]:
            best = cand, q.copy()
        if best[0] < 0.01997:
            break
    end, q = best
    x = analyze(q)
    assert x["M16"]["ranks"][14] == 20 and x["M8"]["ranks"][14] == 20
    folder = family("margin_pair20")
    data["angle_words"] = q
    np.savez(folder / "submission.npz", **data)
    np.save(folder / "tree_edges.npy", e)
    dump(folder / "metrics.json", x)
    dump(
        folder / "plan.json",
        dict(
            source=n,
            source_sha256=sha(src / "submission.npz"),
            screen_trace=trace,
            screen_after=end,
            peak_rss=peak(),
            npz_sha256=sha(folder / "submission.npz"),
            changes=[[i, j, q[i, j]] for i, j in np.argwhere(old != q)],
        ),
    )
    print(n, trace, end, x["M16"]["total"], peak(), flush=True)


if __name__ == "__main__":
    pair("margin_locked10")
