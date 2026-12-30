# SPDX-License-Identifier: Apache-2.0
"""Discrete H1 screening and coordinate minimization outside the locked batch pair."""

from metrics import *
from dfthcsos import verify as v
from dfthcsos.scoreinfra import dfthc_math as dm
from scipy.optimize import linear_sum_assignment


def screen(z, last=65, sweeps=50):
    q = z["angle_words"].copy()
    e = z["tree_edges"]
    w, o, s, beta = v.native_inputs(z)
    with np.load("h1_screen.npz") as raw:
        h = raw["h"]
        nel = int(raw["electrons"])
    u = dm.reconstruct_u_vectors(q[76:] / 64, e).reshape(z["U"].shape)
    u /= np.linalg.norm(u, axis=2, keepdims=True)
    X = dm.reconstruct_x(u, w)
    X = np.tril(X) + np.tril(X, -1).swapaxes(-2, -1)
    target = dm.build_h1_prime(h, s, beta, nel, o, X)
    val, basis = np.linalg.eigh(target)

    def state():
        U = dm.reconstruct_u_vectors(q[:76] / 64, e)
        U /= np.linalg.norm(U, axis=1, keepdims=True)
        a, b = linear_sum_assignment(-np.abs(U @ basis))
        lam = val[b]
        return U, lam, (U.T * lam) @ U - target

    U, lam, D = state()
    start = np.linalg.norm(D)
    pairs = []
    for j in range(last):
        for d in (-1, 1):
            pairs.append((j, d))
    J, T = np.array(pairs).T
    best = (start, q.copy())
    for _ in range(sweeps):
        if best[0] < 0.01989:
            break
        test = np.repeat(q[:76, None, :], len(pairs), axis=1)
        test[:, np.arange(len(J)), J] = (test[:, np.arange(len(J)), J] + T) & 127
        V = dm.reconstruct_u_vectors(test.reshape(-1, 75) / 64, e).reshape(76, -1, 76)
        V /= np.linalg.norm(V, axis=2, keepdims=True)
        n = 0
        for row in np.argsort(-abs(lam)):
            x = U[row]
            y = V[row]
            l = lam[row]
            change = 2 * l * ((y @ D * y).sum(1) - x @ D @ x) + 2 * l * l * (
                1 - (y @ x) ** 2
            )
            chart = (test[row, np.arange(len(J)), J] >> 6) ^ (
                (test[row, np.arange(len(J)), J] >> 5) & 1
            )
            wanted = (q[row, J] >> 6) ^ ((q[row, J] >> 5) & 1)
            change[chart != wanted] = np.inf
            j = int(np.argmin(change))
            if change[j] < -1e-14:
                D += l * (np.outer(y[j], y[j]) - np.outer(x, x))
                q[row, J[j]] = test[row, j, J[j]]
                n += 1
        U, lam, D = state()
        if np.linalg.norm(D) < best[0]:
            best = (np.linalg.norm(D), q.copy())
        if not n:
            break
    return best[1], float(start * 1000), float(best[0] * 1000)


def refine(n):
    src = family(n)
    with np.load(src / "submission.npz") as z:
        data = dict(z)
    old = data["angle_words"]
    q, start, end = screen(data, 60 if n.startswith("champ") else 65)
    changes = np.argwhere(old != q)
    # Restore the original bank parity after swapping rows, including any
    # one-body correction crossing the signed chart boundary. Changes to
    # non-root angles are constrained below to the original chart.
    if n.startswith("margin"):
        parity = (q[:, 0] >> 6) ^ ((q[:, 0] >> 5) & 1)
        q[:, 0] ^= parity << 6
    name = n.replace("_", "_polish")
    p = family(name)
    data["angle_words"] = q
    u = dm.reconstruct_u_vectors(q[76:] / 64, data["tree_edges"]).reshape(
        data["U"].shape
    )
    data["U"] = u / np.linalg.norm(u, axis=2, keepdims=True)
    np.savez(p / "submission.npz", **data)
    np.save(p / "tree_edges.npy", data["tree_edges"])
    info = analyze(q)
    dump(p / "metrics.json", info)
    dump(
        p / "plan.json",
        dict(
            source=n,
            source_sha256=sha(src / "submission.npz"),
            screen_before=start,
            screen_after=end,
            peak_rss=peak(),
            npz_sha256=sha(p / "submission.npz"),
            changes=[[i, j, q[i, j]] for i, j in np.argwhere(old != q)],
        ),
    )
    print(
        name,
        len(changes),
        start,
        end,
        info["M16"]["total"],
        info["M8"]["total"],
        peak(),
        flush=True,
    )


if __name__ == "__main__":
    for n in sys.argv[1:]:
        refine(n)
