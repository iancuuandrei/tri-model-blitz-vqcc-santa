# SPDX-License-Identifier: Apache-2.0
"""Match rows to low-bit checks inside the primary high-color bins. Fixed W, no refit."""

from metrics import *
from scipy.optimize import linear_sum_assignment
from dfthcsos.scoreinfra import dfthc_math as dm


def signals(z):
    q = z["angle_words"]
    e = z["tree_edges"]
    w = z["W"]
    u = np.zeros((len(q), 76))
    u[:, 0] = 1
    amps = []
    for (i, j), a in zip(e, q.T):
        amps.append(abs(u[:, i]).copy())
        u[:, j] = u[:, i] * np.sin(np.pi * a / 64)
        u[:, i] *= np.cos(np.pi * a / 64)
    ident = z["H2_I"] - w.sum(1)
    lam = np.abs((w * ident[:, None, :]).sum(2)).ravel()
    weight = np.r_[
        np.full(76, 2.0), np.hypot(lam * 3, 0.17 * np.linalg.norm(w, axis=2).ravel())
    ]
    return np.array(amps)[-10:] * weight[None, :]


def parity(x, m):
    return np.bitwise_count(x & m) & 1


def run(level, budget):
    src = family("margin_cluster")
    with np.load(src / "submission.npz") as z:
        data = dict(z)
    p = json.loads((src / "plan.json").read_text())
    q = data["angle_words"]
    e = data["tree_edges"]
    A = len(q)
    v = bits(q[:, 65:70] ^ q[:, 70:])[:, :, :6].reshape(A, 30)
    word = v.astype("uint32") @ (1 << np.arange(30, dtype="uint32"))
    mask = p["parity"]["mask"]
    color = parity(word, mask)
    idx = np.arange(A)
    assert np.array_equal(color, color[idx // 16 * 16])
    # Force level more linear combinations to equal functions of the three low address bits.
    amp = signals(data)
    r, b, c = data["W"].shape
    bins = []
    for lo, hi in [(0, 76)] + [(s, s + b) for s in range(76, A, b)]:
        for i in [0, 1]:
            ix = idx[lo:hi][color[lo:hi] == i]
            if len(ix):
                bins.append(ix)
    rng = np.random.default_rng(122 + level)
    best = np.inf
    num = 1 << level
    for attempt in range(budget):
        checks = rng.integers(1, 1 << 30, size=level, dtype="uint32")
        mat = np.array([(int(m) >> np.arange(30)) & 1 for m in [mask, *checks]], "u1")
        if gf(mat) < level + 1:
            continue
        syn = parity(word[:, None], checks[None, :]).astype(int) @ (
            1 << np.arange(level)
        )
        low = (
            np.arange(8) % num
            if level <= 3
            else np.r_[0, rng.choice(np.arange(1, num), 7, replace=False)]
        )

        # Find the cheapest individual angle change per syndrome. Each replacement
        # is re-encoded in the original sign frame and must preserve the first parity.
        cost = np.full((A, num), np.inf)
        choice = np.zeros((A, num), int)
        cost[:, 0] = 0
        for lane in range(5):
            flips = np.arange(1, 64, dtype="uint32") << (6 * lane)
            flips = flips[parity(flips, mask) == 0]
            toggles = parity(flips[:, None], checks).astype(int) @ (
                1 << np.arange(level)
            )
            for j in (lane, lane + 5):
                a = q[:, 65 + j].astype(int)
                for f, sy in zip(flips >> (6 * lane), toggles):
                    if sy == 0:
                        continue
                    flip = int(f) ^ (int(f & 32) << 1)
                    d = abs(a - (a ^ flip))
                    rate = (np.minimum(d, 128 - d) * amp[j]) ** 2
                    take = rate < cost[:, sy]
                    cost[take, sy] = rate[take]
                    choice[take, sy] = (65 + j) * 128 + flip
        if not np.isfinite(cost).all():
            continue
        order = np.empty(A, int)
        score = 0.0
        for ix in bins:
            prices = cost[ix[:, None], syn[ix, None] ^ low[ix % 8]]
            a, t = linear_sum_assignment(prices)
            order[ix[t]] = ix[a]
            score += float(prices[a, t].sum())
            if score >= best:
                break
        if score >= best:
            continue
        best = score
        changes = choice[order, syn[order] ^ low[idx % 8]]
        y = q[order].copy()
        ix = np.flatnonzero(changes)
        y[ix, changes[ix] // 128] ^= (changes[ix] % 128).astype("u1")
        info = dict(
            checks=checks,
            trial=attempt,
            extra=level,
            low=low,
            mask=mask,
            objective=score,
            changes=len(ix),
            onebody_changes=int((ix < 76).sum()),
            edits=[[i, changes[i] // 128, changes[i] % 128] for i in ix],
            permutation_of_cluster=order,
        )
        keep = y.copy(), info
    if not np.isfinite(best):
        return
    y, rec = keep
    order = rec["permutation_of_cluster"]
    w = data["W"].reshape(-1, c)[order[76:] - 76].reshape(r, b, c)
    u = dm.reconstruct_u_vectors(y / 64, e)
    u0 = dm.reconstruct_u_vectors(q[order] / 64, e)
    du = np.linalg.norm(u - u0, axis=1)
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    data.update(angle_words=y, W=w, U=u[76:].reshape(r, b, 76))
    x = analyze(y)
    assert x["M16"]["ranks"][14] <= 29 - level and x["M8"]["ranks"][14] <= 29 - level
    folder = family(f"margin_repair{level}")
    np.savez(folder / "submission.npz", **data)
    np.save(folder / "tree_edges.npy", e)
    rec.update(
        max_u_change=float(du.max()),
        changed_vectors=int((du > 1e-14).sum()),
        changed_h1_vectors=int((du[:76] > 1e-14).sum()),
        budget=budget,
        peak_rss=peak(),
        npz_sha256=sha(folder / "submission.npz"),
    )
    dump(folder / "plan.json", rec)
    dump(folder / "metrics.json", x)
    print(
        level,
        best,
        rec["changes"],
        rec["changed_vectors"],
        rec["changed_h1_vectors"],
        rec["max_u_change"],
        x["M16"]["ranks"][14],
        peak(),
        flush=True,
    )


if __name__ == "__main__":
    for level in range(1, 6):
        run(level, int(sys.argv[1]))
