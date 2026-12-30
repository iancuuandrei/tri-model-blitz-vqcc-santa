# SPDX-License-Identifier: Apache-2.0
"""Least weighted small changes for a prescribed linear check on a batch."""

from repair import *


def solver(q, amp, checks, desired, bins, start=65, same_tail=False):
    # Dynamic programming over edge choices per row, retaining the best
    # cumulative cost for each XOR syndrome. Then solve the assignment exactly
    # in each locked bin. Signal costs screen candidates only.
    v = bits(q[:, start : start + 5] ^ q[:, start + 5 : start + 10])[:, :, :6].reshape(
        len(q), 30
    )
    word = v.astype("uint32") @ (1 << np.arange(30, dtype="uint32"))
    K = len(checks)
    N = 1 << K
    A = len(q)
    I = np.arange(A)
    syn = parity(word[:, None], checks[None, :]).astype(int) @ (1 << np.arange(K))
    delta = np.arange(64)[:, None] << (6 * np.arange(5))
    lut = (np.bitwise_count(delta[:, :, None] & checks) & 1).astype(int) @ (
        1 << np.arange(K)
    )
    if N >= 256 and A > 128:
        # Keep whole assignment bins together during each bounded DP.
        total = 0.0
        order = np.arange(A)
        out = q.copy()
        for ix in bins:
            partial = solver(
                q[ix],
                amp[:, ix],
                checks,
                desired[ix],
                [np.arange(len(ix))],
                start,
                same_tail,
            )
            if not partial:
                return None
            value, perm, fix = partial
            order[ix] = ix[perm]
            out[ix] = fix
            total += value
        return total, order, out
    cost = np.full((A, N), np.inf, dtype="f4")
    cost[:, 0] = 0
    history = []
    for j in range(10):
        a = q[:, start + j].astype(int)
        if same_tail:
            if j < 5:
                continue
            ampj = np.hypot(amp[j], amp[5 + j])
        else:
            ampj = amp[j]
        new = cost.copy()
        arg = np.zeros((A, N), "u1")
        for d in (-1, 1, -2, 2, -3, 3, -4, 4):
            flip = (a ^ (a + d)) & 63
            real = flip ^ ((flip & 32) << 1)
            dist = np.abs((a ^ real) - a)
            if same_tail:
                other = q[:, start + 5 + j].astype(int)
                dist = np.maximum(dist, np.abs((other ^ real) - other))
            cand = (
                cost[I[:, None], lut[flip, j % 5, None] ^ np.arange(N)]
                + ((dist * ampj) ** 2).astype("f4")[:, None]
            )
            take = cand < new
            np.minimum(new, cand, out=new)
            np.copyto(
                arg,
                np.broadcast_to(flip[:, None], arg.shape),
                where=take,
                casting="unsafe",
            )
        history.append((j, arg))
        cost = new
    order = np.empty(A, int)
    score = 0
    for ix in bins:
        prices = cost[ix[:, None], syn[ix, None] ^ desired[ix]]
        try:
            a, t = linear_sum_assignment(prices)
        except ValueError:
            return None
        order[ix[t]] = ix[a]
        score += float(prices[a, t].sum())
    y = q[order].copy()
    need = syn[order] ^ desired
    for j, arg in history[::-1]:
        flip = arg[order, need]
        real = flip ^ ((flip & 32) << 1)
        y[:, start + j] ^= real
        if same_tail:
            y[:, start + j + 5] ^= real
        need ^= lut[flip, j % 5]
    assert not need.any()
    return score, order, y


def write(name, data, res, info):
    score, order, y = res
    q = data["angle_words"]
    e = data["tree_edges"]
    r, b, c = data["W"].shape
    u = dm.reconstruct_u_vectors(y / 64, e)
    u0 = dm.reconstruct_u_vectors(q[order] / 64, e)
    du = np.linalg.norm(u - u0, axis=1)
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    w = data["W"].reshape(-1, c)[order[76:] - 76].reshape(r, b, c)
    z = data | dict(angle_words=y, W=w, U=u[76:].reshape(r, b, 76))
    x = analyze(y)
    folder = family(name)
    np.savez(folder / "submission.npz", **z)
    np.save(folder / "tree_edges.npy", e)
    edits = y ^ q[order]
    info.update(
        objective=score,
        permutation=order,
        changes=int(np.count_nonzero(edits)),
        edits=[[i, j, int(edits[i, j])] for i, j in zip(*np.nonzero(edits))],
        max_u_change=float(du.max()),
        changed_vectors=int((du > 1e-14).sum()),
        changed_h1_vectors=int((du[:76] > 1e-14).sum()),
        peak_rss=peak(),
        npz_sha256=sha(folder / "submission.npz"),
    )
    dump(folder / "plan.json", info)
    dump(folder / "metrics.json", x)
    print(
        name,
        score,
        info["changes"],
        info["changed_vectors"],
        info["changed_h1_vectors"],
        info["max_u_change"],
        x["M16"]["ranks"][12:],
        x["M8"]["ranks"][12:],
        peak(),
        flush=True,
    )


def margin(K, budget):
    src = family("margin_cluster")
    with np.load(src / "submission.npz") as z:
        data = dict(z)
    p = json.loads((src / "plan.json").read_text())
    q = data["angle_words"]
    mask = p["parity"]["mask"]
    I = np.arange(len(q))
    v = bits(q[:, 65:70] ^ q[:, 70:])[:, :, :6].reshape(len(q), 30)
    word = v.astype("uint32") @ (1 << np.arange(30, dtype="uint32"))
    color = parity(word, mask).astype(int)
    amp = signals(data)
    r, b, c = data["W"].shape
    bins = []
    for lo, hi in [(0, 76)] + [(s, s + b) for s in range(76, len(q), b)]:
        for i in [0, 1]:
            ix = I[lo:hi][color[lo:hi] == i]
            if len(ix):
                bins.append(ix)
    rng = np.random.default_rng(12200 + K)
    best = None
    for attempt in range(budget):
        checks = rng.integers(1, 1 << 30, size=K, dtype="uint32")
        checks[0] = mask
        # The first bit stays pure high. Other checks are low functions plus
        # an optional high function common to both halves of each 16-bank.
        low = np.arange(16) % (1 << (K - 1))
        high = np.zeros((len(q) + 15) // 16, int)
        if K > 5:
            high = rng.integers(0, 1 << (K - 5), size=len(high)) << 4
        desired = color + 2 * (low[I % 16] ^ high[I // 16])
        z = solver(q, amp, checks, desired, bins)
        if z and (not best or z[0] < best[0]):
            best = z
            info = dict(
                source="margin_cluster",
                checks=checks,
                trial=attempt,
                budget=budget,
                low=low,
                high=high,
            )
    if best:
        write("margin_multi" + str(K), data, best, info)


def champ():
    # Keep every row fixed and leave the seven trained deltas unchanged.
    # Make the same XOR correction to B13 and B14. Only B13 changes.
    with np.load(FILES["champ"]) as z:
        data = dict(z)
    q = data["angle_words"]
    amp = signals(data)
    amp = np.vstack([np.zeros((5, len(q))), amp])
    I = np.arange(len(q))
    bins = [np.array([j]) for j in I]
    v = bits(q[:, 60:65] ^ q[:, 65:70])[:, :, :6].reshape(len(q), 30)
    word = v.astype("uint32") @ (1 << np.arange(30, dtype="uint32"))
    best = None
    rng = np.random.default_rng(122)
    for it in range(32):
        m = int(rng.integers(1, 1 << 30)) | sum(1 << (6 * j) for j in range(5))
        side = parity(word, m).astype(int)
        weight = (np.hypot(amp[5:10], amp[10:]).min(0)) ** 2
        high = np.zeros((len(I) + 15) // 16, int)
        low = np.zeros(16, int)
        for t in range(6):
            low = (
                np.bincount(I % 16, weights=weight * (2 * (side ^ high[I // 16]) - 1))
                > 0
            ).astype(int)
            high = (
                np.bincount(I // 16, weights=weight * (2 * (side ^ low[I % 16]) - 1))
                > 0
            ).astype(int)
        z = solver(q, amp, np.array([m]), low[I % 16] ^ high[I // 16], bins, 60, True)
        if z and (not best or z[0] < best[0]):
            best = z
            info = dict(source="champ", checks=[m], trial=it, low=low, high=high)
    write("champ_repair", data, best, info)


if __name__ == "__main__":
    champ()
    for k in range(4, 8):
        margin(k, 4)
