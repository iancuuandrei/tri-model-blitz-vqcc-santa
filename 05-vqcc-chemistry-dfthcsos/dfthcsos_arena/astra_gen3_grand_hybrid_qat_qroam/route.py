# SPDX-License-Identifier: Apache-2.0
"""Exact orbit packing by integral flow. Never permute across group boundaries without moving the group."""

import argparse
import io
import zipfile
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import maximum_flow

N = 76
HERE = Path(__file__).resolve().parent


def read(path):
    if path == "eight" or path == "seven":
        fn = "official_dfthcsos.zip" if path == "eight" else "lean7_dfthcsos.zip"
        with zipfile.ZipFile(HERE.parent / "astra_theorem_c_brot7_40x" / fn) as z:
            with np.load(io.BytesIO(z.read("dfthcsos/submission.npz"))) as f:
                return dict(f, bits=np.array(8 if path == "eight" else 7))
    with np.load(path) as a:
        return dict(a)


def address(a, size, params, high=64):
    """First 8192 states map onto a 64 by size rectangle. The two remaining bits steer the slot."""
    x = a & 63
    h = (a >> 6) & 63
    # A reversible linear shear spreads each physical group over the prefixes.
    params = np.asarray(params)
    if params.shape[1] == 4:
        rot = int(params[0, 3])
        h = h ^ (((x << rot) | (x >> (6 - rot))) & 63)
    for bit, param in enumerate(params):
        rotation, offset = map(int, param[:2])
        z = (((x << rotation) | (x >> (6 - rotation))) & 63) ^ offset
        if len(param) >= 3:
            z = (z & int(param[2])) ^ (offset & ~int(param[2]))
        h = h ^ (((a >> (12 + bit)) & 1) * z)
    threshold = high * 2 - 64
    h = np.where(h < threshold, h, threshold + ((h - threshold) >> 1))
    low = np.where(((a & 4096) != 0) & (x > 0) & (x <= size - 64), 63 + x, x)
    return h * size + low


def fill(sizes, B, slots, nout):
    # Left nodes are rho groups. Right nodes are distinct lookup slots.
    # A flow edge corresponds to a real address, even for the short last bank.
    r = len(sizes)
    a = np.arange(N, len(slots))
    groups = (a - N) // B
    labels = slots[a]
    sink = r + nout + 1
    cap = np.ones(nout, dtype=np.int32)
    cap[slots[:N]] = 0
    assert np.unique(slots[:N]).size == N
    start = np.r_[np.zeros(r, int), groups + 1, np.arange(nout) + 1 + r]
    end = np.r_[np.arange(r) + 1, labels + 1 + r, np.full(nout, sink)]
    capacity = np.r_[sizes, np.ones(len(labels), np.int32), cap].astype(np.int32)
    graph = coo_matrix((capacity, (start, end)), shape=(sink + 1, sink + 1)).tocsr()
    res = maximum_flow(graph, 0, sink)
    deficit = int(sizes.sum() - res.flow_value)
    if deficit:
        return deficit, None
    chosen = np.asarray(res.flow[groups + 1, labels + 1 + r]).ravel() > 0
    # In a group with two addresses pointing to one slot, use the earlier address.
    used = a[chosen]
    _, first = np.unique(slots[used], return_index=True)
    mask = np.zeros(len(slots), bool)
    mask[:N] = True
    mask[used[first]] = True
    assert np.array_equal(mask[N:].reshape(r, B).sum(1), sizes)
    assert len(set(slots[mask])) == int(mask.sum())
    return 0, mask


def find(w, limit=92, seed=7331, tries=16, high=64, search=False):
    rng = np.random.default_rng(seed)
    sizes = (np.abs(w).max(-1) > 0).sum(1)
    r, B, c = w.shape
    a = np.arange(N + r * B)
    best = len(a)
    for size in range(max(64, (N + int(sizes.sum()) + high - 1) // high), limit + 1):
        for trial in range(tries):
            perm = rng.permutation(r)
            # Put small groups in the third bank, where a third address can alias a full pair.
            tail = max(0, (len(a) - 8192 + B - 1) // B)
            if tail:
                order = np.argsort(sizes[perm], kind="stable")
                perm = perm[np.r_[np.sort(order[tail:]), order[:tail]]]
            params = [[int(rng.integers(6)), int(rng.integers(64))] for k in range(2)]
            if search:
                # Try successively more nonlinear steering. Each selected bit needs two CCXs.
                degree = min(12, trial // 8)
                flag = sum(1 << int(i) for i in rng.permutation(12)[:degree])
                params[0].extend([flag & 63, int(rng.integers(6))])
                params[1].extend([flag >> 6, 0])
            slots = address(a, size, params, high)
            if np.unique(slots[:N]).size != N:
                continue
            deficit, mask = fill(sizes[perm], B, slots, high * size)
            if deficit < best:
                print("route", size, trial, deficit, flush=True)
                best = deficit
            if deficit == 0:
                return size, params, perm, slots, mask
    raise ValueError(f"No route, closest deficit {best}")


def gauge(words, edges, bits):
    # Propagate the excess pi sign to the previous level. A sign on e0 is invisible.
    z = words.astype(int).copy()
    neg = np.zeros((len(z), len(edges) + 1), dtype=bool)
    half = 1 << (bits - 1)
    for k in range(len(edges) - 1, -1, -1):
        p, q = edges[k]
        v = np.where(neg[:, p] ^ neg[:, q], -z[:, k], z[:, k]) + half * neg[:, p]
        z[:, k] = v % half
        neg[:, p] = (v & half) != 0
    return z


def carry(z, edges, bits, batch):
    z = z.copy()
    active = np.zeros((len(z), len(edges) + 1), bool)
    active[:, 0] = True
    half = 1 << (bits - 1)
    for k, (p, q) in enumerate(edges):
        use = active[:, p].copy()
        z[~use, k] = z[~use, k - batch] if k >= batch else 0
        active[:, q] = use & (z[:, k] % half != 0)
        active[:, p] = use & (z[:, k] % half != half // 2)
    return z


def delta(z, batch):
    a = (
        np.pad(z, ((0, 0), (0, (-z.shape[1]) % batch)))
        .reshape(len(z), -1, batch)
        .swapaxes(0, 1)
        .copy()
    )
    a[1:] ^= a[:-1].copy()
    return a


def decode(z, edges, bits):
    u = np.zeros((len(z), len(edges) + 1))
    u[:, 0] = 1.0
    for k, (p, q) in enumerate(edges):
        theta = np.pi * (z[:, k] / (1 << (bits - 1)))
        parent = u[:, p].copy()
        u[:, p] = parent * np.cos(theta)
        u[:, q] = parent * np.sin(theta)
    return u


def layout(d, batch, limit=None, high=64, search=False):
    bits = int(d["bits"])
    w = d["W"]
    edges = d["tree_edges"].astype(int)
    n = (N + w.shape[0] * w.shape[1] - 1).bit_length()
    if limit is None:
        limit = min(127, 128 - n - batch * bits + 7 - 5)
    size, params, perm, slots, mask = find(
        w, limit=limit, high=high, tries=104 if search else 16, search=search
    )
    print("layout", size, params, "active", mask.sum(), flush=True)
    active = np.abs(w[perm]).max(-1) > 0
    src = np.r_[np.arange(N), (N + perm[:, None] * w.shape[1] + np.arange(w.shape[1]))[active]]
    table = np.zeros((high * size, N - 1), dtype=np.int16)
    full = gauge(d["angle_words"][src], edges, bits)
    table[slots[mask]] = carry(full, edges, bits, batch)
    final = table[slots]
    new = np.zeros_like(w)
    new.reshape(-1, w.shape[-1])[mask[N:]] = w[perm][active]
    u = decode(final[N:], edges, bits).reshape(d["U"].shape)
    dots = np.abs(np.sum(u[mask[N:].reshape(w.shape[:2])] * d["U"][perm][active], axis=-1))
    assert np.max(abs(dots - 1.0)) < 1.0e-10
    return dict(
        angle_words=final,
        U=u,
        W=new,
        H2_I=d["H2_I"][perm],
        H1_I=d["H1_I"],
        Hsym_lower=d["Hsym_lower"],
        tree_edges=edges,
        table=table,
        params=np.array(params),
        batch=batch,
        bits=bits,
        perm=perm,
        high=high,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("source")
    ap.add_argument("dest")
    ap.add_argument("--batch", type=int, default=3)
    ap.add_argument("--high", type=int, default=64)
    ap.add_argument("--search", action="store_true")
    args = ap.parse_args()
    np.savez(args.dest, **layout(read(args.source), args.batch, high=args.high, search=args.search))
