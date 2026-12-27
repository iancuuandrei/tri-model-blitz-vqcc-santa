# SPDX-License-Identifier: Apache-2.0
"""Sensitivity-based allocation of one, two or three precision rows."""
import argparse
from pathlib import Path
import numpy as np
from model import Reference, seed, factors, phi, decode, project, save_json, D
from lift import mixture


def build(ref, source, bits, threshold, upper, capacity, rng):
    u, w, off, words = seed(source, ref)
    target = factors(u, w)
    rows, bases, copies = w.shape
    priority = np.linalg.norm(w @ target, axis=2)
    order = np.argsort(-priority)
    counts = 1 + (priority >= threshold).astype(int) + (priority >= upper).astype(int)
    # A group's most sensitive row gets priority for the third representative.
    for r in range(rows):
        while counts[r].sum() > capacity:
            for j in order[r, ::-1]:
                if counts[r, j] > 1:
                    counts[r, j] -= 1
                    break
    code = np.zeros((rows, capacity, 75), dtype=int)
    anchor = np.zeros((rows, capacity, copies))
    for k in (1, 2, 3):
        ii, jj = np.nonzero(counts == k)
        if not len(ii):
            continue
        if k == 1:
            raw = np.rint(words[ii,jj]/(1 << (10-bits))).astype(int)[:, None, :]
            mix = np.ones(1)
        elif k == 2:
            scaled = np.rint(words[ii,jj]/(1 << (8-bits))).astype(int)
            raw, mix = mixture(scaled, "31", 8, rng)
        else:
            raw, mix = mixture(words[ii,jj], "521" if bits == 7 else "211", bits, rng)
        ends = counts.cumsum(1)[ii, jj]
        indexes = ends[:,None] - k + np.arange(k)
        code[ii[:, None], indexes] = raw % (1 << bits)
        anchor[ii[:, None], indexes] = mix[None,:,None]*w[ii, jj, None, :]
    print("counts",np.bincount(counts.ravel()), "active rows",counts.sum(), flush=True)
    # Fill padding with duplicate rows. Keep their weights at zero during refinement.
    new = np.zeros_like(anchor)
    v = decode(code, ref.edges, bits)
    out = np.empty_like(target)
    for r in range(rows):
        size = counts[r].sum()
        p = phi(v[r:r+1,:size])
        new[r,:size] = project(p, target[r:r+1], anchor[r:r+1,:size], reg=1.e-4)[0]
        out[r] = new[r,:size].T @ p[0]
    metrics = ref.metrics(out, new, off)
    print("projected",metrics, flush=True)
    return dict(words=code, w=new, off=off, bits=bits, lengths=counts.sum(1)), metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stem")
    parser.add_argument("--source", default="refined")
    parser.add_argument("--bits", type=int, default=7)
    parser.add_argument("--threshold", type=float, default=.004)
    parser.add_argument("--upper", type=float, default=.08)
    parser.add_argument("--cap", type=int, default=127)
    args = parser.parse_args()
    assert args.cap >= 60 and args.bits in (7, 8)
    d, m = build(Reference(), args.source, args.bits, args.threshold, args.upper,
                 args.cap, np.random.default_rng(945))
    np.savez(args.stem + ".npz", **d)
    save_json(args.stem + ".json", m)
