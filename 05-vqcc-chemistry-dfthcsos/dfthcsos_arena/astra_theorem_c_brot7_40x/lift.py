# SPDX-License-Identifier: Apache-2.0
"""Interpolate ten-bit angle rows with rational, unequal seven-bit mixtures."""
import argparse
import itertools
from pathlib import Path
import numpy as np
from model import Reference, seed, decode, phi, factors, project, save_json


def digits(parts, radius=2):
    weights = np.array(list(map(int, parts)))
    bank = np.array(list(itertools.product(range(-radius, radius+2), repeat=len(parts))))
    candidates = []
    for r in range(weights.sum()):
        t = bank[bank @ weights == r]
        variance = (t*t) @ weights
        candidates.append(t[variance == variance.min()])
    return candidates


def mixture(words, parts, bits, rng):
    weights = np.array(list(map(int, parts)))
    scale = 1 << (10 - bits)
    assert weights.sum() == scale
    q, remainder = np.divmod(words, scale)
    result = np.empty(words.shape + (len(parts),), dtype=np.int16)
    for r, choices in enumerate(digits(parts)):
        mask = remainder == r
        result[mask] = choices[rng.integers(len(choices), size=np.count_nonzero(mask))]
    assert np.array_equal(result @ weights, remainder)
    return (q[..., None] + result).swapaxes(-1, -2) % (1 << bits), weights / scale


def interpolate(ref, source, parts, bits, rng, reg):
    u, w, off, words = seed(source, ref)
    rows, bases, copies = w.shape
    raw, mix = mixture(words, parts, bits, rng)
    expanded = raw.reshape(rows, -1, 75)
    del raw
    # Fit the coefficients in each group against the fine-grid matrices.
    # Streaming per-group avoids creating an R*B*children*2926 temporary.
    decoded = decode(expanded, ref.edges, bits)
    target = factors(u, w)
    ww = np.empty((rows, decoded.shape[1], copies))
    xx = np.empty_like(target)
    proj = np.empty_like(target)
    for a in range(rows):
        ph = phi(decoded[a])
        center = (w[a, :, None, :] * mix[None, :, None]).reshape(-1, copies)
        proj[a] = center.T @ ph
        ww[a] = project(ph[None], target[a:a+1], center[None], reg=reg)[0]
        xx[a] = ww[a].T @ ph
    out = dict(source=source, parts=parts, bits=bits, reg=reg,
               original=ref.metrics(target, w, off),
               interpolated=ref.metrics(proj, w, off),
               projected=ref.metrics(xx, ww, off), shape=list(ww.shape))
    print(out, flush=True)
    return dict(words=expanded, w=ww, off=off, bits=bits), out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default="refined")
    parser.add_argument("--parts", nargs="+", default=["4211", "521", "431", "53"])
    parser.add_argument("--bits", type=int, default=7)
    parser.add_argument("--reg", type=float, default=1.e-4)
    parser.add_argument("--seed", type=int, default=424)
    args = parser.parse_args()
    ref = Reference()
    Path("runs").mkdir(exist_ok=True)
    for parts in args.parts:
        data, out = interpolate(ref, args.source, parts, args.bits,
                                np.random.default_rng(args.seed), args.reg)
        stem = f"runs/{args.source}_{parts}_{args.reg:g}"
        save_json(stem + ".json", out)
        np.savez(stem + ".npz", **data)


if __name__ == "__main__":
    main()
