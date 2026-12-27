# SPDX-License-Identifier: Apache-2.0
"""Quantization and exact coefficient projection experiment on Google's sample."""
import numpy as np
from model import Reference, encode, decode, seed, err, factors, phi, project, save_json


def main():
    ref = Reference()
    u, w, off, _ = seed("sample", ref)
    x = factors(u, w)
    out = {"original": ref.metrics(x, w, off), "quantized": [], "compression": []}
    print(out)
    for bits in (7, 5, 6, 8, 9, 10, 11, 12):
        uq = decode(encode(u, ref.edges, bits), ref.edges, bits)
        p = phi(uq)
        row = dict(bits=bits, raw=err(w.transpose(0, 2, 1) @ p, ref.h))
        for ridge in (1.e-9, 1.e-5):
            fit = project(p, x, reg=ridge)
            row[str(ridge)] = err(fit.transpose(0, 2, 1) @ p, ref.h)
        print(row)
        out["quantized"].append(row)
        save_json("probe.json", out)
    _, rot = np.linalg.eigh(x @ x.swapaxes(-1, -2))
    basis = rot.transpose(0, 2, 1)[:, ::-1] @ x
    energy = np.sum(x*x, axis=(1, 2))
    for r, b, c in ((65, 60, 24), (65, 60, 16), (48, 48, 16), (36, 40, 12),
                    (16, 24, 21), (15, 26, 21), (10, 36, 34), (8, 44, 42)):
        idx = np.argsort(-energy)[:r]
        j = np.argsort(-np.linalg.norm(w[idx], axis=-1))[:, :b]
        v = u[idx[:, None], j]
        target = basis[idx, :c]
        row = {"shape": [r, b, c]}
        for k, a in [("unrounded", v), ("7bit", decode(encode(v, ref.edges, 7), ref.edges, 7))]:
            p = phi(a)
            ww = project(p, target)
            row[k] = err(ww.swapaxes(1, 2) @ p, ref.h)
        out["compression"].append(row)
        print(row)
        save_json("probe.json", out)


if __name__ == "__main__":
    main()
