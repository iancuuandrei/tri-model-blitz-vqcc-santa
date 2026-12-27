# SPDX-License-Identifier: Apache-2.0
"""How the predicted tree gain depends on the stiffness below which an angle is ignored,
and a dense check of the determinant identity behind the log cost."""
import femoco as f
import gn
import guard
import trees

import numpy as np


def identity():
    """log det of the full angle curvature changes between trees by exactly sum log2 a^2 (dense, float64)."""
    rng = np.random.default_rng(0)
    R, B, C = 1, 24, 5
    n = f.N
    u = f.unit(rng.standard_normal((B, n)) * np.exp(-rng.random((B, n)) * 5))
    w = rng.standard_normal((B, C))
    y = w.T @ f.projectors(u)
    out = []
    for e in (trees.starter(), trees.chain(), trees.huffman((u**2).sum(0))):
        th = f.angles_of(u, e)
        T = gn.kern.frames(th, e)[1]
        # dY for every angle, then J^T J = 2 (dY.Y')(..) in Gram form.
        cols = np.stack([w[b][:, None] * gn.kern.dproject(u[b : b + 1], T[b, k][None]) for b in range(B) for k in range(n - 1)])
        G = y @ y.T
        yd = np.einsum("cd,ied->ice", y, cols)
        H = 2 * np.einsum("ice,jec->ij", yd, yd) + 2 * np.einsum("icd,ce,jed->ij", cols, G, cols, optimize=True)
        sign, ld = np.linalg.slogdet(H)
        out.append((sign, ld / np.log(2), float(np.log2(f.amplitudes(u, e) ** 2).sum())))
    base = out[0]
    for name, o in zip(("starter", "chain", "huffman"), out):
        print(f"   {name:8s} sign {o[0]:+.0f} log2 det {o[1]:12.6f}  minus starter {o[1] - base[1]:12.6f}  sum log2 a^2 minus starter {o[2] - base[2]:12.6f}")


if __name__ == "__main__":
    print("determinant identity, 24 rows x 75 angles dense:")
    identity()
    rates = {n: np.load(guard.WORK / f"tree-rate-{n}.npy") for n in ("guarded", "cold43")}
    for name in ("guarded", "cold43"):
        u, s, _ = trees.rows_of(name)
        fam = trees.family(u, s)
        fam["rate"] = rates[name]
        k = 4 * s[:, None] ** 2
        print(name, "ideal mHa ratio to starter, by stiffness floor")
        floors = (1e-9, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4)
        base = [np.log2(f.amplitudes(u, trees.starter()) ** 2 * k + x).mean() for x in floors]
        print("   floor        " + "".join(f"{x:9.0e}" for x in floors))
        for label in ("starter", "huffman", "guarded", "hub43", "rate"):
            v = [np.log2(f.amplitudes(u, fam[label]) ** 2 * k + x).mean() for x in floors]
            print(f"   {label:12s} " + "".join(f"{2 ** ((a - b) / 2):9.3f}" for a, b in zip(v, base)))
        for label in ("starter", "guarded", "rate"):
            st = np.sort((f.amplitudes(u, fam[label]) ** 2 * k).ravel())[::-1]
            print(f"   {label:12s} stiffest 512/2048/8192/32768-th {st[511]:.2e} {st[2047]:.2e} {st[8191]:.2e} {st[32767]:.2e}  share below 1e-6: {(st < 1e-6).mean():.3f}")
