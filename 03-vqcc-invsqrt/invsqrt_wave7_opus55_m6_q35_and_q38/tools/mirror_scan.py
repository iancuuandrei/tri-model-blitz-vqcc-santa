# SPDX-License-Identifier: Apache-2.0
"""Genericity scan: does a perturbation injected at cut C (flip wire w on the k3 rows, x<64) come back to exactly
the same flip at some cut C' in the undo (i.e. is [C, C'] an exact forward/undo pair on perturbed data)?
Runs on the rows x in [1, 4095] only (the k3 rows and their twins), outcome model 'zero' and one random model.
  python mirror_scan.py CUT [wires...]"""
import sys

import numpy as np

sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
from common import B, load  # noqa: E402

ROWS = np.arange(1, 4096)
K3R = ROWS < 64


def states(ops, nq, xq, cuts, inject=None, outcome='zero'):
    sim = B.BitSim(ops, rows=ROWS, num_qubits=nq, x_qubits=xq, outcome=outcome)
    m = B.pack_bits(K3R)
    out = {}
    allc = sorted(set(cuts) | ({inject[0]} if inject else set()))

    def cb(i, s):
        if inject and i == inject[0]:
            s.q[inject[1]] ^= m
        if i in cuts:
            out[i] = s.q.copy()
    sim.run(None, allc, cb)
    return out, sim


def main():
    ops, header, xq, nq = load(sys.argv[1])
    C = int(sys.argv[2])
    wires = [int(w) for w in sys.argv[3:]] or list(range(nq))
    cuts = list(range(6904, len(ops), 25))
    base, _ = states(ops, nq, xq, cuts)
    for w in wires:
        pert, sim = states(ops, nq, xq, cuts, inject=(C, w))
        best = None
        for c in cuts:
            d = base[c] ^ pert[c]
            dw = np.where(d.any(1))[0]
            if len(dw) == 1 and dw[0] == w:
                dr = B.unpack_bits(d[w], len(ROWS))
                if np.array_equal(dr, K3R):
                    best = c
                    break
        fin = B.unpack_bits(np.bitwise_or.reduce(base[cuts[-1]] ^ pert[cuts[-1]], axis=0), len(ROWS))
        print(f'C={C} w=q{w}: exact mirror at {best}; rows differing at end {int(fin.sum())}', flush=True)


if __name__ == '__main__':
    main()
