# SPDX-License-Identifier: Apache-2.0
"""Free-fold scan for the k3 flag on the Q39 champion (own code).

A free fold at cut C needs a wire w whose value is an affine function of at most one other wire u
(w = c or w = u ^ c) on every legal x.  Folding: w ^= k3 and q35 cleared by CNOTs.  It unfolds for free at a
cut C' in the undo where (a) the perturbed run's state equals the original's except w on the k3 rows and
(b) the same relation holds there.  This scan works on the rows x < 4096 (k3 rows + twins) for speed;
candidates are re-verified on all x afterwards.

  python relscan.py CIRCUIT.kmx LO HI [STEP]"""
import sys

import numpy as np

sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
from common import B, load  # noqa: E402

ROWS = np.arange(1, 4096)
K3R = ROWS < 64
FLAGS = {23, 24, 34, 35}


def relations(Q, valid):
    """Q: (nq, W) packed state.  Returns list of (w, u, c): w == u ^ c on all rows (u=-1: constant)."""
    nq = Q.shape[0]
    out = []
    for w in range(nq):
        if w in FLAGS:
            continue
        v = Q[w]
        if not v.any():
            out.append((w, -1, 0))
            continue
        if np.array_equal(v, valid):
            out.append((w, -1, 1))
            continue
        for u in range(nq):
            if u == w or u in FLAGS:
                continue
            d = v ^ Q[u]
            if not d.any():
                out.append((w, u, 0))
            elif np.array_equal(d, valid):
                out.append((w, u, 1))
    return out


def main():
    ops, header, xq, nq = load(sys.argv[1])
    lo, hi = int(sys.argv[2]), int(sys.argv[3])
    step = int(sys.argv[4]) if len(sys.argv) > 4 else 1
    sim = B.BitSim(ops, rows=ROWS, num_qubits=nq, x_qubits=xq, outcome='zero')
    res = {}

    def cb(i, s):
        res[i] = relations(s.q, s.valid)
    cuts = list(range(lo, hi, step))
    sim.run(hi, cuts, cb)
    # report only relations with varying w (u >= 0) plus constants; compress consecutive cuts
    seen = {}
    for i in cuts:
        for r in res[i]:
            seen.setdefault(r, []).append(i)
    for r, ii in sorted(seen.items(), key=lambda t: t[1][0]):
        rng = []
        for i in ii:
            if rng and i - rng[-1][1] <= step:
                rng[-1][1] = i
            else:
                rng.append([i, i])
        w, u, c = r
        if u < 0 and len(ii) * step < 3:
            continue
        print(f'q{w} = {"const" if u < 0 else "q%d" % u} ^ {c}: cuts {rng[:6]}{"..." if len(rng) > 6 else ""}')


if __name__ == '__main__':
    main()
