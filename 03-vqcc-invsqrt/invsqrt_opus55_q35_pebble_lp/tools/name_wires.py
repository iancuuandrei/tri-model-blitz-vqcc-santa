#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Name wires at given cuts by matching their all-x values (outcome-0 branch) against reference functions of x:
bits of x, of n = x 4^k, of k, thresholds [k >= j], [x < 64]. Prints, per cut, every live wire with the names it
matches (or its complement).   python name_wires.py CIRCUIT.kmx CUT [CUT ...]
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.environ.get('QHDL_SCRIPTS', '/mnt/d/tri-model-blitz/00-alphaevolve-arena/research/sota_repos/manwithacat-tools/scripts'))
import qhdl_bitsim as B  # noqa: E402


def refs():
    x = np.arange(1, B.MAX_X + 1, dtype=np.int64)
    n = x.copy()
    k = np.zeros_like(x)
    for _ in range(11):
        sh = n < (1 << 20)
        n = np.where(sh, n << 2, n)
        k = k + sh
    R = {}
    for i in range(22):
        R['x%d' % i] = (x >> i) & 1
        R['n%d' % i] = (n >> i) & 1
    for i in range(4):
        R['k%d' % i] = (k >> i) & 1
    for j in range(1, 11):
        R['[k>=%d]' % j] = (k >= j).astype(np.int64)
    R['[k=9]'] = (k == 9).astype(np.int64)
    R['[k=10]'] = (k == 10).astype(np.int64)
    R['[k=8]'] = (k == 8).astype(np.int64)
    R['[k=7]'] = (k == 7).astype(np.int64)
    return {name: v.astype(bool) for name, v in R.items()}


def main():
    path = sys.argv[1]
    cuts = sorted(int(c) for c in sys.argv[2:])
    ops, header, xq, nq = B.load(path)
    R = refs()
    sim = B.BitSim(ops, num_qubits=nq, x_qubits=xq, outcome='zero')
    for c in cuts:
        sim.run(c)
        print(f'cut {c}:')
        for w in range(nq):
            v = B.unpack_bits(sim.q[w], sim.n)
            if not v.any():
                continue
            if v.all():
                print(f'  q{w}: const 1')
                continue
            names = [nm for nm, r in R.items() if np.array_equal(v, r)]
            names += ['~' + nm for nm, r in R.items() if np.array_equal(v, ~r)]
            print(f'  q{w}: {", ".join(names) if names else "-"}')


if __name__ == '__main__':
    main()
