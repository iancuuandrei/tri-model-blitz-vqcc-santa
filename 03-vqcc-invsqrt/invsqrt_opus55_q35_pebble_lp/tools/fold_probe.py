#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""k3-fold probe on V155: insert, at cut FOLD (where wire P holds the constant 1 = DIV2's dividend position 0),
    CX qK qP ; CX qP qK ; X qK          (qP := 1 xor k3, qK := 0: the k3 wire is free)
and test, at cut PROBE (before the next use of qK), whether k3 is a function of the live wires (all x, outcome 0),
with a greedy-minimal support and the number of distinct support patterns.

  python fold_probe.py CIRCUIT.kmx FOLD P K PROBE [--orders N]
"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.environ.get('QHDL_SCRIPTS', '/mnt/d/tri-model-blitz/00-alphaevolve-arena/research/sota_repos/manwithacat-tools/scripts'))
import qhdl_bitsim as B  # noqa: E402
import depend as D  # noqa: E402


def fold_ops(P, K):
    return [B.parse_line(f'CX q{K} q{P}'), B.parse_line(f'CX q{P} q{K}'), B.parse_line(f'X q{K}')]


def main():
    path, fold, P, K, probe = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
    orders = int(sys.argv[sys.argv.index('--orders') + 1]) if '--orders' in sys.argv else 2
    ops, header, xq, nq = B.load(path)
    new = ops[:fold] + fold_ops(P, K) + ops[fold:]
    sim = B.BitSim(new, num_qubits=nq, x_qubits=xq, outcome='zero')
    sim.run(fold + 3)
    assert not sim.q[K].any(), 'k wire not cleared: P was not the constant 1'
    sim.run(probe + 3)
    vals = np.array([B.unpack_bits(sim.q[w], sim.n) for w in range(nq)])
    x = np.arange(1, B.MAX_X + 1)
    k3 = (x < 64)
    live = [w for w in range(nq) if vals[w].any() and w != K]
    vals2 = np.vstack([vals, k3[None, :]])
    T = nq
    ok, nbad = D.determined(vals2, T, live)
    print(f'probe cut {probe}: {len(live)} live wires; k3 determined by all of them: {ok} ({nbad} conflicts)')
    if not ok:
        return
    t0 = time.time()
    sup = D.shrink(vals2, T, live, orders=orders)
    keys = D.key_of(vals2, sup)
    pats = np.unique(keys)
    pos = np.unique(keys[k3])
    print(f'support {len(sup)}: {" ".join("q%d" % s for s in sup)}; patterns {len(pats)}, k3=1 patterns {len(pos)} '
          f'({time.time() - t0:.1f} s)')


if __name__ == '__main__':
    main()
