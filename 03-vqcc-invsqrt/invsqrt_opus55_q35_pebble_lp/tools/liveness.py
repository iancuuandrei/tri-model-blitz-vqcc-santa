#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Exact value-liveness profile of an invsqrt kickmix circuit over ALL legal x (1..3,133,452).

A wire is BUSY at op i when op i touches it, or when it is nonzero on some input (under any of the outcome
models given) before op i (untouched wires keep their value). The live width at op i is the number of busy wires.
Uses manwithacat-tools' exact bitset simulator (qhdl_bitsim, Apache-2.0) as a library.

  python liveness.py CIRCUIT.kmx OUT.npz [models=zero,1,2]

Writes OUT.npz: nz (n_ops+1, nq) bool = wire nonzero before op i (OR over models); touched (n_ops, nq) bool;
busy (n_ops, nq) bool; width (n_ops,) int; and prints the peak, its plateaus and a coarse profile.
"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.environ.get('QHDL_SCRIPTS', '/mnt/d/tri-model-blitz/00-alphaevolve-arena/research/sota_repos/manwithacat-tools/scripts'))
import qhdl_bitsim as B  # noqa: E402

WRITES = {B.C_X: (0,), B.C_CX: (1,), B.C_CCX: (2,), B.C_SWAP: (0, 1), B.C_CSWAP: (1, 2), B.C_R: (0,), B.C_HMR: (0,)}


def profile(ops, xq, nq, models):
    n = len(ops)
    nz_all = np.zeros((n + 1, nq), bool)
    for model in models:
        sim = B.BitSim(ops, num_qubits=nq, x_qubits=xq, outcome=model)
        cur = np.array([sim.q[w].any() for w in range(nq)])
        nz = np.zeros((n + 1, nq), bool)
        nz[0] = cur
        for i, o in enumerate(ops):
            sim.run(i + 1)
            if o.code in WRITES:
                for k in WRITES[o.code]:
                    w = o.q[k]
                    cur[w] = bool(sim.q[w].any())
            nz[i + 1] = cur
        nz_all |= nz
    touched = np.zeros((n, nq), bool)
    for i, o in enumerate(ops):
        for w in o.q:
            touched[i, w] = True
    busy = touched | nz_all[:-1]
    return nz_all, touched, busy


def runs_of(mask):
    out, start = [], None
    for i, v in enumerate(mask):
        if v and start is None:
            start = i
        elif not v and start is not None:
            out.append((start, i))
            start = None
    if start is not None:
        out.append((start, len(mask)))
    return out


def main():
    path, outp = sys.argv[1], sys.argv[2]
    models = (sys.argv[3] if len(sys.argv) > 3 else 'zero,1,2').split(',')
    models = [m if m == 'zero' else int(m) for m in models]
    t0 = time.time()
    ops, header, xq, nq = B.load(path)
    nz, touched, busy = profile(ops, xq, nq, models)
    width = busy.sum(1)
    peak = int(width.max())
    np.savez_compressed(outp, nz=nz, touched=touched, busy=busy, width=width)
    print(f'ops {len(ops)} declared wires {nq} peak live width {peak} ({time.time() - t0:.1f} s)')
    for lev in range(peak, peak - 4, -1):
        r = runs_of(width >= lev)
        print(f'  width >= {lev}: {int((width >= lev).sum())} ops in {len(r)} runs; first runs {r[:12]}')
    step = max(1, len(ops) // 40)
    print('coarse profile (min/max per block):')
    print(' '.join(f'{i}:{width[i:i + step].min()}/{width[i:i + step].max()}' for i in range(0, len(ops), step)))


if __name__ == '__main__':
    main()
