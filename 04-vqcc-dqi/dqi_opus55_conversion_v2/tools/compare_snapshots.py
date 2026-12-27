# SPDX-License-Identifier: Apache-2.0
"""Compare mirrored stage-boundary snapshots (stage_snapshots.py output) per lane.
usage: compare_snapshots.py SNAP.npz fwd:ret [fwd:ret ...]"""
import sys
import numpy as np
d = np.load(sys.argv[1])
nf = int(d['nfail'])
def lanes(x):  # uint64 [nq,4] -> bool [nq,256]
    return np.unpackbits(np.ascontiguousarray(x).view(np.uint8).reshape(x.shape[0], 32), axis=-1, bitorder='little').astype(bool)
for pair in sys.argv[2:]:
    f, r = pair.split(':')
    A, B = lanes(d['q_' + f]), lanes(d['q_' + r])
    diff = A ^ B
    per_lane = diff.sum(axis=0)
    ctrl = per_lane[nf:]
    print(f'{f} vs {r}: failing lanes differing qubits {per_lane[:nf].tolist()}; controls with any diff {int((ctrl>0).sum())}/{len(ctrl)} (max {int(ctrl.max())})')
    for i in range(nf):
        if per_lane[i]:
            qs = np.flatnonzero(diff[:, i])
            print(f'   lane {i}: qubits {qs[:40].tolist()}{"..." if len(qs)>40 else ""}')
