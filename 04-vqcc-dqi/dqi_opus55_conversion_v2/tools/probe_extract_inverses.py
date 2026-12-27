# SPDX-License-Identifier: Apache-2.0
"""Probe the sources of the 32 forward-extractor GF(2^24) inverse sites (inverse_deferred) on all lanes of the
failing-syndrome batch, and save them with the lane syndromes for comparison with the word model.
usage: probe_extract_inverses.py TRACED.kmb COMPACT_DIR CENSUS.json OUT.npz"""
import sys, os
import numpy as np
from spyprobe import Probe

kmb, compact, census, out = sys.argv[1:5]
P = Probe(kmb, compact)
C = P.calls
inv = C.names.index('inverse_deferred')
ks = np.flatnonzero(C.name == inv)
ext = [k for k in ks.tolist() if C.stage_names[int(np.searchsorted(C.stage_ops, C.c_op[k], side='right') - 1)] == 'extract']
flip = [k for k in ext if C.names[C.name[C.parent[k]]] == 'forward']
direct = [k for k in ext if C.names[C.name[C.parent[k]]] == 'prefix']
labels, ids = [], []
for a, k in enumerate(flip, 1):
    labels.append(f'pivot_a{a}'); ids.append(P.add(k, 'source', 'c'))
for i, k in enumerate(direct):
    labels.append('Y0' if i == 0 else f'x_a{i}'); ids.append(P.add(k, 'source', 'c'))
vals = P.run(census, os.path.expanduser('~/opus55_conv_v2'))
arr = np.stack([vals[i][0] | (vals[i][1] << 12) for i in ids])   # [site, lane] 24-bit values (lo | hi<<12)
np.savez_compressed(out, labels=np.array(labels), values=arr, syndromes=P.syndromes, nfail=P.nfail,
                    calls=np.array(flip + direct))
zero = (arr == 0)
for lab, z in zip(labels, zero):
    if z.any():
        print(lab, 'zero lanes', np.flatnonzero(z).tolist())
