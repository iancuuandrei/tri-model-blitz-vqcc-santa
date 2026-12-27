# SPDX-License-Identifier: Apache-2.0
"""Zero-operand census on the failing DQI syndromes: probe every single-word (12/24-qubit) argument of traced
division / inverse / closing / restore calls at call entry, and report the arguments that are zero on a failing lane.

usage: spy_zero.py TRACED.kmb spy_calls.pkl CENSUS.json OUT.json [--names regex] [--max-probes N]
"""
import argparse, json, re, os, collections
import numpy as np
from spyprobe import Probe, flatten

ap = argparse.ArgumentParser()
ap.add_argument('kmb'); ap.add_argument('compact'); ap.add_argument('census'); ap.add_argument('out')
ap.add_argument('--names', default=r'(inv|div|recip|closing|restore|quotient|norm|scalar|repay|erase|zero|keep|phase_affine)')
ap.add_argument('--max-probes', type=int, default=20000)
ap.add_argument('--where', default='c')
ap.add_argument('--scratch', default=os.path.expanduser('~/opus55_conv_v2'))
a = ap.parse_args()

P = Probe(a.kmb, a.compact)
pat = re.compile(a.names, re.I)
C = P.calls
def stage_of(op):
    i = int(np.searchsorted(C.stage_ops, op, side='right') - 1)
    return C.stage_names[i][7:] if i >= 0 else None
meta = []
for k in sorted(C.args):
    nm, fn, line, depth, args = C[k]
    if not args or not pat.search(nm):
        continue
    for an, v in args.items():
        if isinstance(v, int):
            continue
        ids = flatten(v)
        if len(ids) not in (12, 24):
            continue
        if len(meta) >= a.max_probes:
            break
        i = P.add(k, an, a.where)
        meta.append(dict(probe=i, call=k, name=nm, file=fn, line=line, depth=depth, arg=an, bits=len(ids),
                         op=P.probes[i][0], stage=stage_of(P.probes[i][0])))
print(len(meta), 'probes', flush=True)
vals = P.run(a.census, a.scratch)
nf = P.nfail
rows = []
zero_ctrl = collections.Counter()
for m in meta:
    if m['probe'] not in vals:
        continue
    v = vals[m['probe']]
    word = np.zeros(256, dtype=np.int64)
    for j in range(v.shape[0]):
        word |= v[j] << (12 * j)
    z = word == 0
    m['failing_zero'] = [int(x) for x in np.flatnonzero(z[:nf])]
    m['control_zero'] = int(z[nf:].sum())
    m['failing_values'] = [int(x) for x in word[:nf]]
    if m['failing_zero']:
        rows.append(m)
json.dump(dict(nfail=nf, probes=len(meta), hits=rows), open(a.out, 'w'), indent=1)
for m in rows:
    print(f"{m['stage']:>18} call {m['call']:6d} {m['name']}({m['arg']}) [{m['file']}:{m['line']}] depth {m['depth']} "
          f"zero on failing lanes {m['failing_zero']} controls zero {m['control_zero']}/{256-nf}")
