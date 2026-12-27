# SPDX-License-Identifier: Apache-2.0
"""Attribute every field product of a traced build to its enclosing call chain (from the @c/@r tag intervals),
and aggregate Toffolis by (stage, chain suffix). Also writes, for each product, its innermost enclosing call.

usage: spy_attrib.py TRACED.kmb spy_calls.pkl OUT.pkl [--stages converter,converter_return] [--depth 3]
"""
import argparse, bisect, collections, pickle
import numpy as np
from kmbcut import Cutter, tag_index

ap = argparse.ArgumentParser()
ap.add_argument('kmb'); ap.add_argument('pkl'); ap.add_argument('out')
ap.add_argument('--stages', default='')
ap.add_argument('--depth', type=int, default=3)
a = ap.parse_args()
cut = Cutter(a.kmb)
ti = tag_index(cut)
d = pickle.load(open(a.pkl, 'rb'))
calls, products = d['calls'], d['products']
stage_ops = [(op, t[7:]) for op, t in ti['stages'] if t.startswith('hybrid/')]
so = [o for o, _ in stage_ops]
def stage_of(op):
    i = bisect.bisect_right(so, op) - 1
    return stage_ops[i][1] if i >= 0 else None
want = set(a.stages.split(',')) if a.stages else None
c_op, r_op = ti['c'], ti['r']
nC = len(calls)
# Sweep events in op order: call starts/ends and products; maintain the open-call stack.
ev = []
for k in range(nC):
    ev.append((int(c_op[k]), 0, k))
    ev.append((int(r_op[k]), 2, k))
p_op = ti['p']
for j in range(len(products)):
    ev.append((int(p_op[j]), 1, j))
ev.sort()
stack = []
inner = np.full(len(products), -1, dtype=np.int64)
chains = {}
for op, typ, i in ev:
    if typ == 0:
        stack.append(i)
    elif typ == 2:
        if stack and stack[-1] == i:
            stack.pop()
        else:
            stack.remove(i)
    else:
        inner[i] = stack[-1] if stack else -1
        chains[i] = tuple(calls[k][0] for k in stack[-a.depth:])
agg = collections.Counter()
for j, p in enumerate(products):
    st = stage_of(int(p_op[j]))
    if want and st not in want:
        continue
    agg[(st, chains[j], p[3])] += p[3] if p[3] > 0 else 0
for (st, ch, terms), T in sorted(agg.items(), key=lambda kv: (str(kv[0][0]), -kv[1])):
    print(f'{st:>17} {T:7d} T  terms={terms:3d}  {" > ".join(ch)}')
pickle.dump(dict(inner=inner, chains=chains), open(a.out, 'wb'))
