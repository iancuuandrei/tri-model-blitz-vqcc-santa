# SPDX-License-Identifier: Apache-2.0
"""Summaries of a spy-traced build: call counts per function and stage, products per tensor size and stage.
usage: spy_summary.py TRACED.kmb spy_calls.pkl"""
import collections, pickle, sys
import numpy as np
from kmbcut import Cutter, tag_index

cut = Cutter(sys.argv[1])
d = pickle.load(open(sys.argv[2], 'rb'))
calls, products = d['calls'], d['products']
ti = tag_index(cut)
stage_ops = [(op, t) for op, t in ti['stages'] if t.startswith('hybrid/')]

import bisect
_so = [o for o, _ in stage_ops]
def stage_of(op):
    i = bisect.bisect_right(_so, op) - 1
    return stage_ops[i][1][7:] if i >= 0 else None

print('calls', len(calls), 'products', len(products))
cnt = collections.Counter()
for k, c in enumerate(calls):
    cnt[(stage_of(int(ti['c'][k])), c[0], c[1])] += 1
by_stage = collections.defaultdict(list)
for (st, nm, fn), n in cnt.items():
    by_stage[st].append((n, nm, fn))
for st, items in by_stage.items():
    print(f'== {st}: {sum(n for n, _, _ in items)} calls')
    for n, nm, fn in sorted(items, reverse=True)[:40]:
        print(f'   {n:6d} {nm} ({fn})')
pc = collections.Counter()
for j, p in enumerate(products):
    pc[(stage_of(int(ti['p'][j])), p[3], len(p[0]), len(p[1]), len(p[2]))] += 1
print('== products (stage, terms, |left|, |right|, |target|): count, toffolis')
for key, n in sorted(pc.items(), key=lambda kv: (str(kv[0][0]), -kv[1])):
    print('  ', key, n, n * key[1])
