# SPDX-License-Identifier: Apache-2.0
"""Product attribution from the compact trace (spy_compact.py output): Toffolis per (stage, enclosing chain).
usage: spy_attrib2.py COMPACT_DIR [--depth 3] [--stages a,b]"""
import collections, json, pickle, sys
import numpy as np
D = sys.argv[1]
depth = int(sys.argv[sys.argv.index('--depth') + 1]) if '--depth' in sys.argv else 3
stages = set(sys.argv[sys.argv.index('--stages') + 1].split(',')) if '--stages' in sys.argv else None
c = np.load(D + '/calls.npz'); meta = json.load(open(D + '/names.json'))
products = pickle.load(open(D + '/products.pkl', 'rb'))
names = meta['names']; st_names = meta['stages']
so = np.array(meta['stage_ops'])
name, parent, p_inner, p_op = c['name'], c['parent'], c['p_inner'], c['p_op']
agg = collections.Counter(); cnt = collections.Counter()
for j, p in enumerate(products):
    st = st_names[int(np.searchsorted(so, p_op[j], side='right') - 1)]
    if stages and st not in stages:
        continue
    chain = []
    k = int(p_inner[j])
    while k >= 0 and len(chain) < depth:
        chain.append(names[name[k]]); k = int(parent[k])
    key = (st, ' < '.join(chain), p[3])
    agg[key] += max(p[3], 0); cnt[key] += 1
for (st, ch, terms), T in sorted(agg.items(), key=lambda kv: (kv[0][0], -kv[1])):
    print(f'{st:>17} {T:7d} T {cnt[(st, ch, terms)]:5d}x terms={terms:3d}  {ch}')
