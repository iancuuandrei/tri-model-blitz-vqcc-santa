# SPDX-License-Identifier: Apache-2.0
"""Convert a spy trace (spy_calls.pkl + traced .kmb) into compact arrays:
  calls.npz: name code, file code, line, depth, c_op, r_op, parent (innermost enclosing call), stage index
  names.json: code tables;  args.pkl: {call k: args} only for calls that recorded arguments
  products.pkl: products list (unchanged) and products.npz: p_op, innermost enclosing call
usage: spy_compact.py TRACED.kmb spy_calls.pkl OUTDIR"""
import bisect, gc, json, os, pickle, sys
import numpy as np
from kmbcut import Cutter, tag_index

kmb, pkl, out = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(out, exist_ok=True)
cut = Cutter(kmb)
ti = tag_index(cut)
d = pickle.load(open(pkl, 'rb'))
calls, products = d['calls'], d['products']
del d
n = len(calls)
names, files = {}, {}
nm = np.zeros(n, np.int32); fl = np.zeros(n, np.int32); line = np.zeros(n, np.int32); depth = np.zeros(n, np.int32)
args = {}
for k in range(n):
    c = calls[k]
    nm[k] = names.setdefault(c[0], len(names))
    fl[k] = files.setdefault(c[1], len(files))
    line[k] = c[2]; depth[k] = c[3]
    if c[4]:
        args[k] = c[4]
    calls[k] = None
del calls
gc.collect()
c_op = ti['c'][:n].copy(); r_op = ti['r'][:n].copy()
assert (c_op >= 0).all() and (r_op >= 0).all()
parent = np.full(n, -1, np.int64)
stack = []
for k in range(n):
    s = int(c_op[k])
    while stack and r_op[stack[-1]] < s:
        stack.pop()
    parent[k] = stack[-1] if stack else -1
    stack.append(k)
stage_ops = [(op, t[7:]) for op, t in ti['stages'] if t.startswith('hybrid/')]
so = np.array([o for o, _ in stage_ops])
stage = np.searchsorted(so, c_op, side='right') - 1
p_op = ti['p'][:len(products)].copy()
# innermost enclosing call of each product
k0 = np.searchsorted(c_op, p_op, side='right') - 1
p_inner = np.full(len(products), -1, np.int64)
for j in range(len(products)):
    k = int(k0[j])
    while k >= 0 and r_op[k] < p_op[j]:
        k = int(parent[k])
    p_inner[j] = k
np.savez_compressed(os.path.join(out, 'calls.npz'), name=nm, fil=fl, line=line, depth=depth, c_op=c_op, r_op=r_op,
                    parent=parent, stage=stage, p_op=p_op, p_inner=p_inner)
json.dump(dict(names=sorted(names, key=names.get), files=sorted(files, key=files.get),
               stages=[t for _, t in stage_ops], stage_ops=[int(o) for o, _ in stage_ops]),
          open(os.path.join(out, 'names.json'), 'w'))
pickle.dump(args, open(os.path.join(out, 'args.pkl'), 'wb'), protocol=4)
pickle.dump(products, open(os.path.join(out, 'products.pkl'), 'wb'), protocol=4)
print('calls', n, 'with args', len(args), 'products', len(products), 'names', len(names))
