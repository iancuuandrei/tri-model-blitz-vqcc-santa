# SPDX-License-Identifier: Apache-2.0
"""Export saturated-class PRE/POST states for the scheme: [k=9] rides the -3 load, [k=8] flips D[0].
Run from work/src. Writes tools/p1_states.json"""
import sys, json
import numpy as np
sys.path.insert(0, '.')
import importlib.util
spec = importlib.util.spec_from_file_location('pb', '../../tools/probe_born_lib.py')
pb = importlib.util.module_from_spec(spec); spec.loader.exec_module(pb)
x, kr, qi, di, tol, MARGIN, M = pb.x, pb.kr, pb.qi, pb.di, pb.tol, pb.MARGIN, pb.M
i9 = (kr == 9).astype(np.int64); k8 = (kr == 8).astype(np.int64)
s, _ = pb.div1p(qi, di, {-3: i9})
D = M.div2_dividend(s, np.zeros_like(kr)) ^ k8
y, r, ok = pb.finish(D)
E = np.abs(pb.errs(y)); best = E.min(axis=0); off = E.argmin(axis=0)
need = (tol.astype(np.int64) - best) >= MARGIN
assert np.all(need[kr >= 7] & ok[kr >= 7]), [int(v) for v in x[(kr >= 7) & ~(need & ok)]]
print('offsets', {int(a): int(o) for a, o in zip(x, off) if o}, 'max ratio k>=8', float((best / tol)[kr >= 8].max()))
sat = np.flatnonzero(kr >= 7)
def bits(v, n): return [((v >> i) & 1) for i in range(n)]
pre = np.array(bits(D & ((1 << 18) - 1), 18) + bits(qi - 128, 7)).T[sat]
post = np.array(bits(y, 25) + bits(qi - 128, 3) + bits(r, 2)).T[sat]
post7 = np.array(bits(y, 25) + bits(qi - 128, 7) + bits(r, 2)).T[sat]
assert len({tuple(p) for p in pre.tolist()}) == len(sat), 'PRE not injective'
assert len({tuple(p) for p in post.tolist()}) == len(sat), 'POST not injective'
out = dict(x=[int(v) for v in x[sat]], k=[int(v) for v in kr[sat]], pre=pre.tolist(), post=post.tolist(), post7=post7.tolist())
json.dump(out, open('../../tools/p1_states.json', 'w'))
print('rows', len(sat), 'k8', int(k8[sat].sum()), 'k9', int(i9[sat].sum()))
