import sys, os, pickle, itertools
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'gen')); sys.path.insert(0, os.path.join(HERE, '..', 'tools'))
import numpy as np
from kit import Circ, Sim, set_reg
import xag_emit as XE, xagsyn as X
names, circ = pickle.load(open(os.path.join(HERE, '..', 'analysis', 'frame_pre3_xag.pkl'), 'rb'))
print(names, circ['k'])
for g in circ['gates']:
    print(g)
print('out', circ['out'])
n = len(names)
# exhaustive over 2^n inputs: circuit vs evaluate
N = 1 << n
c = Circ(16, nx=n)
ins = [(j, 0) for j in range(n)]
tgt = 10
temps = [11, 12, 13, 14]
c.free = [15]
XE.compute(c, circ, ins, tgt, temps)
cut = len(c.ops)
XE.erase(c, circ, ins, tgt, temps)
rows = np.arange(N, dtype=np.int64)
s = Sim(c, rows=rows + 1, outcome=3)
for j in range(n):
    set_reg(s, [j], (rows >> j) & 1)
for w in range(n, 16):
    s.bs.q[w] = s.bs.q[w] & 0
s.run(cut)
got = s.wire(tgt)
exp = np.array([X.evaluate(circ, tuple((r >> j) & 1 for j in range(n))) for r in rows])
print('compute mismatches', int((got != exp).sum()), 'temps clean', [int(s.wire(t).any()) for t in temps])
s.run()
print('after erase: tgt', int(s.wire(tgt).any()), 'temps', [int(s.wire(t).any()) for t in temps], 'sign', s.sign_any())
