import sys, time
sys.path.insert(0, 'gen'); sys.path.insert(0, 'model')
import numpy as np
from kit import Circ, Sim
import norm as NM, root as RT
from chain import norm as mnorm, root as mroot, MAX_X
t0 = time.time()
c = Circ(35)
X = list(range(22))
F = NM.norm_forward(c, X)
cut0 = len(c.ops)
RT.root_forward(c, X)
RT.centre_forward(c, X)
cut1 = len(c.ops)
RT.centre_undo(c, X)
RT.root_undo(c, X)
cut2 = len(c.ops)
NM.norm_undo(c, X, F)
s = Sim(c, outcome=11).run(cut0)
tof0 = s.mean_toffoli()
s.run(cut1)
x = np.arange(1, MAX_X + 1, dtype=np.int64)
n_ref, k_ref = mnorm(x); q_ref, d_ref, delta_ref = mroot(n_ref)
delta = s.reg(X[0:16], signed=True); qv = s.reg(X[16:22]) + 64
print('delta ok', np.array_equal(delta, delta_ref), 'q ok', np.array_equal(qv, q_ref),
      'tof root+centre', s.mean_toffoli() - tof0, 'scratch', s.zero_except(X + F))
tof1 = s.mean_toffoli()
s.run(cut2)
print('n back', np.array_equal(s.reg(X), n_ref), 'tof undo', s.mean_toffoli() - tof1, 'sign', s.sign_any())
s.run()
print('x restored', s.bs.x_restored(), 'clean', s.bs.scratch_clean(), 'sign', s.sign_any(), 'total tof', s.mean_toffoli(), f'{time.time()-t0:.1f}s')
