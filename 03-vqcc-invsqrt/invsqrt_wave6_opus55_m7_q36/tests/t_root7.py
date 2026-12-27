import sys, time, os
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'gen')); sys.path.insert(0, os.path.join(HERE, '..', 'model'))
import numpy as np
from kit import Circ, Sim
import norm as NM, root7 as RT
import chain7 as M
t0 = time.time()
c = Circ(36)
X = list(range(22))
F = NM.norm_forward(c, X)
cut0 = len(c.ops)
RT.root_forward(c, X)
cutr = len(c.ops)
RT.centre_forward(c, X)
cut1 = len(c.ops)
RT.centre_undo(c, X)
RT.root_undo(c, X)
cut2 = len(c.ops)
NM.norm_undo(c, X, F)
s = Sim(c, outcome=11).run(cut0)
tof0 = s.mean_toffoli()
x = M.xs_all()
n_ref, k_ref = M.norm(x); q_ref, d_ref, delta_ref = M.root(n_ref)
print('n ok', np.array_equal(s.reg(X), n_ref), 'k ok', np.array_equal(s.reg(F), k_ref))
s.run(cutr)
tofr = s.mean_toffoli()
s.run(cut1)
delta = s.reg(X[0:15], signed=True); qv = s.reg(X[15:22]) + 128
print('delta ok', np.array_equal(delta, delta_ref), 'q ok', np.array_equal(qv, q_ref),
      'tof root', tofr - tof0, 'centre', s.mean_toffoli() - tofr, 'scratch', s.zero_except(X + F))
tof1 = s.mean_toffoli()
s.run(cut2)
print('n back', np.array_equal(s.reg(X), n_ref), 'tof undo', s.mean_toffoli() - tof1, 'sign', s.sign_any())
s.run()
print('x restored', s.bs.x_restored(), 'clean', s.bs.scratch_clean(), 'sign', s.sign_any(), 'total tof', s.mean_toffoli(), f'{time.time()-t0:.1f}s')
