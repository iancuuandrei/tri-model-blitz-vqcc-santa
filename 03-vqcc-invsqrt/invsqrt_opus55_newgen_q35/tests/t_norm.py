import sys, time
sys.path.insert(0, 'gen'); sys.path.insert(0, 'model')
import numpy as np
from kit import Circ, Sim
import norm as NM
from chain import norm as mnorm, MAX_X
t0 = time.time()
c = Circ(35)
X = list(range(22))
F = NM.norm_forward(c, X)
cut = len(c.ops)
tof_f = sum(1 for o in c.ops if o[0] in (6, 7, 2)) if False else None
NM.norm_undo(c, X, F)
print('ops', len(c.ops), 'cut', cut, 'free at end', sorted(c.free))
s = Sim(c, outcome=7).run(cut)
x = np.arange(1, MAX_X + 1, dtype=np.int64)
n_ref, k_ref = mnorm(x)
n = s.reg(X); k = s.reg(F)
print('n ok', np.array_equal(n, n_ref), 'k ok', np.array_equal(k, k_ref), 'toffoli fwd', s.mean_toffoli())
bad = s.zero_except(X + F); print('nonzero scratch after fwd:', bad)
t1 = s.mean_toffoli()
s.run()
print('x restored', s.bs.x_restored(), 'scratch clean', s.bs.scratch_clean(), 'sign garbage', s.sign_any(),
      'toffoli undo', s.mean_toffoli() - t1, f'{time.time()-t0:.1f}s')
