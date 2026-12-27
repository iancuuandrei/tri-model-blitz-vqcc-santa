import sys, time, numpy as np
sys.path.insert(0, 'tools')
from common import *
t0=time.time()
ops, header, xq, nq = load(sys.argv[1])
c = constancy(ops, nq, xq)
np.save(sys.argv[2], c)
print('done', c.shape, time.time()-t0)
