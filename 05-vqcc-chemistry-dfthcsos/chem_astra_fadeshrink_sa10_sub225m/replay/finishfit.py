# SPDX-License-Identifier: Apache-2.0
"""Continue one seeded fit, then freeze on progressively coarser angle grids."""
from fresh import *
from quantize import run
from dual import minimum
def polish():
    t.manual_seed(6841)
    t.use_deterministic_algorithms(True)
    f=np.load('reference.npz')
    M=f['v']
    u,w=loadvw('fresh127')
    u,w=cone_step(M,u,w,16000,'polished')
    u,w=cone_step(M,u,w,16000,'polished2')
    if not Path('density.npy').exists():
        den,g=minimum(f['a'],float(f['g0']),v=M,steps=500)
        np.save('density.npy',den)
    return u,w
if __name__=='__main__':
    u,w=polish()
    run('polished2',9,'seed9','std')
    run('polished2',8,'seed8','std')
    run('polished2',7,'seed7','std')
