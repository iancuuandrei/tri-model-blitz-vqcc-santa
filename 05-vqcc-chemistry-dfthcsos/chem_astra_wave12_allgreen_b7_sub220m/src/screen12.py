# SPDX-License-Identifier: Apache-2.0
"""Wave 12 continuous trials from the checked shifted Hamiltonian."""
from sweep import *

shapes = [(15,63,28),(15,63,30),(14,67,30),(13,72,32),(12,79,35),
          (10,94,42),(9,105,45),(9,127,45),(9,127,40),(10,127,41),
          (11,127,37),(12,127,36)]
stages = [(3000,4e-6,5.5e-9,1.3e-6),(3300,1.6e-6,1.25e-9,4.e-7),
          (2400,7.e-7,2.4e-10,7.e-8)]
extra = [(4400,1.3e-6,1.2e-9,3e-7),(5400,4e-7,1.5e-10,2e-8)]
def cold(r,b,c):
    init()
    tag = f's{r}_{b}_{c}'
    M=np.load('reference.npz')['v']
    if not Path(tag+'cone.npz').exists():
        u,w=overparam_psd_init(r,b,c,M,seed=42)
        clear()
        cone_step(M,u,w,7600,tag+'cone')
        clear()
    if not Path(tag+'loc2.npz').exists():
        local(tag+'cone',tag+'loc',stages)
        clear()
    if not Path(tag+'d1.npz').exists():
        local(tag+'loc2',tag+'d',extra)
        clear()
    u,w=loadvw(tag+'d1')
    e=calc(u,w,M)[0]*1000
    d=dict(shape=w.shape,A=76+r*b,tag=tag,continuous_mHa=e,pass_gate=bool(e<12.5))
    print('SCREEN',d,flush=True)
    Path(tag+'.screen.json').write_text(json.dumps(d,indent=2))
if __name__=='__main__':
    for s in (shapes if not sys.argv[1:] else [tuple(map(int,arg.split('_'))) for arg in sys.argv[1:]]):
        cold(*s)

