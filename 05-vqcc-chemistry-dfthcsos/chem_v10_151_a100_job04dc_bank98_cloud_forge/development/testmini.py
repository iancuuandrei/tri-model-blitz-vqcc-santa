# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import importlib,sys
m=importlib.import_module(next(Path.cwd().glob("job_04dc*.py")).stem)
np=m.np
m.imports(m.engine_root(None))
m.bind(m.HERE/'pretest/kernels.so')
state=m.load_state(m.HERE.parent/'chem_v10_a100_overnight/job04c_winners/11_127_35/candidate.npz')
class Sens:
    def call(self,op,state,*a):
        q=state[0]
        return {},dict(g=np.zeros_like(q,float),h=np.random.default_rng(42).random(q.shape))
q,e,w,hi=state
for name,s in m.arm_specs().items():
    x,y=m.project((q[:91],e,w[:1,:15,:4],hi[:1,:4]),Sens(),s,True)
    print(name,m.rss(),m.audit(x[0],s))
    for ch in s:
        if ch["mode"]=="omega":continue
        P=m.regular_prices(x[0][:17],np.zeros((17,75)),np.ones((17,75)),ch).astype('f4')
        T=np.asarray(ch['tags'][:17],'u2')
        m.retag(P,T,30-ch['mode'],ch['L'],np.random.default_rng(1))
    print("retag ok",name,m.rss())

