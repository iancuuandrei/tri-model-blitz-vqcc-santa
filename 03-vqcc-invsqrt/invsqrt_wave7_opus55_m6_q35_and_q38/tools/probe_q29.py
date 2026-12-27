import sys, time, numpy as np
sys.path.insert(0,'tools')
from common import *
import foldlab as F
ops, header, xq, nq = load('stage1/champ39.kmx')
fold=(2505, ['CX q35 q29','CX q29 q35','X q35'])
unfold=(16214, ['X q35','CX q29 q35','CX q35 q29'])
new, marks = F.build(ops, fold, unfold)
t0=time.time()
# probe: state at END entry (before oracle) -> check k3 determinable within patterns
st={}
def onp(i,s):
    st[i]=np.array([vals(s,w) for w in range(nq)])
sim=F.run(new, marks, nq, xq, 'zero', probes=[marks['oracle_set']], on_probe=onp)
print('run zero', time.time()-t0)
print(F.report(sim,'zero'))
br=F.bad_rows(sim); print('bad rows', len(br), br[:40])
V=st[marks['oracle_set']]
live=[w for w in range(nq) if V[w].any() and w!=35]
import depend as D
