# SPDX-License-Identifier: Apache-2.0
from finish import *
for tag in ('P7_m16_35','P9_mix_35','P11_sota_35','shared7_37'):
    name,step,mid=grids.spec(tag)
    z=np.load('inputs/continuous/'+name+'.npz')
    e=np.load('inputs/tree_stiffpack'+('_37' if name.endswith('37') else '')+'.npy')
    w,u,o=z['W'],z['U'],z['H2_I']
    M=Chemistry()
    H=M.base-full(o.ravel()@tensor(u,w))
    q2=mid[76:].astype('u1')
    y=one_grid(H,e,tag,q2)
    a=anneal(y,e,H,tag,32,0.,157)
    print(tag,grids.check(np.vstack((a,q2)),tag),ob.evaluate(y,e,H)[0],ob.evaluate(a,e,H)[0],peak(),flush=True)
