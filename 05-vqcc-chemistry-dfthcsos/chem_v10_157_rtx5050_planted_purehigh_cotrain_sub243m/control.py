# SPDX-License-Identifier: Apache-2.0
"""Counterfactual controls on exactly the same U/W and tree. Compare local grid constraints without relaxation."""
from chemistry import *
from schur_fast import schur_numpy,derivatives
from grids import spec,arms,chart
import guard157 as guard
guard.pin()
def control(tag):
    name,s,mid=spec(tag)
    mid=mid[76:]
    with np.load('inputs/continuous/'+name+'.npz') as z:u,w=z['U'],z['W']
    e=np.load('inputs/'+{'11_127_35':'tree_stiffpack','11_127_37':'tree_stiffpack_37','12_111_35':'tree12'}[name]+'.npy')
    v,d=derivatives(u,e)
    h=schur_numpy(v,w,d).reshape(-1,75).clip(min=0)
    del d
    x=chart(u.reshape(-1,76),e,mid[:,:5]//64)[0]
    M=np.load('M.npy',mmap_mode='r')
    def measure(q):
        y=tensor(dm.reconstruct_u_vectors((q+mid)/64,e).reshape(u.shape),w)
        return float(np.linalg.norm(y.T@y-M)*1000)
    base=np.clip(x.round(),-32,31)
    row=dict(dense=measure(base))
    for shared in (False,True):
        fixed=base.copy()
        for start in range(-12,len(u.reshape(-1,76)),16):
            sl=slice(max(0,start),start+16)
            r=np.arange(s.max())[:,None,None]%s
            opts=s*np.clip(np.rint((x[sl]-r)/s),-32/s,32/s-1)+r
            cost=np.sum((x[sl]-opts)**2*h[sl],1)
            if shared:cost=np.tile(cost.reshape(len(cost),15,5).sum(1),(1,15))
            best=cost.argmin(0)
            fixed[sl]=opts[best,:,np.arange(75)].T
        assert np.all(((fixed.astype(int)^fixed[np.maximum((np.arange(len(fixed))+76)//16*16-76,0)].astype(int))&(s-1))==0)
        row['shared' if shared else 'independent']=measure(fixed)
        row['shared_tail_only' if shared else 'independent_tail_only']=measure(np.where(s>1,fixed,x))
    row['peak_rss']=peak()
    print(tag,row,flush=True)
    save('checks/control_'+tag+'.json',row)
for tag in ('P7_m16_35','P9_mix_35','P11_sota_35','P9_mix_37','P7_m16_12'):
    if int(guard.smi())==0:break
    control(tag)
