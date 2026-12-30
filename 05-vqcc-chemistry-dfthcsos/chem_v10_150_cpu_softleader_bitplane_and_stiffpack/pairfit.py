# SPDX-License-Identifier: Apache-2.0
from refit import *
from t_hyperplane_140 import contract_general
from itertools import product
def trial(key):
 _,name,ks,ms=key.split('_')
 source='35' if name=='top' else name
 f=inputs(source);k=int(ks);m=int(ms)
 diag=np.load('chem/diag_'+source+'.npz')
 d=np.maximum(diag['e1']/14+diag['e2'],1e-18)
 if name=='top':
  order=json.load(open('chem/mapping_35.json'))['new_to_old']
  f=dict(np.load('chem/topo_car5_35.npz'));d=d[:,order]
 orig=f['angle_words'];q=orig.copy()
 groups=[3,6,9,11,13,15] if name=='148' else [k-1,k,k+1]
 pos=groups.index(k)
 bestcost=[];opt={}
 for j in range(5):
  banks=[[5*i+j for i in range(groups[t],groups[t+1])] for t in (pos-1,pos)]
  for bps in [1,2]:
   # The two constant XOR updates retain every interior difference.
   def choices(ids):
    z=q[:,ids].astype(int)
    res=[]
    for residue in range(1<<bps):
     vals=np.arange(residue,32,1<<bps)
     ds=(z[:,:,None]^vals)-z[:,:,None]
     loss=(d[:,ids,None]*ds**2).sum(1)
     pick=loss.argmin(1)
     res.append((loss.min(1),vals[pick]))
    return tuple(np.stack(t,axis=1) for t in zip(*res))
   r0,r1=banks
   c0,v0=choices(r0);c1,v1=choices(r1)
   dif=(q[:,r0[-1]]^q[:,r1[0]])&((1<<bps)-1)
   ji=np.arange(1<<bps)^dif[:,None];ai=np.arange(len(q))
   loss=c0+c1[ai[:,None],ji]
   pick=loss.argmin(1)
   opt[j,bps]=(float(loss.min(1).sum()),r0,r1,v0[ai,pick],v1[ai,pick^dif])
 masks=min((z for z in product(range(3),repeat=5) if sum(z)==30-m and max(z)==(1 if m==26 else 2) and min(z)>=(1 if m==24 else 0)),key=lambda z:sum(opt[j,n][0] for j,n in enumerate(z) if n))
 for j,bps in enumerate(masks):
  if not bps:continue
  cost,r0,r1,x0,x1=opt[j,bps]
  q[:,r0]^=x0[:,None].astype('u1');q[:,r1]^=x1[:,None].astype('u1')
  assert not np.any((q[:,r0[-1]]^q[:,r1[0]])&((1<<bps)-1))
 def delta(q,i):return q[:,i*5-5:i*5]^q[:,i*5:i*5+5]
 assert len(contract_general(delta(q,k),4)[1])==m
 if name=='148':
  for i in [4,5,7,8,10,12,14]:assert np.array_equal(delta(q,i),delta(orig,i))
 fitted,z=optimize_fit(update(f,angle_words=q),90,18)
 z.update(changed_words=int((orig!=q).sum()),key=key,planes=masks,sha256=g.sha256_bytes(q.tobytes()))
 g.safe_dump_json(f'chem/{key}.json',z)
 print(key,masks,z['post'],flush=True)
 np.savez(f'chem/{key}.npz',**fitted)
if __name__=='__main__':run(sys.argv[1:],trial)
