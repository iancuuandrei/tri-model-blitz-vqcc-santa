# SPDX-License-Identifier: Apache-2.0
from refit import *
from t_hyperplane_140 import contract_general
from itertools import product
def offset_fit(cost):
 # Fit one unrestricted 16-entry low vector XOR one bit per bank, exactly per plane.
 n=len(cost);nb=(n+15)//16;ii=np.arange(n)
 s=np.zeros(n,'i8')
 L=np.arange(16)
 for bps in ([0] if cost.shape[1]==2 else [1,0,1,0]):
  v=s&~(1<<bps)
  diff=np.zeros(nb*16)
  diff[:n]=cost[ii,v|(1<<bps)]-cost[ii,v]
  diff=diff.reshape(nb,16)
  best=-1
  for a in range(0,32768,4096):
   pat=1.-2.*((np.arange(a,a+4096)[:,None]>>L)&1)
   scores=pat@diff.T
   objs=abs(scores).sum(1)
   j=objs.argmax()
   if objs[j]>best:
    best=objs[j];out=(pat[j,None,:]*np.sign(scores[j,:,None]+1.e-50)<0).astype(int).ravel()[:n]
  s=v|(out<<bps)
 return s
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
   losses=np.stack([(c0+c1[ai[:,None],ji^v]).min(1) for v in range(1<<bps)],axis=1)
   ofs=offset_fit(losses)
   ji^=ofs[:,None]
   loss=c0+c1[ai[:,None],ji]
   pick=loss.argmin(1)
   opt[j,bps]=(float(loss.min(1).sum()),r0,r1,v0[ai,pick],v1[ai,pick^dif^ofs],ofs)
 masks=min((z for z in product(range(3),repeat=5) if sum(z)==30-m and max(z)==(1 if m==26 else 2) and min(z)>=(1 if m==24 else 0)),key=lambda z:sum(opt[j,n][0] for j,n in enumerate(z) if n))
 for j,bps in enumerate(masks):
  if not bps:continue
  cost,r0,r1,x0,x1,expected=opt[j,bps]
  q[:,r0]^=x0[:,None].astype('u1');q[:,r1]^=x1[:,None].astype('u1')
  delta0=(q[:,r0[-1]]^q[:,r1[0]])&((1<<bps)-1)
  assert np.array_equal(delta0,expected)
  assert not np.any(delta0^delta0[np.arange(len(q))//16*16]^delta0[np.arange(len(q))%16]^delta0[0])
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


