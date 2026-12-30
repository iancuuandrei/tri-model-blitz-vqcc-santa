# SPDX-License-Identifier: Apache-2.0
from banks import *
import sys
sys.path.insert(0,str(src.parent.parent/'data/official/verifiers/dfthcsos/scoreinfra'))
import dfthc_math as dm
def read(n):
 return [json.loads(t) for t in Path(n+'.jsonl').read_text().splitlines()]
def data(p):
 with np.load(p) as z:return dict(z)
def assess(U,W,v=None,o=None):
 # Independent orbital reconstruction through the official kernel. The gram
 # identity below differs from the tiled residual used by the search.
 y=np.empty((len(W),W.shape[-1],D))
 for a in range(len(W)):
  x=dm.reconstruct_x(U[a:a+1],W[a:a+1])[0]
  y[a]=pack(x)
 y=y.reshape(-1,D)
 z=y@y.T
 e2=1000*np.sqrt(m2+np.vdot(z,z)-2*np.vdot(y,y@M))
 if v is None:return float(e2)
 # Use h1_thc=base and zero S,beta because the fixed terms are folded in.
 x=np.tril(full(y))+np.tril(full(y),-1).transpose(0,2,1)
 x=x.reshape(len(W),W.shape[-1],N,N)
 e1=1000*dm.h1_thc_reconstruction_error(v,base,np.zeros_like(base),0.,113,o,x)
 return float(e1),float(e2)
def dummy(u,w,tie):
 # Re-optimize each conditional covariance while keeping aliases weightless.
 r,b,c=w.shape;own=(tie==np.arange(r*b)).reshape(r,b)
 v=np.where(own[...,None],w,0.)
 bases=[];local=[];target=[]
 for a in range(r):
  p=P(u[a,own[a]])
  l=np.linalg.cholesky(p@p.T);q=np.linalg.solve(l,p)
  bases.append(q);local.append(l);target.append((q@M)@q.T)
 z=[l.T@v[a,own[a]] for a,l in enumerate(local)]
 cross=[[p@q.T for q in bases] for p in bases]
 for _ in range(10):
  for a in range(r):
   rest=np.column_stack([cross[a][h]@z[h] for h in range(r) if h!=a])
   z[a]=cw(target[a]-rest@rest.T,c)
 for a in range(r):v[a,own[a]]=np.linalg.solve(local[a].T,z[a])
 assert not np.any(v[~own])
 return float(err(Y(u,v)))
def main():
 assert sha(src/'M.npy')=='2d00d701075aa8e1ef9c32d0cbe5a20534386c4ff3027b9f2e4287843d750d6e'
 assert sha(src/'context.npz')=='187b9b05959e58025ad0fe229fcb65898e440381f77fe4f4fa36ed9469054c30'
 assert sha(inp24)=='bd5153018ea8eaed9053ede77f8798ce393c4c161d88e964b8a490a793779e40'
 assert not M.flags.writeable
 checked=[];selected=[];features={};dummies={}
 for kind in ['locks','controls','banks','aliases','more']:
  for r in read(kind):
   name=r['artifact'];z=data(name+'.npz')
   if kind in ('locks','controls','banks'):
    q,e,w,o=z['q'],z['e'],z['w'],z['o']
    if kind=='banks':
     assert np.array_equal(q[:76],np.load(inp15)['angle_words'][:76])
     pad=z['padded']
     assert np.array_equal(q[N:],pad[N:len(q)])
     assert affine_rank(pad)==r['affine_ranks'] and max(r['affine_ranks'])<=r['K']
     assert bankrank(pad)==r['bank_ranks']
     assert audit(pad,15 if r['variant']=='joint' else 0)==r['output']
     for a,b in r['pairs']:assert np.array_equal(pad[a*16:(a+1)*16]^pad[b*16:(b+1)*16],z['mask'])
    else:
     assert audit(q,r['k'],r['m'])==r['ranks']
     order=z['order'];b=w.shape[1]
     assert np.array_equal(np.sort(order),np.arange(len(q)))
     assert np.all(order[:N]<N) and np.all((order[N:]-N)//b==np.arange(len(q)-N)//b)
    v=dm.reconstruct_u_vectors(q.astype(float)/64,e)
    assert np.max(np.abs(v-decode(q,e)))<3e-14
    if kind=='controls' or (kind=='locks' and r['k'] in [2,15]) or (kind=='banks' and r['K'] in (65,80)):
     e1,e2=assess(v[N:].reshape(*w.shape[:2],N),w,v[:N],o)
     selected.append([name,e1-r['e1'],e2-r['e2']])
   else:
    u,w,tie=z['U'],z['W'],z['tie']
    assert np.array_equal(u.reshape(-1,N),u.reshape(-1,N)[tie])
    assert np.max(abs(np.linalg.norm(u,axis=2)-1))<2e-13
    if kind=='aliases' and not r['partial']:
     H=(76+len(tie)+15)//16
     inds=np.arange(H)
     labels=np.zeros(H,'i4')
     for hidx in range(4,H):
      loc=np.arange(max(0,16*hidx-76),min(len(tie),16*(hidx+1)-76))
      donors=np.unique((tie[loc]+76)//16)
      assert len(donors)==1 and np.all(tie[loc]%16==loc%16)
      labels[hidx]=donors[0]
     labels[:4]=labels[4]
     affine=np.stack([np.ones(H,int)]+[inds>>k&1 for k in range(7)],axis=1).astype('u1')
     onehot=np.eye(H,dtype='u1')[labels]
     assert rank(onehot)==r['K']
     features[name]=rank(np.column_stack((onehot,affine)))
     if r['K']==74:dummies[name]=dummy(u,w,tie)
    if kind=='more' or r['K']==74 or r.get('partial'):
     selected.append([name,0.,assess(u,w)-r['grouped']])
   checked.append(name)
 a=max(abs(v[1]) for v in selected);b=max(abs(v[2]) for v in selected)
 assert a<1.e-7 and b<5.e-6
 assert len(set(checked))==len(checked)
 log('checks',tables=len(checked),local_crosschecks=len(selected),diff_e1=a,diff_e2=b,changes=selected,feature_ranks=features,dummies=dummies,dm_sha=sha(dm.__file__))
if __name__=='__main__':main()


