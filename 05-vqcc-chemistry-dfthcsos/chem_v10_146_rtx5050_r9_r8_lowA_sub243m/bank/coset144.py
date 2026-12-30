# Adapted by #146 for non-singleton partial banks and stricter limits. SPDX-License-Identifier: Apache-2.0
# SPDX-License-Identifier: Apache-2.0
from accel144 import t,kernel,tensor,compute
import project96 as p,bank98 as b,bank_solver82 as bank
from project96 import GP,combos,conditional,ptr
import numpy as np,ctypes as ct,functools
def batched(cost,base,K):
 n=len(base);opts=base.shape[1];lib=kernel()
 codes=tensor(b.tables()[-1].astype('i4'),'i4')
 ans=[]
 for start in range(0,n,max(1,48//opts)):
    cur=base[start:start+max(1,48//opts)]
    m=len(cur);r=m*opts*16
    f=tensor(cost[start*16:(start+m)*16],'f4')
    bs=tensor(cur,'i4')
    values=t.empty((r,65536),dtype=t.float32,device='cuda')
    lib[2](256,r,0,f,codes,bs,values,opts)
    val,ids=t.topk(values,K,dim=-1,largest=False,sorted=True)
    words=ids[:,0].int().contiguous()
    price=t.empty((m*opts,3),dtype=t.float32,device='cuda')
    lib[3](m*opts*3,1,0,values,ids,K,words,price)
    partial=val[:,0].view(m,opts,16)[:,:,[6,7,14,15]].sum(-1)
    pick=(partial+price.view(m,opts,3).sum(-1)).argmin(1)
    out=codes[words].view(m,opts,16)^bs[:,:,None]
    ans.append(out[t.arange(m,device='cuda'),pick].cpu().numpy())
    del values,val,ids,words
 return np.concatenate(ans).reshape(-1).astype('u4')
def omega(inp,h,shortlist=40,options=8):
 if len(inp)%16:
    pad=(-len(inp))%16
    ans=omega(np.pad(inp,((0,pad),(0,0),(0,0))),np.pad(h,((0,pad),(0,0),(0,0))),shortlist,options)[:len(inp)]
    bank.materialize(bank.pack5(ans),GP,12)
    return ans
 H=bank.null(GP);pp=[np.flatnonzero(row & (H.sum(0)==1))[0] for row in H]
 leader=combos(1<<np.array(pp));cost=conditional(inp,h)
 n=len(inp)//16
 pick=[]
 for i in range(0,n,8):
    mat=bank.prices(cost[i*16:min(i+8,n)*16],GP,False)[0]
    pick.append(leader[np.argsort(mat.reshape(-1,16,16384).sum(1),axis=1)[:,:options]])
 out=batched(cost,np.concatenate(pick),shortlist)
 delta=bank.unpack5(out).astype('i4')
 if len(inp)%16:delta=np.vstack((delta,(inp[-1,0]^inp[-1,1])&63))
 bank.materialize(bank.pack5(delta),GP,12)
 return delta
def price(q,g,h):
 cond,solver,codes=b.tables()
 n=len(q)
 q=np.ascontiguousarray(q,'u1');g=np.ascontiguousarray(g,'f8');h=np.ascontiguousarray(h,'f8')
 f=np.empty((n,5,64),'f4');root=np.empty(f.shape,'u1')
 cond(n,ptr(q),ptr(g),ptr(h),ptr(f),ptr(root))
 old=bank.pack5(q[:,:5]^q[:,5:])
 out=batched(f,old[::16,None],28)
 d=bank.unpack5(out);r=root[np.arange(n)[:,None],np.arange(5),d]
 y=bank.physical(np.column_stack((r,r^d)),q)
 assert np.array_equal(bank.pack5(y[:,:5]^y[:,5:]),out)
 return y
@functools.lru_cache(None)
def install():
 import one96
 rng=np.random.default_rng(358)
 costs=rng.random((64,5,64),dtype='f4')
 base=rng.integers(1<<30,size=(4,4),dtype='u4')
 out=batched(costs,base,40)
 a=np.empty(16,'u4');_,solver,codes=b.tables()
 for j in range(4):
    z=solver(4,40,ptr(costs[16*j:]),ptr(codes),ptr(base[j]),ptr(a))
    got=bank.unpack5(out[16*j:16*j+16])
    bill=costs[16*j+np.arange(16)[:,None],np.arange(5),got].sum()
    assert abs(z-bill)<1.e-5,(z,bill)
 print('GPU cosets matched native coset93.dll',flush=True)
 p.omega_delta=one96.omega_delta=omega
 b.price=price
