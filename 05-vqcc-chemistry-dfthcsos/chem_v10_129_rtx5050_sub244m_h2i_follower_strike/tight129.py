# SPDX-License-Identifier: Apache-2.0
from project129 import *
import trellis129 as tr129
def codebook(delta):
    a=delta[:1472].reshape(92,16,5)
    mixed=((a^a[:,:1])&63).reshape(-1,5)
    raw=mixed.astype(np.int64)@(1<<np.arange(0,30,6))
    piv={}
    for v in raw.tolist():
        while v:
            k=v.bit_length()
            if k not in piv:
                piv[k]=v
                break
            v^=piv[k]
    assert len(piv)==16
    allw=np.array([0],np.int32)
    for v in piv.values():allw=np.r_[allw,allw^np.int32(v)]
    lookup={w:i for i,w in enumerate(allw.tolist())}
    return allw,np.array([lookup[v] for v in raw.tolist()]).reshape(92,16)
def tighten(p,j,K=40):
    name=f'code{j}'
    q,e,w,o=source('fixed2')
    h=prices(p,q,e,w,o)
    left=q[:,j*5-5:j*5];right=q[:,j*5:j*5+5]
    delta=left^right
    basis,raw=codebook(delta)
    pos=(np.arange(92)[:,None]*16+np.arange(8)).reshape(-1)
    z=[combine(terms(q,h,[5*j-5+k]),terms(q,h,[5*j+k]),np.zeros(len(q),'u1')) for k in range(5)]
    cost=np.stack([a for a,_ in z],1).astype('f4')*1.e8
    code=tr129.i32(basis)
    fees=t.empty((368,65536),device='cuda',dtype=t.float32)
    tag=raw[:,:8]^raw[:,8:]
    # 8 opposite pairs per bank, grouped into four pairs of equal parities.
    # Price each pair by its cheaper single-row correction in the existing code.
    for i in range(0,736,64):
        sl=slice(i,i+64)
        rows=pos[sl]
        tg=tr129.i32(tag.reshape(-1)[sl])
        def pay(rows):
            out=t.empty((len(rows),65536),device='cuda',dtype=t.float32)
            tr129.lib('coset',(256,len(rows)),(256,1),gpu(cost[rows],t.float32),code,code[tg.long()].contiguous(),out)
            return out
        pair=t.minimum(pay(rows),pay(rows+8))
        fees[i//2:i//2+len(rows)//2]=pair[::2]+pair[1::2]
    top=fees.topk(K,largest=False).indices.int().contiguous()
    ids=tr129.i32(np.arange(368).reshape(92,4))
    scores=t.empty((92,K**3),device='cuda',dtype=t.float32)
    pick=t.empty_like(scores,dtype=t.int32)
    tr129.lib('triples',((K**3+255)//256,92),(256,1),top,fees,ids,scores,pick,K)
    arg=scores.argmin(1)
    ix=(pick[tr129.rngs(92),arg].long()[:,None]+tr129.rngs(4))%4
    rows=ids.gather(1,ix).long()
    vals=top[rows[:,:3],t.stack([arg%K,arg//K%K,arg//(K*K)],1)]
    lead=top[:,0].clone()
    lead[rows[:,:3]]=vals
    lead[rows[:,3]]=vals[:,0]^vals[:,1]^vals[:,2]
    goal=np.repeat(cpu(lead).reshape(92,4),2,1)
    diff=basis[(tag^goal).reshape(-1)]
    flips=(diff[:,None]>>np.arange(0,30,6))&63
    def loss(rows):return cost[rows[:,None],np.arange(5),flips].sum(1)
    rows=pos+8*(loss(pos+8)<loss(pos))
    for k,(_,root) in enumerate(z):
        f=flips[:,k]
        x=root[rows,f]
        left[rows,k]^=shift(x)
        right[rows,k]^=shift(x^f)
    del fees,pair,scores,pick
    flush()
    d=(left^right)[:1472].reshape(92,16,5)
    for m in (9,11,13,14,15):
        assert not np.bitwise_xor.reduce(d[:,[i for i in range(16) if i&m==i]],1).any()
    audit(q,spec100,{10,12,14})
    m=metrics(p,q,e,w,o)
    log('projection',name=name,base='fixed2',j=j,rank=16,L=10,changes=int(np.sum(flips!=0)),**m)
    # First preserve the converged one-body rows. Re-open the unaffected leaders.
    q,w=relock(p,name,q,e,w,spec100,12)
    q,w=gridrun(p,q,e,w,spec100,name,2,True)
    y=co.tensor(co.decode(q[N:],e),w)
    w,o=co.gap_retract(p.chem,y,w,o)
    m=metrics(p,q,e,w,o)
    if m['e1_mHa']>21:o=co.absorb_one(p.chem,y,w,o,co.decode(q[:N],e),.01984)
    it=260 if m['e2_mHa']<20.6 else 38
    return refine(p,name,q,e,w,o,spec100,{10,12,14},it,2e-7,.01990,False)
