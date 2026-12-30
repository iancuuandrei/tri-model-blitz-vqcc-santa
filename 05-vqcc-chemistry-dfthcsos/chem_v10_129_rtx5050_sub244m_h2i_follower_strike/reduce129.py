# SPDX-License-Identifier: Apache-2.0
from tight129 import *
def subgroup(q,h,j,rank,seed,K=24):
    # Retain the original B14 subspace. Restrict its in-bank variation to
    # a codimension 2 or 4 subspace and preserve all previous quartet XORs.
    n=len(q)
    d=q[:,j*5-5:j*5]^q[:,j*5:j*5+5]
    codes,_=codebook(d)
    zz=((d^d[np.arange(n)//16*16])&63).astype('i8')@(1<<np.arange(0,30,6))
    idx={v:i for i,v in enumerate(codes.tolist())}
    raw=np.array([idx[x] for x in zz.tolist()])
    funcs=[combine(terms(q,h,[5*j-5+k]),terms(q,h,[5*j+k]),np.zeros(n,'u1')) for k in range(5)]
    cost=np.stack([a for a,_ in funcs],1).astype('f4')*1.e8
    fees=t.empty((n,65536),device='cuda',dtype=t.float32)
    tr129.lib('coset',(256,n),(256,1),gpu(cost,t.float32),tr129.i32(codes),tr129.i32(np.zeros(n)),fees)
    Q=quad(n)
    rng=np.random.default_rng(seed)
    best=(np.inf,None)
    l=16-rank;S=1<<l
    for attempt in range(5):
        p=np.r_[1<<np.arange(l),rng.integers(1,S,size=rank)]
        labels=np.bitwise_xor.reduce(((np.arange(65536)[:,None]>>np.arange(16))&1)*p,axis=1)
        ix=labels[raw]
        group=gpu(np.argsort(labels).reshape(S,-1),t.long)
        tile=t.empty((n,S),device='cuda',dtype=t.float32)
        for a in range(0,n,96):
            tile[a:a+96]=fees[a:a+96][:,group.ravel()].reshape(-1,S,1<<rank).amin(-1)
        bat=np.add.reduceat(cpu(tile)[np.arange(n)[:,None],ix[:,None]^np.arange(S)],np.arange(0,n,16),axis=0)
        tags=ix^bat.argmin(1)[np.arange(n)//16]
        top=t.empty((n,K),dtype=t.int32,device='cuda')
        for a in range(0,n,96):
            ids=group[gpu(tags[a:a+96],t.long)]
            top[a:a+96]=ids.gather(1,fees[a:a+96].gather(1,ids).topk(K,largest=False).indices).int()
        lead=top[:,0].clone()
        ids=tr129.i32(Q)
        scores=t.empty((len(Q),K**3),device='cuda',dtype=t.float32)
        pick=t.empty_like(scores,dtype=t.int32)
        tr129.lib('triples',((K**3+255)//256,len(Q)),(256,1),top,fees,ids,scores,pick,K)
        arg=scores.argmin(1)
        ix=(pick[tr129.rngs(len(Q)),arg].long()[:,None]+tr129.rngs(4))%4
        rows=ids.gather(1,ix).long()
        vals=top[rows[:,:3],t.stack([arg%K,arg//K%K,arg//(K*K)],1)]
        lead[rows[:,:3]]=vals
        lead[rows[:,3]]=vals[:,0]^vals[:,1]^vals[:,2]
        price=float(fees[tr129.rngs(n),lead.long()].sum())
        if price<best[0]:best=price,codes[cpu(lead)]
    q=q.copy()
    for k,(_,root) in enumerate(funcs):
        v=(best[1]>>(6*k))&63
        u=root[np.arange(n),v]
        q[:,5*j-5+k]^=shift(u)
        q[:,5*j+k]^=shift(u^v)
    return q
def reduce(p,base,j,r):
    guard(t)
    q,e,w,o=source(base)
    ref=q.copy()
    h=prices(p,q,e,w,o)
    name=base+'B'+str(j)+'r'+str(r)
    small=len(w)==11
    spec=dict(spec100) if small else {14:16}
    spec[j]=r;l12={10,12,14} if small else {14}
    q=subgroup(q,h,j,r,129+j+r)
    flush()
    audit(q,spec,l12)
    log('projection',name=name,base=base,j=j,rank=r,L=12,**metrics(p,q,e,w,o))
    q,w=relock(p,name,q,e,w,spec,steps=12)
    q,w=gridrun(p,q,e,w,spec,name,2,small)
    y=co.tensor(co.decode(q[N:],e),w)
    w,o=co.gap_retract(p.chem,y,w,o)
    m=metrics(p,q,e,w,o)
    log('psd',name=name,**m)
    if not small:
        H=p.chem.base-full(o.ravel()@co.tensor(co.decode(q[N:],e),w))
        q[:N],_=tr129.anneal(q[:N],e,H,mask(spec),1291,n=55)
    if m['e2_mHa']<22:
        y=co.tensor(co.decode(q[N:],e),w)
        o=co.absorb_one(p.chem,y,w,o,co.decode(q[:N],e),.01984)
        w,o=co.gap_retract(p.chem,y,w,o)
        p.chem.e=e
        w,o,st=co.fit(p.chem,q,w,o,220 if m['e2_mHa']<20.5 else 55,3.,4e-7,.01990)
        log('fit',name=name,**st)
    endpoint(p,name,q,e,w,o,spec,l12,6,.005)
    flush()
