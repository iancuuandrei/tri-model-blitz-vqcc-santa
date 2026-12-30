# SPDX-License-Identifier: Apache-2.0
"""Witnesses for dirty additive charts. Probe the entire linear space in
each real frame, not just the particular payload which generated it."""
from echo33 import *
from itertools import combinations
def rank_batch(a):
    rows,cols,k=a.shape
    m=a.transpose(2,0,1).copy()
    out=np.zeros(k,dtype=np.int32);ids=np.arange(k,dtype=np.int32)
    for c in range(cols):
        live=(np.arange(rows)[None,:]>=out[:,None])&(m[:,:,c]!=0)
        use=ids[live.any(axis=1)]
        if not len(use):continue
        pos=out[use];pivot=np.argmax(live[use],axis=1)
        m[use,pos],m[use,pivot]=m[use,pivot],m[use,pos]
        u=mul(m[use,pos],iv[m[use,pos,c]][:,None])
        v=m[use,:,c].copy()
        v[np.arange(len(v)),pos]=0
        m[use]^=mul(u[:,None,:],v[:,:,None])
        out[use]+=1
    return out
def projection(a,b):
    # Input: 8 suffix words and the 2 anchor words. Head z3 fixed in
    # the first eight columns. Use the independent A3/B3 oracle.
    slots=np.eye(10,dtype=np.int32)
    raw={j:np.broadcast_to(slots[(j-4)*2:(j-4)*2+2,:,None],(2,10,b[3].shape[-1])) for j in SITES}
    z3=slots[8:,:,None]
    raw[3]=Z.ratio(Z.mul(Z.R[3],z3),Z.rem(b[3],3)[:,None],3)
    x=np.vstack([Z.contract(a[3],raw,p,3) for p in (0,1,2)])
    y=np.vstack([Z.contract(b[3],raw,p,3) for p in (0,1)])
    sig=np.bitwise_xor.reduce([Z.mul(Z.beta[3,j],Z.km(Z.rem(b[3],j)[:,None],raw[j],j)[1])
                 for j in range(3,8)],axis=0)
    return np.vstack([x,y,sig[None]]).astype(F.Z)
def response(r,q):
    # Three X pairs, two necessary Y pairs and one trace.
    w=np.eye(11,dtype=F.Z)[:,:,None]
    x=list(w[:6].reshape(3,2,11,1));y=list(w[6:10].reshape(2,2,11,1))
    sigma=w[10];result=[None]*3
    for i in (2,1,0):
        result[i]=Z.km(q[i],x[i],i)
        for p in range(i):
            y[p]=y[p]^Z.mul(Z.iv(Z.delta(p,i)),Z.km(q[i],x[p],p))
            x[p]=x[p]^Z.km(r[i],y[p],p)^Z.const(Z.mul(r[i][1],sigma))
    return np.vstack(result).astype(F.Z)
def ranks(fast):
    examples=[];bucket={}
    for name,i,x in chunks(fast):
        reasons,d,n,_,_=P.run_76_batch(x.T.astype(np.int32))
        ok=[j for j,z in enumerate(reasons) if not z]
        if not ok:continue
        good,_,_,_,a,b,r,q,_,_=Z.split_source(d[:,ok],n[:,ok],Counter())
        assert len(good)==len(ok)
        M=projection(a,b);L=response(r,q)
        expected=zeros(6,10,len(ok))
        for k in range(11):expected^=mul(L[:,k,None],M[k])
        if name=='weighted' and not i:
            for j in range(8):
                examples.append(L[:,:,j].copy())
                eq(F.lin(L[:,:,j],M[:,:,j]),expected[:,:,j])
        items=bucket.setdefault(name,dict(loaded=0,admitted=0,action=Counter(),suffix=Counter(),with_anchor=Counter(),materialized=Counter()))
        items['loaded']+=len(reasons);items['admitted']+=len(ok)
        for key,test in (('action',L),('suffix',expected[:,:8]),('with_anchor',expected),('materialized',M)):
            vec=rank_batch(test)
            for k in range(min(3,len(ok))):assert vec[k]==Z.rank(test[:,:,k])
            items[key].update(map(int,vec))
        if i%20480==0:print('VERIFIED',name,i,items['suffix'],items['materialized'],flush=True)
    opt=None
    for m in range(2,len(examples)+1):
        for chosen in combinations(range(len(examples)),m):
            delta=np.vstack([examples[j]^examples[chosen[0]] for j in chosen[1:]])
            if Z.rank(delta)==11:
                opt=chosen;break
        if opt:break
    assert opt
    print('VERIFIED response',opt,bucket,flush=True)
    return dict(groups=bucket,first_weighted_indices=opt,rank_of_stacked_differences=11,
        witness_matrices=[examples[j].tolist() for j in opt])
def budget():
    out={};ref=read(HERE/'max_pencil/receipt.json')['PROJECTED']
    for b in range(2,8):
        s=b-1;tail=8-b
        mat=np.array([[int(Z.wt[p,s,j]) for j in range(b,8)] for p in range(s)]
                    +[[int(Z.beta[s,j]) for j in range(b,8)]],dtype=F.Z)
        z=np.array([Z.iv(Z.delta(p,s)) for p in range(s)]+[1],dtype=F.Z)
        fits=Z.rank(mat)==Z.rank(np.column_stack([mat,z]))
        assert fits==(b<=4)
        part=(3*tail+1+int(not fits))*99
        q=sum(min(99*n,42*(2*n+1)) for n in range(1,s+1))
        r=sum(42*(2*n+1) for n in range(1,s))
        old=ref['all_blocks_per_row_direction'][str(b)]['old']
        out[b]=dict(anchor_covered=fits,terms=part,q=q,r=r,base_per_row_direction=old,
            arithmetic=part+q+r,credit_before_storage=4*(old-part-q-r))
    assert out[4]['arithmetic']==2214
    return out
if __name__=='__main__':
    data=ranks('--fast' in sys.argv)
    rates=budget()
    print('PROJECTED',[(k,v['credit_before_storage']) for k,v in rates.items()])
    write_result('response',data,arithmetic_only=rates,
      scope='Only the projection schedule that stores V and sigma along with X. No claim for re-reading or changing the representation. The gross arithmetic ignores the physical cost of staging and erasing the intermediate values.')
