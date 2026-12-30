# SPDX-License-Identifier: Apache-2.0
"""All 8! S3 orders on fixed witnesses by a subset recursion with
explicit comparison of all incoming bases up to triangular equivalence.
No scheduling decision is read from private inputs by any gate program."""
import itertools
from reorder import *
def step(a,b,delta):
    ar=A.poly_mod_quad_vec(a,delta);br=A.poly_mod_quad_vec(b,delta)
    rn,rd=A.ratio2(ar,br,delta)
    r=mul(rn,I[rd]);rem,c=A.divmod2(a^A.pencil(b,r),delta)
    assert not rem[:,rd!=0].any()
    cr=A.poly_mod_quad_vec(c,delta)
    qn,qd=A.ratio2(br,cr,delta)
    q=mul(qn,I[qd]);rem,e=A.divmod2(b^A.pencil(c,q),delta)
    assert not rem[:,(rd!=0)&(qd!=0)].any()
    return c,e,rd!=0,qd!=0
def equivalent(a,b,c,e):
    # e=lambda b, c=lambda^-1 a+(u+vX)b, including degree drops.
    index=np.arange(a.shape[1])
    top=len(b)-1-np.argmax(b[::-1]!=0,axis=0)
    head=b[top,index];assert head.all()
    lam=mul(e[top,index],I[head]);assert lam.all()
    eq(e,mul(b,lam))
    diff=c^mul(a,I[lam]);v=mul(diff[top+1,index],I[head])
    res=diff.copy();res[1:]^=mul(b,v)
    u=mul(res[top,index],I[head]);res[:-1]^=mul(b,u)
    assert not res.any()
def run():
    x,raw,oracle,lab=examples()
    d=padded(x,A.build_padding_family())[0][:,:36].T.astype(np.int32)
    blind=load(ROOT/'receipts'/'order_samples.json')['VERIFIED']['cohorts']['blind']['examples']
    ids=['new_'+str(u['index']) if i<3 else 'paired_'+str(u['weight']) for i,u in enumerate(lab)]
    for row in blind:
        rawd=tw.locator(I[np.array(row['roots'],np.int32)[:,None]])
        dt=A.apply_padding_words(rawd,np.zeros_like(rawd[:-1]),A.build_padding_family())[0]
        d=np.hstack((d,dt));ids.append('independent_'+str(row['row']))
    n=len(ids);a=A.SQRT[d[1::2]];v=A.SQRT[d[::2]]
    b=(v^mul(a,mul(v[-1],I[a[-1]])))[:-1]
    starts=a,b
    active={0:(a,b)}
    routes=np.zeros((256,n),np.int64);routes[0]=1
    common=[1]+[0]*255;allowed={};joins=0;edges=0
    blocked=[]
    for mask in range(255):
        if mask not in active:continue
        a,b=active[mask]
        for j,delta in enumerate(D):
            if mask>>j&1:continue
            nxt=mask|1<<j
            c,e,r,t=step(a,b,delta)
            valid=(routes[mask]!=0)&r&t
            for lane in np.flatnonzero((routes[mask]!=0)&~valid):
                blocked.append([ids[int(lane)],mask,j,1 if not r[lane] else 2])
            allowed[mask,j]=sum(1<<int(i) for i in np.flatnonzero(valid));edges+=1
            if valid.all():common[nxt]+=common[mask]
            if not valid.any():continue
            if nxt not in active:active[nxt]=np.zeros_like(c),np.zeros_like(e)
            olda,oldb=active[nxt];old=routes[nxt]!=0
            join=valid&old
            if join.any():
                equivalent(olda[:,join],oldb[:,join],c[:,join],e[:,join])
                joins+=int(join.sum())
            new=valid&~old
            olda[:,new]=c[:,new];oldb[:,new]=e[:,new]
            routes[nxt,valid]+=routes[mask,valid]
    assert active[255][1].all()
    # Enumerate schedules as a second check of path counting. Include
    # zero-success prefixes in the total and record no per-row choice.
    full=(1<<n)-1;counts=[0]*n;all_pass=0;example=None
    def membership(perm):
        mask=0;keep=full
        for j in perm:
            keep&=allowed.get((mask,j),0)
            mask|=1<<j
        return keep
    for ix,perm in enumerate(itertools.permutations(range(8))):
        keep=membership(perm)
        if keep==full:
            all_pass+=1
            if example is None:example=perm
        for i in range(n):counts[i]+=keep>>i&1
        if ix%503==0 or ix in (0,5040,40319):
            a,b=starts;ok=np.ones(n,bool)
            for j in perm:
                a,b,r,t=step(a,b,D[j]);ok&=r&t
            assert keep==sum(1<<int(i) for i in np.flatnonzero(ok))
    assert ix==40319 and counts==routes[-1].tolist() and common[-1]==all_pass
    summary=dict(input_ids=ids,passed_orders=counts,all_pass=all_pass,example=example,
        states=len(active),orders=ix+1,edges=edges,joins=joins,initial_failures=blocked,
        archived_mask=membership(tuple(range(8))),transposed_mask=membership((1,0,2,3,4,5,6,7)))
    print('VERIFIED all orders',len(active),edges,joins,counts,all_pass,example,flush=True)
    finish('orders',summary,scope='On these supplied supports only. Fixed schedules are public. No claim of global nonsingularity or conditional routing.')
if __name__=='__main__':run()
