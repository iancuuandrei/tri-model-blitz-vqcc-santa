# SPDX-License-Identifier: Apache-2.0
"""Pick two sparse linear error patterns with disjoint positive supports.
A third parity chooses which pattern to use and must cover both supports.
Optimize the number of surviving negatives over the free coefficients.
"""
from routing35 import *
import exact_filter as ex
from synth import pack
import synth_classifiers_v2 as clf
import synth_q2_isd as sc
import random,itertools
def lift(v,cols):
    z=0
    while v:
        t=v&-v;z^=cols[t.bit_length()-1];v^=t
    return z
def solutions(key,out,rows,n):
    piv={}
    while key:
        t=key&-key;key^=t
        a=rows[t.bit_length()-1]|(int(bool(t&out))<<n)
        while a&((1<<n)-1):
            b=a&-a
            if b not in piv:piv[b]=a;break
            a^=piv[b]
        else:
            if a:return None
    cols=[1<<n]+[1<<i for i in range(n)if (1<<i) not in piv]
    for b,a in sorted(piv.items(),reverse=True):
        for j,c in enumerate(cols):
            if (a&c).bit_count()%2:cols[j]^=b
    return cols[0]^(1<<n),cols[1:]
def score(X,top=360):
    n=X.shape[1];pos=X[:63];neg=X[63:]
    act=ex.select(pos,np.zeros(63,np.uint8),threshold=13,cap=150000)
    ncols=[pack(t) for t in neg.T]
    pool=[(h,m,p,lift(m,ncols))for h,m,p in act if h]
    pool.sort(key=lambda i:i[3].bit_count()-2*i[0],reverse=True)
    print('positive support pool',len(pool),[(a,d.bit_count())for a,b,c,d in pool[:5]],flush=True)
    pool=pool[:top]
    prows=[pack(r) for r in pos]
    found=[];checked=0;limit=76;keyset=set()
    for (wc,u,pu,nu),(w2,v,pv,nv) in itertools.combinations(pool,2):
        if pu&pv or (nu|nv).bit_count()<192-limit:continue
        choice=solutions(pu|pv,pu,prows,n)
        if choice is None:continue
        a,b=choice
        uva=nu^nv;cur=nu^(uva&lift(a,ncols))
        base=[uva&lift(i,ncols)for i in b]
        z=a
        least=limit
        checked+=1
        for j in range(min(1<<len(b),4096)):
            if j:
                p=(j&-j).bit_length()-1
                cur^=base[p];z^=b[p]
            val=192-cur.bit_count()
            if val<least:
                best=(val,u^1,z,u^v,cur);least=val
        if least<limit and best[-1] not in keyset:
            keyset.add(best[-1]);found.append(best);found.sort()
            if len(found)>48:found.pop()
            if len(found)==48:limit=found[-1][0]
    print('Q1',checked,[j[0]for j in found[:8]],flush=True)
    return [[int(a)for a in item[:-1]]for item in found]
def full():
    cfg=read(ROOT/'calibration.json')
    End.short_end.data=compose.sample
    u,v,k,y,r=compose.sample(cfg,slice(0,255))
    X=np.column_stack([np.ones(255,dtype=np.uint8)]+[(s>>b)&1 for s,n in [(y,25),(v,2),(r,2)]for b in range(n)]).astype(np.uint8)
    Y=(k>=8).astype(np.uint8);rng=random.Random(92113)
    file=ROOT/'q1_pool.json'
    if not file.exists():save(file,score(X))
    candidates=read(file)
    for count,b,a,d in candidates:
        ix=np.flatnonzero(clf.eval_mask(X,b)^(clf.eval_mask(X,a)&clf.eval_mask(X,d)))
        assert len(ix)==63+count and np.array_equal(ix[:63],np.arange(63))
        if len(ix)>128:continue
        sub=X[ix];suby=Y[ix]
        for ec,bias,err in ex.select(sub,suby,threshold=31)[:32]:
            left=[j for j in range(len(ix))if err>>j&1]
            right=[j for j in range(len(ix))if not err>>j&1]
            covers=sc.find_sparse_cover_affine(sub,left,right,rng)
            for wgt,wm,_ in covers:
                if ec+wgt>73:continue
                active=np.flatnonzero(clf.eval_mask(sub,wm))
                z=suby[active]^clf.eval_mask(sub[active],bias)
                sol=clf.try_rank1_q2(sub[active],z,rng,2500)
                if sol is None:continue
                la,l0,lb,_=sol
                t=clf.try_rank1_q2(X[:63],(k[:63]==8).astype(np.uint8),rng,80000)
                masks=[[b,a,d],[bias,wm,l0,la,lb],[t[1],t[0],t[2]]]
                assert End._verify_masks(cfg,*masks)
                print('new masks',count,ec,len(active),masks,flush=True)
                save('scale_masks.json',masks);return masks
    raise ValueError('no stump')
if __name__=='__main__':
    if not (ROOT/'scale_masks.json').exists():full()
    build()
