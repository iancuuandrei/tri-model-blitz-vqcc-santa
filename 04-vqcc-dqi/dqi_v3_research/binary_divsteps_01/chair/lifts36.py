# SPDX-License-Identifier: Apache-2.0
"""Complete orbit shapes up to 39 for the simultaneous fourth-power action.
For every mixed solution evaluate the remaining quadratic map exactly by
binary finite differences. A linear projection only proposes candidates."""
from liftprofile36 import *
from archive36 import ROOT,sha,save,read
import numpy as np
from functools import lru_cache
import random
cachetail=lru_cache(12000)(tail)
def image(x):
    return (x^(x>>64)^(x>>128)^(x>>192))&((1<<64)-1)
@lru_cache(None)
def small(k):
    return np.unique(np.array([image(x)for x in addends(k)],dtype=np.uint64))
@lru_cache(None)
def six():
    a=small(3)
    return np.unique(a[:,None]^a[None,:])
def matching(v,limit):
    if limit<=5:
        base=small(limit)
        if len(base)<=10:
            test=np.zeros(len(v),bool)
            for x in base:test|=(v==x)
        else:test=np.isin(v,base,kind='sort')
        return np.flatnonzero(test)
    assert limit in (7,9)
    b=six();a=small(limit-6)
    w=v[:,None]^a
    j=np.searchsorted(b,w)
    return np.flatnonzero((b[np.minimum(j,len(b)-1)]==w).any(axis=1))
def exact_match(x,limit):
    if limit<=5:
        return addends(limit).get(x)
    for v,z in addends(limit-6).items():
        for t,h in addends(3).items():
            k=x^t^v
            if k in addends(3):return z+h+addends(3)[k]
    return None
def tailval(reps,v,q,cols,mask):
    b,u=decode(mask,cols,len(reps));res=bottom
    for i,a in enumerate(reps):
        res^=cachetail(a,v[i],b[i],u[i])
    return res
def propose(reps,v,q,cols,nhist):
    start,ker=q
    t=lambda mask:image(tailval(reps,v,q,cols,mask))
    length=len(ker)
    arr=np.empty(1<<length,dtype=np.uint64)
    arr[0]=t(start)
    # The i-th derivative is affine in the previous i bits. Construct
    # the complete truth table in lexicographic order, one dimension at a time.
    one=[np.uint64(t(start^u))^arr[0]for u in ker]
    for i in range(length):
        low=1<<i
        der=arr[low:2*low];der[0]=one[i]
        for j in range(i):
            z=np.uint64(t(start^ker[i]^ker[j]))^one[i]^one[j]^arr[0]
            m=1<<j
            np.bitwise_xor(der[:m],z,out=der[m:m+m])
        np.bitwise_xor(der,arr[:low],out=der)
    if length:
        check=start
        for v1 in ker:check^=v1
        assert t(check)==arr[-1]
    nhist['peak_null']=max(nhist['peak_null'],length)
    return arr
def go():
    proof=towercheck();print('VERIFIED',proof,flush=True)
    sm='--fast'in sys.argv
    stats={};matches=[]
    todo=list(configs(39));todo.sort(key=lambda t:(t[1],t[2],t[3],t[4]))
    prev=None
    for a,k,m,l,h in todo:
        key=f'{k},{m},{l},{h}'
        if prev!=key and prev is not None:print('VERIFIED',prev,stats[prev],flush=True)
        prev=key
        hist=stats.setdefault(key,Counter());hist['families']+=1
        if sm and hist['families']>1:continue
        lim=39-6*k-2*m
        for v in top_solutions(a):
            hist['top']+=1
            q,cols=cross_solutions(a,v)
            if not q:continue
            hist['mixed_systems']+=1
            vals=propose(a,v,q,cols,hist)
            hist['completions']+=len(vals)
            for j in matching(vals,lim):
                hist['filter_hits']+=1
                y=q[0]
                for i,w in enumerate(q[1]):
                    if (int(j)>>i)&1:y^=w
                r=tailval(a,v,q,cols,y)
                assert image(r)==vals[j]
                fixed=exact_match(r,lim)
                if fixed is not None:
                    b,u=decode(y,cols,len(a))
                    print('CANDIDATE',a,v,b,u,fixed,flush=True)
                    raise RuntimeError('independent certificate required')
            if sm:break
    print('VERIFIED',prev,stats[prev],flush=True)
    tally=Counter()
    for col in stats.values():tally.update({k:v for k,v in col.items()if k!='peak_null'})
    print('VERIFIED totals',tally,flush=True)
    return dict(control=proof,groups=stats,counts=tally,script=sha(Path(__file__)),
       dependencies={p:sha(ROOT/'chair'/p)for p in ('liftprofile36.py','subfield36.py')},
       coverage=[len(small(i))for i in [1,3,5]]+[len(six())],witnesses=matches)
if __name__=='__main__':
    data=go()
    if '--store' in sys.argv or '--replay'in sys.argv:
        save('lifts36',data,scope='Fourth-power invariant symmetric algorithms with tied output weights, total length at most 39. The final linear filter cannot miss a true equality. Does not cover general symmetric algorithms.')
    elif '--log' in sys.argv:
        name=ROOT/'tmp/lifts36_pre.json'
        assert not name.exists()
        name.write_text(json.dumps(data,indent=2)+'\n')
